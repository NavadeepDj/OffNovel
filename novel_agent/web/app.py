from __future__ import annotations

import asyncio
import hmac
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from novel_agent.agent.orchestrator import VoiceAgent
from novel_agent.config import Settings, load_settings
from novel_agent.scraper.novelfull import NovelFullScraper
from novel_agent.storage.repository import StorageRepository
from novel_agent.voice.router import build_voice_router
from novel_agent.voice.usage import ProviderUsage, request_usage
from novel_agent.web.auth import (
    SESSION_COOKIE_NAME,
    SESSION_MAX_AGE_SECONDS,
    create_session_token,
    verify_session_token,
)

STATIC_DIR = Path(__file__).parent / "static"
logger = logging.getLogger(__name__)


class LoginPayload(BaseModel):
    """Request body for passcode login."""

    passcode: str


class ChatPayload(BaseModel):
    """Request body for text chat / slash command."""

    text: str


class ProgressPayload(BaseModel):
    """Request body for updating a novel's reading progress."""

    slug: str
    last_chapter: int = Field(ge=0)


def _ndjson_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def create_app(
    settings: Settings | None = None,
    agent: Any | None = None,
    storage: StorageRepository | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or load_settings()
    repo = storage or StorageRepository(cfg.database_url)
    scraper = (
        NovelFullScraper(
            base_url=cfg.novelfull_base_url,
            contextportal_executable=cfg.contextportal_executable,
        )
        if agent is None
        else None
    )
    active_agent = agent or VoiceAgent(
        router=build_voice_router(cfg),
        scraper=scraper,
        storage=repo,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await repo.init()
        try:
            yield
        finally:
            if scraper is not None:
                await scraper.close()
            await repo.close()

    app = FastAPI(title="Novel Download Voice Agent", lifespan=lifespan)

    def require_auth(request: Request) -> None:
        if not cfg.app_passcode:
            return
        token = request.cookies.get(SESSION_COOKIE_NAME)
        if not verify_session_token(token, cfg.session_secret):
            raise HTTPException(status_code=401, detail="Authentication required")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/auth/status")
    async def auth_status(request: Request) -> dict[str, bool]:
        if not cfg.app_passcode:
            return {"authenticated": True, "passcode_enabled": False}
        token = request.cookies.get(SESSION_COOKIE_NAME)
        return {
            "authenticated": verify_session_token(token, cfg.session_secret),
            "passcode_enabled": True,
        }

    @app.post("/api/auth/login")
    async def login(payload: LoginPayload, response: Response) -> dict[str, bool]:
        if cfg.app_passcode and not hmac.compare_digest(payload.passcode, cfg.app_passcode):
            raise HTTPException(status_code=401, detail="Invalid passcode")
        token = create_session_token(cfg.session_secret)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=SESSION_MAX_AGE_SECONDS,
            httponly=True,
            samesite="lax",
        )
        return {"authenticated": True}

    @app.post("/api/auth/logout")
    async def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(SESSION_COOKIE_NAME)
        return {"authenticated": False}

    @app.get("/api/library", dependencies=[Depends(require_auth)])
    async def get_library() -> dict[str, Any]:
        active = await repo.get_active_novel()
        novels = await repo.list_novels()
        return {
            "active_novel": active.to_dict() if active else None,
            "novels": [n.to_dict() for n in novels],
        }

    @app.post("/api/progress", dependencies=[Depends(require_auth)])
    async def save_progress(payload: ProgressPayload) -> dict[str, Any]:
        existing = await repo.get_novel(payload.slug)
        if existing is None:
            raise HTTPException(status_code=404, detail="Novel not found")
        new_chapter = max(existing.last_chapter, payload.last_chapter)
        updated = await repo.update_progress(payload.slug, new_chapter)
        if updated is None:
            raise HTTPException(status_code=404, detail="Novel not found")
        return {"novel": updated.to_dict()}

    async def _stream_agent_call(
        coro_factory: Any, request_type: str, recording_seconds: float | None = None
    ) -> AsyncIterator[str]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def on_status(text: str) -> None:
            await queue.put({"type": "status", "text": text})

        async def runner() -> None:
            calls: list[ProviderUsage] = []
            context_token = request_usage.set(calls)
            payload = None
            try:
                result = await coro_factory(on_status)
                payload = result.to_dict()
            except Exception as exc:
                payload = {"type": "error", "message": str(exc)}
            finally:
                request_usage.reset(context_token)
                known_tokens = sum(call.total_tokens or 0 for call in calls)
                unknown_calls = sum(call.total_tokens is None for call in calls)
                usage = {
                    "known_tokens": known_tokens,
                    "unknown_calls": unknown_calls,
                    "recording_seconds": recording_seconds,
                    "calls": [asdict(call) for call in calls],
                }
                try:
                    await repo.log_ai_usage(request_type, usage)
                except Exception:
                    logger.exception("Could not save AI usage")
                finally:
                    if payload is not None:
                        payload["usage"] = usage
                        queue.put_nowait(payload)
                    queue.put_nowait(None)

        task = asyncio.create_task(runner())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield _ndjson_line(item)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    @app.post("/api/voice", dependencies=[Depends(require_auth)])
    async def post_voice(
        audio: UploadFile = File(...),
        recording_seconds: float | None = Form(default=None, ge=0, allow_inf_nan=False),
    ) -> StreamingResponse:
        audio_bytes = await audio.read(cfg.max_audio_bytes + 1)
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        if len(audio_bytes) > cfg.max_audio_bytes:
            raise HTTPException(status_code=413, detail="Audio file exceeds maximum allowed size")
        mime = audio.content_type or "audio/webm"
        return StreamingResponse(
            _stream_agent_call(
                lambda on_status: active_agent.handle_voice(audio_bytes, mime, on_status=on_status),
                "voice",
                recording_seconds,
            ),
            media_type="application/x-ndjson",
        )

    @app.post("/api/chat", dependencies=[Depends(require_auth)])
    async def post_chat(payload: ChatPayload) -> StreamingResponse:
        text = payload.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Empty message")
        return StreamingResponse(
            _stream_agent_call(lambda on_status: active_agent.handle_text(text, on_status=on_status), "chat"),
            media_type="application/x-ndjson",
        )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

        @app.get("/sw.js")
        async def service_worker() -> FileResponse:
            return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")

        @app.get("/manifest.json")
        async def manifest() -> FileResponse:
            return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")

    return app


app = create_app()
