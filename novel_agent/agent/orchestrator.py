from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from novel_agent.models import (
    AgentResult,
    ChapterContent,
    ChoiceOption,
    NovelRecord,
    ToolCall,
)

StatusCallback = Callable[[str], Awaitable[None]]

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_novel",
            "description": "Search novelfull.com for a novel by title or keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Novel title or search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_library",
            "description": "Get the user's currently active novel and saved bookmarks.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_active_novel",
            "description": "Set or bookmark the user's active novel and optional last chapter number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "novel_slug": {"type": "string"},
                    "title": {"type": "string"},
                    "url": {"type": "string"},
                    "chapter_number": {"type": "integer"},
                },
                "required": ["novel_slug", "title", "url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "download_chapters",
            "description": "Download chapters from novelfull.com for offline reading.",
            "parameters": {
                "type": "object",
                "properties": {
                    "novel_slug": {"type": "string"},
                    "start_chapter": {"type": "integer", "minimum": 1},
                    "count": {"type": "integer", "minimum": 1, "maximum": 100},
                    "confirmed": {
                        "type": "boolean",
                        "description": "True only if user explicitly confirmed >30 chapters",
                    },
                },
                "required": ["novel_slug", "start_chapter", "count"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "Ask the user a clarifying question with optional quick-tap choices.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "value": {"type": "string"},
                            },
                            "required": ["label", "value"],
                        },
                    },
                },
                "required": ["question"],
            },
        },
    },
]

SYSTEM_PROMPT_TEMPLATE = """You are a concise, reliable voice agent that downloads novel chapters from novelfull.com for offline reading.

Current user library state:
{library_json}

Rules:
- If the user asks for "the next N chapters" and an active novel exists, download starting at active.last_chapter + 1 right away.
- If the user names a novel not in their library, call search_novel first. If one result clearly matches, call set_active_novel then download_chapters. If multiple results are close matches, call ask_user with tappable options.
- If the user asks for a range like "chapters 50 to 55", start_chapter=50 and count=6.
- Default count is 10 if the user says "download some chapters" without specifying a number.
- Keep final replies short and friendly (1-2 sentences).
"""


class VoiceAgent:
    """Bounded tool-calling agent orchestrator decoupled from web/Telegram transport."""

    def __init__(
        self,
        router: Any,
        scraper: Any,
        storage: Any,
        max_auto_batch: int = 30,
        max_steps: int = 5,
    ) -> None:
        self._router = router
        self._scraper = scraper
        self._storage = storage
        self._max_auto_batch = max_auto_batch
        self._max_steps = max_steps
        self._recent_messages: list[dict[str, Any]] = []

    async def _emit(self, on_status: StatusCallback | None, text: str) -> None:
        if on_status is not None:
            await on_status(text)

    async def _library_snapshot(self) -> dict[str, Any]:
        active = await self._storage.get_active_novel()
        novels = await self._storage.list_novels()
        return {
            "active_novel": active.to_dict() if active else None,
            "novels": [n.to_dict() for n in novels[:10]],
        }

    async def _handle_direct_download(
        self,
        text: str,
        on_status: StatusCallback | None = None,
    ) -> AgentResult | None:
        match = re.match(
            r"^/download\s+(\d+)\s+(\d+)(?:\s+([a-z0-9-]+))?$",
            text.strip(),
            re.IGNORECASE,
        )
        if not match:
            return None

        start_ch = max(1, int(match.group(1)))
        count = max(1, min(int(match.group(2)), 100))
        slug_override = match.group(3).lower() if match.group(3) else None

        if slug_override:
            novel = await self._storage.get_novel(slug_override)
            if novel is None:
                base_url = getattr(self._scraper, "_base_url", "https://novelfull.com").rstrip("/")
                novel = await self._storage.upsert_novel(
                    slug=slug_override,
                    title=slug_override.replace("-", " ").title(),
                    url=f"{base_url}/{slug_override}.html",
                )
                await self._storage.set_active_novel(slug_override)
        else:
            novel = await self._storage.get_active_novel()

        if novel is None:
            return AgentResult(
                reply="No active novel is set yet. Search or select a novel first.",
                provider="direct",
            )

        return await self._execute_download(
            novel, start_ch, count, provider="direct", on_status=on_status
        )

    async def _execute_download(
        self,
        novel: NovelRecord,
        start_chapter: int,
        count: int,
        provider: str,
        on_status: StatusCallback | None,
    ) -> AgentResult:
        end_chapter = start_chapter + count - 1
        await self._emit(on_status, f"Downloading {novel.title} Ch. {start_chapter}–{end_chapter}...")

        async def _progress(done: int, total: int) -> None:
            await self._emit(
                on_status,
                f"Downloading {novel.title} Ch. {start_chapter}–{end_chapter} ({done}/{total})...",
            )

        batch = await self._scraper.fetch_chapters(
            novel_slug=novel.slug,
            novel_title=novel.title,
            start_chapter=start_chapter,
            count=count,
            on_progress=_progress,
        )

        updated_novel = novel
        if batch.chapters:
            highest = max(c.number for c in batch.chapters)
            if highest > novel.last_chapter:
                updated_novel = await self._storage.update_progress(novel.slug, highest) or novel
            await self._storage.log_download(
                novel_slug=novel.slug,
                start_chapter=start_chapter,
                end_chapter=highest,
                chapter_count=len(batch.chapters),
                provider_used=provider,
            )

        if not batch.chapters:
            reply = (
                f"Could not fetch chapters {start_chapter}–{end_chapter} of {novel.title}. "
                "Please check the chapter range."
            )
        elif batch.failed_chapters:
            failed_str = ", ".join(str(n) for n in batch.failed_chapters)
            reply = (
                f"Downloaded {len(batch.chapters)} chapters of {novel.title} "
                f"(failed: Ch. {failed_str}). Saved offline!"
            )
        else:
            reply = (
                f"Downloaded {novel.title} Ch. {start_chapter}–{end_chapter} "
                f"({len(batch.chapters)} chapters). Ready for offline reading!"
            )

        return AgentResult(
            reply=reply,
            provider=provider,
            novel=updated_novel,
            chapters=batch.chapters,
            failed_chapters=batch.failed_chapters,
        )

    async def handle_voice(
        self,
        audio_bytes: bytes,
        audio_mime: str,
        on_status: StatusCallback | None = None,
    ) -> AgentResult:
        """Process an incoming voice recording through the bounded tool-calling loop."""
        await self._emit(on_status, "Listening...")
        return await self._run_loop(
            user_text=None,
            audio_bytes=audio_bytes,
            audio_mime=audio_mime,
            on_status=on_status,
        )

    async def handle_text(
        self,
        text: str,
        on_status: StatusCallback | None = None,
    ) -> AgentResult:
        """Process a text command, handling `/download` directly before falling back to the LLM."""
        direct = await self._handle_direct_download(text, on_status=on_status)
        if direct is not None:
            return direct
        await self._emit(on_status, "Thinking...")
        return await self._run_loop(
            user_text=text,
            audio_bytes=None,
            audio_mime=None,
            on_status=on_status,
        )

    async def _run_tool_call(
        self,
        call: ToolCall,
        provider_used: str,
        transcript: str | None,
        user_text: str | None,
        on_status: StatusCallback | None,
    ) -> tuple[Any, AgentResult | None]:
        """Execute a single tool call, returning either JSON output or an early AgentResult."""
        name = call.name
        args = call.arguments

        if name == "ask_user":
            question = str(args.get("question", "Could you clarify what you'd like to download?"))
            raw_opts = args.get("options") or []
            choices = [
                ChoiceOption(label=str(o["label"]), value=str(o["value"]))
                for o in raw_opts
                if "label" in o and "value" in o
            ]
            self._remember(transcript or user_text or "(voice request)", question)
            return None, AgentResult(
                reply=question,
                provider=provider_used,
                transcript=transcript,
                choices=choices,
            )

        if name == "get_library":
            return await self._library_snapshot(), None

        if name == "search_novel":
            query = str(args.get("query", "")).strip()
            await self._emit(on_status, f"Searching NovelFull for '{query}'...")
            found = await self._scraper.search_novels(query, limit=5)
            return [r.to_dict() for r in found], None

        if name == "set_active_novel":
            record = await self._storage.upsert_novel(
                slug=str(args["novel_slug"]),
                title=str(args["title"]),
                url=str(args["url"]),
                last_chapter=args.get("chapter_number"),
            )
            await self._storage.set_active_novel(record.slug)
            return record.to_dict(), None

        if name == "download_chapters":
            slug = str(args["novel_slug"]).lower()
            start_ch = max(1, int(args["start_chapter"]))
            count = min(max(1, int(args["count"])), 100)
            confirmed = bool(args.get("confirmed", False))

            if count > self._max_auto_batch and not confirmed:
                question = (
                    f"That's {count} chapters (Ch. {start_ch}–{start_ch + count - 1}). "
                    "Confirm you want to download all of them?"
                )
                choices = [
                    ChoiceOption(
                        label=f"Yes, download {count} chapters",
                        value=f"/download {start_ch} {count} {slug}",
                    ),
                    ChoiceOption(label="Cancel", value="Cancel download"),
                ]
                self._remember(transcript or user_text or "(voice request)", question)
                return None, AgentResult(
                    reply=question,
                    provider=provider_used,
                    transcript=transcript,
                    choices=choices,
                )

            novel = await self._storage.get_novel(slug)
            if novel is None:
                novel = await self._storage.upsert_novel(
                    slug=slug,
                    title=slug.replace("-", " ").title(),
                    url=f"https://novelfull.com/{slug}.html",
                )
                await self._storage.set_active_novel(slug)

            dl_result = await self._execute_download(
                novel=novel,
                start_chapter=start_ch,
                count=count,
                provider=provider_used,
                on_status=on_status,
            )
            return dl_result, None

        return {"error": f"Unknown tool: {name}"}, None

    async def _run_loop(
        self,
        user_text: str | None,
        audio_bytes: bytes | None,
        audio_mime: str | None,
        on_status: StatusCallback | None,
    ) -> AgentResult:
        library = await self._library_snapshot()
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(library_json=json.dumps(library, indent=2))

        messages: list[dict[str, Any]] = list(self._recent_messages[-6:])
        if user_text is not None:
            messages.append({"role": "user", "content": user_text})

        transcript: str | None = None
        provider_used = "unknown"
        downloaded_chapters: list[ChapterContent] = []
        failed_chapters: list[int] = []
        downloaded_novel: NovelRecord | None = None

        for step in range(self._max_steps):
            pass_audio = audio_bytes is not None and transcript is None
            turn = await self._router.run_turn(
                system_prompt=system_prompt,
                messages=messages,
                tools=TOOLS_SCHEMA,
                audio_bytes=audio_bytes if pass_audio else None,
                audio_mime=audio_mime if pass_audio else None,
            )
            provider_used = turn.provider_used
            if transcript is None and turn.transcript:
                transcript = turn.transcript
                messages.append({"role": "user", "content": transcript})

            if not turn.tool_calls:
                reply = turn.reply_text or "Done!"
                self._remember(transcript or user_text or "(voice request)", reply)
                return AgentResult(
                    reply=reply,
                    provider=provider_used,
                    transcript=transcript,
                    novel=downloaded_novel,
                    chapters=downloaded_chapters,
                    failed_chapters=failed_chapters,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": turn.reply_text,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": json.dumps(c.arguments),
                            },
                        }
                        for c in turn.tool_calls
                    ],
                }
            )

            for call in turn.tool_calls:
                outcome, early_result = await self._run_tool_call(
                    call=call,
                    provider_used=provider_used,
                    transcript=transcript,
                    user_text=user_text,
                    on_status=on_status,
                )
                if early_result is not None:
                    return early_result

                if isinstance(outcome, AgentResult):
                    downloaded_novel = outcome.novel
                    downloaded_chapters = outcome.chapters
                    failed_chapters = outcome.failed_chapters
                    tool_output: Any = {
                        "downloaded_count": len(outcome.chapters),
                        "failed_chapters": outcome.failed_chapters,
                        "last_chapter": (
                            outcome.novel.last_chapter
                            if outcome.novel
                            else max(1, int(call.arguments["start_chapter"]))
                        ),
                    }
                else:
                    tool_output = outcome

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": json.dumps(tool_output),
                    }
                )

        fallback_reply = (
            f"Downloaded {len(downloaded_chapters)} chapters!"
            if downloaded_chapters
            else "I finished the steps, let me know if you need anything else."
        )
        self._remember(transcript or user_text or "(voice request)", fallback_reply)
        return AgentResult(
            reply=fallback_reply,
            provider=provider_used,
            transcript=transcript,
            novel=downloaded_novel,
            chapters=downloaded_chapters,
            failed_chapters=failed_chapters,
        )

    def _remember(self, user_text: str | None, reply: str) -> None:
        if user_text:
            self._recent_messages.append({"role": "user", "content": user_text})
        self._recent_messages.append({"role": "assistant", "content": reply})
        if len(self._recent_messages) > 10:
            self._recent_messages = self._recent_messages[-10:]
