# Novel Download Voice Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 24/7 cloud-ready Python voice agent with a lightweight offline-first PWA (`IndexedDB` + Service Worker) that downloads novel chapters from `novelfull.com` on voice command for offline reading in a NovelFull-style reader UI.

**Architecture:** Five decoupled Python modules (`config`/`models`, `storage`, `scraper`, `voice`, `agent`) behind a thin FastAPI `web` layer serving NDJSON streaming endpoints (`/api/voice`, `/api/chat`) and a zero-build Vanilla HTML/CSS/JS PWA. Keeping business logic outside `web/` allows adding a Telegram adapter later without modifying core code.

**Tech Stack:** Python 3.12, FastAPI, Uvicorn, httpx, BeautifulSoup4 + lxml, google-genai, groq, openai, SQLite (stdlib) + optional psycopg (Supabase/Postgres), Vanilla ES6 JS + IndexedDB + Service Worker, pytest, Docker.

**Spec:** `docs/superpowers/specs/2027-01-01-novel-download-voice-agent-design.md`

## Global Constraints

- Python 3.12+; all async I/O uses `asyncio` + `httpx.AsyncClient`.
- Primary AI model: `gemini-3.5-flash-lite` (native audio + tools); Fallback #1: Groq `whisper-large-v3-turbo` + `openai/gpt-oss-20b`; Fallback #2: OpenAI `gpt-transcribe` + `gpt-6-luna`. All model IDs configurable via `.env`.
- Fallback triggers on HTTP `429`, `500`, `502`, `503`, `504`, network errors, or timeouts (20s default).
- Auto-download immediately when clear and `count <= 30`; ask user confirmation when ambiguous or `count > 30`.
- Scraper polite concurrency cap: `asyncio.Semaphore(3)`, `0.25s` delay, up to 3 retries with exponential backoff; partial failure still returns succeeded chapters + `failed_chapters`.
- Storage defaults to SQLite (`sqlite:///data/novel_agent.db`) and supports Postgres/Supabase when `DATABASE_URL` starts with `postgresql://` or `postgres://`.
- Web auth uses `APP_PASSCODE` and signed `HttpOnly` cookie (`SameSite=Lax`, 30-day expiry). Audio upload limit: 10 MB.
- Frontend PWA has zero build step (plain HTML/CSS/JS), Service Worker cache-first shell, `IndexedDB` chapter/settings storage, and NovelFull-style reader UI.
- All unit tests run offline via `pytest` without live API or network calls.

---

### Task 1: Project Scaffolding, Typed Config & Shared Models

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `novel_agent/__init__.py`
- Create: `novel_agent/config.py`
- Create: `novel_agent/models.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: Environment variables (`.env` / `os.environ`).
- Produces:
  - `Settings` dataclass + `load_settings(env: Mapping[str, str] | None = None) -> Settings` in `novel_agent/config.py`
  - Shared dataclasses in `novel_agent/models.py`: `NovelRecord`, `NovelSearchResult`, `ChapterRef`, `ChapterContent`, `DownloadBatchResult`, `ChoiceOption`, `ToolCall`, `ModelTurn`, `AgentResult`.

- [ ] **Step 1: Create project metadata files (`pyproject.toml`, `.env.example`, `.gitignore`)**

Create `pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "novel-download-voice-agent"
version = "0.1.0"
description = "Offline-first PWA voice agent for downloading NovelFull chapters"
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.0",
    "python-multipart>=0.0.12",
    "httpx>=0.28.0",
    "beautifulsoup4>=4.12.3",
    "lxml>=5.3.0",
    "python-dotenv>=1.0.1",
    "google-genai>=1.0.0",
    "openai>=1.60.0",
    "groq>=0.15.0",
]

[project.optional-dependencies]
postgres = ["psycopg[binary]>=3.2.0"]
dev = [
    "pytest>=8.3.0",
    "pytest-asyncio>=0.24.0",
    "respx>=0.22.0",
]

[tool.setuptools.packages.find]
include = ["novel_agent*"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

Create `.env.example`:
```env
# Web App Security
APP_PASSCODE=changeme123
SESSION_SECRET=replace-with-random-64-char-hex-string

# Primary AI Provider (Google Gemini)
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite

# Fallback #1 (Groq)
GROQ_API_KEY=
GROQ_STT_MODEL=whisper-large-v3-turbo
GROQ_LLM_MODEL=openai/gpt-oss-20b

# Fallback #2 (OpenAI)
OPENAI_API_KEY=
OPENAI_STT_MODEL=gpt-transcribe
OPENAI_LLM_MODEL=gpt-6-luna

# Storage (SQLite default; paste Supabase/Postgres URI for ephemeral cloud hosts)
DATABASE_URL=sqlite:///data/novel_agent.db

# Scraper & Runtime
NOVELFULL_BASE_URL=https://novelfull.com
PROVIDER_TIMEOUT_SECONDS=20
MAX_AUDIO_BYTES=10485760
```

Create `.gitignore`:
```gitignore
__pycache__/
*.py[cod]
.venv/
venv/
.env
data/
*.db
.pytest_cache/
dist/
*.egg-info/
```

- [ ] **Step 2: Write the failing test (`tests/test_config.py`)**

```python
from novel_agent.config import load_settings
from novel_agent.models import ChapterContent, DownloadBatchResult


def test_load_settings_defaults():
    settings = load_settings(env={})
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.groq_stt_model == "whisper-large-v3-turbo"
    assert settings.groq_llm_model == "openai/gpt-oss-20b"
    assert settings.openai_stt_model == "gpt-transcribe"
    assert settings.openai_llm_model == "gpt-6-luna"
    assert settings.database_url == "sqlite:///data/novel_agent.db"
    assert settings.provider_timeout_seconds == 20.0
    assert settings.max_audio_bytes == 10 * 1024 * 1024
    assert settings.configured_providers() == []


def test_load_settings_configured_providers_order():
    settings = load_settings(
        env={
            "GEMINI_API_KEY": "g-key",
            "GROQ_API_KEY": "q-key",
            "OPENAI_API_KEY": "o-key",
            "APP_PASSCODE": "secret",
        }
    )
    assert settings.configured_providers() == ["gemini", "groq", "openai"]
    assert settings.app_passcode == "secret"


def test_download_batch_result_serialization():
    ch = ChapterContent(number=1, title="Chapter 1", url="https://novelfull.com/a/1.html", paragraphs=["Hello"])
    batch = DownloadBatchResult(
        novel_slug="shadow-slave",
        novel_title="Shadow Slave",
        chapters=[ch],
        failed_chapters=[2],
    )
    payload = batch.to_dict()
    assert payload["novel_slug"] == "shadow-slave"
    assert payload["chapters"][0]["paragraphs"] == ["Hello"]
    assert payload["failed_chapters"] == [2]
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'novel_agent'`

- [ ] **Step 4: Implement `novel_agent/__init__.py`, `novel_agent/config.py`, and `novel_agent/models.py`**

Create `novel_agent/__init__.py`:
```python
"""Novel Download Voice Agent package."""
```

Create `novel_agent/config.py`:
```python
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from typing import Mapping

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    app_passcode: str
    session_secret: str
    gemini_api_key: str
    gemini_model: str
    groq_api_key: str
    groq_stt_model: str
    groq_llm_model: str
    openai_api_key: str
    openai_stt_model: str
    openai_llm_model: str
    database_url: str
    novelfull_base_url: str
    provider_timeout_seconds: float
    max_audio_bytes: int

    def configured_providers(self) -> list[str]:
        providers: list[str] = []
        if self.gemini_api_key:
            providers.append("gemini")
        if self.groq_api_key:
            providers.append("groq")
        if self.openai_api_key:
            providers.append("openai")
        return providers


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    if env is None:
        load_dotenv()
        source: Mapping[str, str] = os.environ
    else:
        source = env

    return Settings(
        app_passcode=source.get("APP_PASSCODE", "").strip(),
        session_secret=source.get("SESSION_SECRET", "").strip() or secrets.token_hex(32),
        gemini_api_key=source.get("GEMINI_API_KEY", "").strip(),
        gemini_model=source.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        groq_api_key=source.get("GROQ_API_KEY", "").strip(),
        groq_stt_model=source.get("GROQ_STT_MODEL", "whisper-large-v3-turbo").strip(),
        groq_llm_model=source.get("GROQ_LLM_MODEL", "openai/gpt-oss-20b").strip(),
        openai_api_key=source.get("OPENAI_API_KEY", "").strip(),
        openai_stt_model=source.get("OPENAI_STT_MODEL", "gpt-transcribe").strip(),
        openai_llm_model=source.get("OPENAI_LLM_MODEL", "gpt-6-luna").strip(),
        database_url=source.get("DATABASE_URL", "sqlite:///data/novel_agent.db").strip(),
        novelfull_base_url=source.get("NOVELFULL_BASE_URL", "https://novelfull.com").rstrip("/"),
        provider_timeout_seconds=float(source.get("PROVIDER_TIMEOUT_SECONDS", "20")),
        max_audio_bytes=int(source.get("MAX_AUDIO_BYTES", str(10 * 1024 * 1024))),
    )
```

Create `novel_agent/models.py`:
```python
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class NovelRecord:
    slug: str
    title: str
    url: str
    last_chapter: int = 0
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NovelSearchResult:
    slug: str
    title: str
    url: str
    latest_chapter: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChapterRef:
    number: int
    title: str
    url: str


@dataclass
class ChapterContent:
    number: int
    title: str
    url: str
    paragraphs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DownloadBatchResult:
    novel_slug: str
    novel_title: str
    chapters: list[ChapterContent] = field(default_factory=list)
    failed_chapters: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "novel_slug": self.novel_slug,
            "novel_title": self.novel_title,
            "chapters": [c.to_dict() for c in self.chapters],
            "failed_chapters": list(self.failed_chapters),
        }


@dataclass
class ChoiceOption:
    label: str
    value: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelTurn:
    provider_used: str
    transcript: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reply_text: str | None = None


@dataclass
class AgentResult:
    reply: str
    provider: str
    transcript: str | None = None
    choices: list[ChoiceOption] = field(default_factory=list)
    novel: NovelRecord | None = None
    chapters: list[ChapterContent] = field(default_factory=list)
    failed_chapters: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "result",
            "reply": self.reply,
            "provider": self.provider,
            "transcript": self.transcript,
            "choices": [c.to_dict() for c in self.choices],
            "novel": self.novel.to_dict() if self.novel else None,
            "chapters": [c.to_dict() for c in self.chapters],
            "failed_chapters": list(self.failed_chapters),
        }
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (3 passed)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .env.example .gitignore novel_agent/__init__.py novel_agent/config.py novel_agent/models.py tests/test_config.py
git commit -m "feat: add project scaffolding, typed settings, and shared models"
```

---

### Task 2: Dual-Backend Storage Repository (SQLite + Postgres/Supabase)

**Files:**
- Create: `novel_agent/storage/__init__.py`
- Create: `novel_agent/storage/repository.py`
- Test: `tests/test_storage.py`

**Interfaces:**
- Consumes: `NovelRecord` from `novel_agent/models.py`
- Produces: `StorageRepository(database_url: str)` with async methods:
  - `init() -> None`
  - `upsert_novel(slug: str, title: str, url: str, last_chapter: int | None = None) -> NovelRecord`
  - `get_novel(slug: str) -> NovelRecord | None`
  - `list_novels() -> list[NovelRecord]`
  - `set_active_novel(slug: str) -> None`
  - `get_active_novel() -> NovelRecord | None`
  - `update_progress(slug: str, last_chapter: int) -> NovelRecord | None`
  - `set_pending_context(context: dict | None) -> None`
  - `get_pending_context() -> dict | None`
  - `log_download(novel_slug: str, start_chapter: int, end_chapter: int, chapter_count: int, provider_used: str) -> None`
  - `list_downloads(limit: int = 20) -> list[dict]`
  - `close() -> None`

- [ ] **Step 1: Write the failing test (`tests/test_storage.py`)**

```python
import pytest

from novel_agent.storage.repository import StorageRepository


@pytest.mark.asyncio
async def test_storage_novel_and_active_state():
    repo = StorageRepository("sqlite:///:memory:")
    await repo.init()

    assert await repo.get_active_novel() is None

    saved = await repo.upsert_novel(
        slug="shadow-slave",
        title="Shadow Slave",
        url="https://novelfull.com/shadow-slave.html",
        last_chapter=120,
    )
    assert saved.slug == "shadow-slave"
    assert saved.last_chapter == 120

    await repo.set_active_novel("shadow-slave")
    active = await repo.get_active_novel()
    assert active is not None
    assert active.title == "Shadow Slave"

    updated = await repo.update_progress("shadow-slave", 130)
    assert updated is not None
    assert updated.last_chapter == 130

    novels = await repo.list_novels()
    assert len(novels) == 1
    assert novels[0].last_chapter == 130

    await repo.close()


@pytest.mark.asyncio
async def test_storage_pending_context_and_download_history():
    repo = StorageRepository("sqlite:///:memory:")
    await repo.init()

    await repo.set_pending_context({"kind": "disambiguate", "query": "martial"})
    ctx = await repo.get_pending_context()
    assert ctx == {"kind": "disambiguate", "query": "martial"}

    await repo.set_pending_context(None)
    assert await repo.get_pending_context() is None

    await repo.log_download("shadow-slave", 121, 130, 10, "gemini")
    history = await repo.list_downloads(limit=5)
    assert len(history) == 1
    assert history[0]["novel_slug"] == "shadow-slave"
    assert history[0]["chapter_count"] == 10
    assert history[0]["provider_used"] == "gemini"

    await repo.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_storage.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'novel_agent.storage'`

- [ ] **Step 3: Implement `novel_agent/storage/__init__.py` and `novel_agent/storage/repository.py`**

Create `novel_agent/storage/__init__.py`:
```python
from novel_agent.storage.repository import StorageRepository

__all__ = ["StorageRepository"]
```

Create `novel_agent/storage/repository.py`:
```python
from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from novel_agent.models import NovelRecord


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StorageRepository:
    """Async repository supporting SQLite (default) and PostgreSQL/Supabase."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self._is_postgres = database_url.startswith(("postgresql://", "postgres://"))
        self._sqlite_conn: sqlite3.Connection | None = None
        self._pg_conn: Any = None
        self._lock = asyncio.Lock()

    def _connect_sync(self) -> None:
        if self._is_postgres:
            import psycopg
            from psycopg.rows import dict_row

            self._pg_conn = psycopg.connect(self.database_url, row_factory=dict_row, autocommit=True)
            return

        if self.database_url == "sqlite:///:memory:":
            db_path = ":memory:"
        elif self.database_url.startswith("sqlite:///"):
            db_path = self.database_url.removeprefix("sqlite:///")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            db_path = self.database_url
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        self._sqlite_conn = conn

    def _exec_sync(self, sql: str, params: tuple[Any, ...] = (), fetch: str = "none") -> Any:
        if self._is_postgres:
            pg_sql = sql.replace("?", "%s")
            with self._pg_conn.cursor() as cur:
                cur.execute(pg_sql, params)
                if fetch == "one":
                    return cur.fetchone()
                if fetch == "all":
                    return cur.fetchall()
                return None

        assert self._sqlite_conn is not None
        cur = self._sqlite_conn.cursor()
        cur.execute(sql, params)
        if fetch == "one":
            row = cur.fetchone()
            return dict(row) if row is not None else None
        if fetch == "all":
            return [dict(r) for r in cur.fetchall()]
        self._sqlite_conn.commit()
        return None

    async def _run(self, fn: Any, *args: Any) -> Any:
        async with self._lock:
            return await asyncio.to_thread(fn, *args)

    async def init(self) -> None:
        await self._run(self._connect_sync)
        pk_auto = "SERIAL PRIMARY KEY" if self._is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        statements = [
            """
            CREATE TABLE IF NOT EXISTS novels (
                slug TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                last_chapter INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS user_state (
                id INTEGER PRIMARY KEY,
                active_novel_slug TEXT,
                pending_context_json TEXT,
                updated_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS download_history (
                id {pk_auto},
                novel_slug TEXT NOT NULL,
                start_chapter INTEGER NOT NULL,
                end_chapter INTEGER NOT NULL,
                chapter_count INTEGER NOT NULL,
                provider_used TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
        ]
        for stmt in statements:
            await self._run(self._exec_sync, stmt)

        row = await self._run(self._exec_sync, "SELECT id FROM user_state WHERE id = 1", (), "one")
        if row is None:
            await self._run(
                self._exec_sync,
                "INSERT INTO user_state (id, active_novel_slug, pending_context_json, updated_at) VALUES (1, NULL, NULL, ?)",
                (_utc_now(),),
            )

    async def upsert_novel(
        self,
        slug: str,
        title: str,
        url: str,
        last_chapter: int | None = None,
    ) -> NovelRecord:
        existing = await self.get_novel(slug)
        chapter_val = last_chapter if last_chapter is not None else (existing.last_chapter if existing else 0)
        now = _utc_now()
        if existing is None:
            await self._run(
                self._exec_sync,
                "INSERT INTO novels (slug, title, url, last_chapter, updated_at) VALUES (?, ?, ?, ?, ?)",
                (slug, title, url, chapter_val, now),
            )
        else:
            await self._run(
                self._exec_sync,
                "UPDATE novels SET title = ?, url = ?, last_chapter = ?, updated_at = ? WHERE slug = ?",
                (title, url, chapter_val, now, slug),
            )
        return NovelRecord(slug=slug, title=title, url=url, last_chapter=chapter_val, updated_at=now)

    async def get_novel(self, slug: str) -> NovelRecord | None:
        row = await self._run(
            self._exec_sync,
            "SELECT slug, title, url, last_chapter, updated_at FROM novels WHERE slug = ?",
            (slug,),
            "one",
        )
        return NovelRecord(**row) if row else None

    async def list_novels(self) -> list[NovelRecord]:
        rows = await self._run(
            self._exec_sync,
            "SELECT slug, title, url, last_chapter, updated_at FROM novels ORDER BY updated_at DESC",
            (),
            "all",
        )
        return [NovelRecord(**r) for r in rows]

    async def set_active_novel(self, slug: str) -> None:
        await self._run(
            self._exec_sync,
            "UPDATE user_state SET active_novel_slug = ?, updated_at = ? WHERE id = 1",
            (slug, _utc_now()),
        )

    async def get_active_novel(self) -> NovelRecord | None:
        state = await self._run(
            self._exec_sync,
            "SELECT active_novel_slug FROM user_state WHERE id = 1",
            (),
            "one",
        )
        if not state or not state["active_novel_slug"]:
            return None
        return await self.get_novel(state["active_novel_slug"])

    async def update_progress(self, slug: str, last_chapter: int) -> NovelRecord | None:
        existing = await self.get_novel(slug)
        if existing is None:
            return None
        now = _utc_now()
        await self._run(
            self._exec_sync,
            "UPDATE novels SET last_chapter = ?, updated_at = ? WHERE slug = ?",
            (last_chapter, now, slug),
        )
        return NovelRecord(
            slug=existing.slug,
            title=existing.title,
            url=existing.url,
            last_chapter=last_chapter,
            updated_at=now,
        )

    async def set_pending_context(self, context: dict[str, Any] | None) -> None:
        payload = json.dumps(context) if context is not None else None
        await self._run(
            self._exec_sync,
            "UPDATE user_state SET pending_context_json = ?, updated_at = ? WHERE id = 1",
            (payload, _utc_now()),
        )

    async def get_pending_context(self) -> dict[str, Any] | None:
        row = await self._run(
            self._exec_sync,
            "SELECT pending_context_json FROM user_state WHERE id = 1",
            (),
            "one",
        )
        if not row or not row["pending_context_json"]:
            return None
        return json.loads(row["pending_context_json"])

    async def log_download(
        self,
        novel_slug: str,
        start_chapter: int,
        end_chapter: int,
        chapter_count: int,
        provider_used: str,
    ) -> None:
        await self._run(
            self._exec_sync,
            """
            INSERT INTO download_history (novel_slug, start_chapter, end_chapter, chapter_count, provider_used, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (novel_slug, start_chapter, end_chapter, chapter_count, provider_used, _utc_now()),
        )

    async def list_downloads(self, limit: int = 20) -> list[dict[str, Any]]:
        return await self._run(
            self._exec_sync,
            """
            SELECT id, novel_slug, start_chapter, end_chapter, chapter_count, provider_used, created_at
            FROM download_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
            "all",
        )

    async def close(self) -> None:
        def _close_sync() -> None:
            if self._sqlite_conn is not None:
                self._sqlite_conn.close()
                self._sqlite_conn = None
            if self._pg_conn is not None:
                self._pg_conn.close()
                self._pg_conn = None

        await self._run(_close_sync)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_storage.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add novel_agent/storage/__init__.py novel_agent/storage/repository.py tests/test_storage.py
git commit -m "feat: add dual-backend SQLite/Postgres storage repository"
```

---

### Task 3: NovelFull Async Scraper (`novelfull.com`)

**Files:**
- Create: `novel_agent/scraper/__init__.py`
- Create: `novel_agent/scraper/novelfull.py`
- Test: `tests/test_scraper.py`

**Interfaces:**
- Consumes: `NovelSearchResult`, `ChapterRef`, `ChapterContent`, `DownloadBatchResult` from `novel_agent/models.py`
- Produces: `NovelFullScraper(base_url: str = "https://novelfull.com", client: httpx.AsyncClient | None = None, delay_seconds: float = 0.25)` with async methods:
  - `search_novels(query: str, limit: int = 5) -> list[NovelSearchResult]`
  - `get_chapter_list(novel_slug: str, max_pages: int | None = None) -> list[ChapterRef]`
  - `fetch_chapter(chapter_ref: ChapterRef) -> ChapterContent`
  - `fetch_chapters(novel_slug: str, novel_title: str, start_chapter: int, count: int, on_progress: Callable[[int, int], Awaitable[None]] | None = None) -> DownloadBatchResult`
  - `close() -> None`

- [ ] **Step 1: Write the failing test (`tests/test_scraper.py`)**

```python
import httpx
import pytest
import respx

from novel_agent.scraper.novelfull import NovelFullScraper

SEARCH_HTML = """
<html><body>
  <div class="list-truyen">
    <div class="row">
      <h3 class="truyen-title"><a href="/shadow-slave.html">Shadow Slave</a></h3>
      <div class="text-info"><a href="/shadow-slave/chapter-1800.html"><span class="chapter-text">Chapter 1800</span></a></div>
    </div>
    <div class="row">
      <h3 class="truyen-title"><a href="/shadow-hack.html">Shadow Hack</a></h3>
      <div class="text-info"><a href="/shadow-hack/chapter-200.html"><span class="chapter-text">Chapter 200</span></a></div>
    </div>
  </div>
</body></html>
"""

NOVEL_PAGE_1_HTML = """
<html><body>
  <ul class="list-chapter">
    <li><a href="/shadow-slave/chapter-1-nightmare.html" title="Chapter 1: Nightmare">Chapter 1: Nightmare</a></li>
    <li><a href="/shadow-slave/chapter-2-awakening.html" title="Chapter 2: Awakening">Chapter 2: Awakening</a></li>
  </ul>
  <ul class="pagination">
    <li class="active"><a href="/shadow-slave.html?page=1">1</a></li>
    <li><a href="/shadow-slave.html?page=2">2</a></li>
  </ul>
</body></html>
"""

NOVEL_PAGE_2_HTML = """
<html><body>
  <ul class="list-chapter">
    <li><a href="/shadow-slave/chapter-3-first-trial.html" title="Chapter 3: First Trial">Chapter 3: First Trial</a></li>
  </ul>
</body></html>
"""

CHAPTER_HTML = """
<html><body>
  <a class="chapter-title" title="Chapter 1: Nightmare">Chapter 1: Nightmare</a>
  <div id="chapter-content">
    <script>alert('ad')</script>
    <div class="ads">Buy stuff</div>
    <p>Sunny woke up in the cold dark.</p>
    <p>If you find any errors, please let us know.</p>
    <p>The spell whispered softly in his ear.</p>
  </div>
</body></html>
"""


@pytest.mark.asyncio
@respx.mock
async def test_search_novels():
    respx.get("https://novelfull.com/search", params={"keyword": "shadow"}).mock(
        return_value=httpx.Response(200, text=SEARCH_HTML)
    )
    scraper = NovelFullScraper(delay_seconds=0)
    results = await scraper.search_novels("shadow", limit=5)
    await scraper.close()

    assert len(results) == 2
    assert results[0].slug == "shadow-slave"
    assert results[0].title == "Shadow Slave"
    assert results[0].url == "https://novelfull.com/shadow-slave.html"
    assert results[0].latest_chapter == "Chapter 1800"


@pytest.mark.asyncio
@respx.mock
async def test_fetch_chapters_paginated_and_partial_failure():
    respx.get("https://novelfull.com/shadow-slave.html", params={"page": "1"}).mock(
        return_value=httpx.Response(200, text=NOVEL_PAGE_1_HTML)
    )
    respx.get("https://novelfull.com/shadow-slave.html", params={"page": "2"}).mock(
        return_value=httpx.Response(200, text=NOVEL_PAGE_2_HTML)
    )
    respx.get("https://novelfull.com/shadow-slave/chapter-1-nightmare.html").mock(
        return_value=httpx.Response(200, text=CHAPTER_HTML)
    )
    respx.get("https://novelfull.com/shadow-slave/chapter-2-awakening.html").mock(
        return_value=httpx.Response(503, text="Service Unavailable")
    )
    respx.get("https://novelfull.com/shadow-slave/chapter-3-first-trial.html").mock(
        return_value=httpx.Response(200, text=CHAPTER_HTML.replace("Chapter 1: Nightmare", "Chapter 3: First Trial"))
    )

    progress_calls: list[tuple[int, int]] = []

    async def on_progress(done: int, total: int) -> None:
        progress_calls.append((done, total))

    scraper = NovelFullScraper(delay_seconds=0, max_retries=2)
    batch = await scraper.fetch_chapters(
        novel_slug="shadow-slave",
        novel_title="Shadow Slave",
        start_chapter=1,
        count=3,
        on_progress=on_progress,
    )
    await scraper.close()

    assert [c.number for c in batch.chapters] == [1, 3]
    assert batch.failed_chapters == [2]
    assert batch.chapters[0].paragraphs == [
        "Sunny woke up in the cold dark.",
        "The spell whispered softly in his ear.",
    ]
    assert len(progress_calls) == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_scraper.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'novel_agent.scraper'`

- [ ] **Step 3: Implement `novel_agent/scraper/__init__.py` and `novel_agent/scraper/novelfull.py`**

Create `novel_agent/scraper/__init__.py`:
```python
from novel_agent.scraper.novelfull import NovelFullScraper

__all__ = ["NovelFullScraper"]
```

Create `novel_agent/scraper/novelfull.py`:
```python
from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from novel_agent.models import ChapterContent, ChapterRef, DownloadBatchResult, NovelSearchResult

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

WATERMARK_PATTERNS = (
    "if you find any errors",
    "read latest chapters at novelfull",
    "visit novelfull.com",
)


def _slug_from_href(href: str) -> str:
    path = urlparse(href).path.strip("/")
    if path.endswith(".html"):
        path = path[:-5]
    return path


class NovelFullScraper:
    """Async scraper for novelfull.com with polite concurrency and retry logic."""

    def __init__(
        self,
        base_url: str = "https://novelfull.com",
        client: httpx.AsyncClient | None = None,
        delay_seconds: float = 0.25,
        max_concurrency: int = 3,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            headers=DEFAULT_HEADERS,
            follow_redirects=True,
            timeout=httpx.Timeout(20.0),
        )
        self.delay_seconds = delay_seconds
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _get_html(self, url: str, params: dict[str, str] | None = None) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = await self._client.get(url, params=params)
                resp.raise_for_status()
                return resp.text
            except (httpx.HTTPError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries and self.delay_seconds > 0:
                    await asyncio.sleep(self.delay_seconds * (2**attempt))
        assert last_exc is not None
        raise last_exc

    async def search_novels(self, query: str, limit: int = 5) -> list[NovelSearchResult]:
        html = await self._get_html(f"{self.base_url}/search", params={"keyword": query})
        soup = BeautifulSoup(html, "lxml")
        results: list[NovelSearchResult] = []

        for row in soup.select(".list-truyen .row"):
            link = row.select_one("h3.truyen-title a")
            if not link or not link.get("href"):
                continue
            href = str(link["href"])
            title = link.get_text(strip=True)
            slug = _slug_from_href(href)
            full_url = urljoin(f"{self.base_url}/", href)
            latest_el = row.select_one(".text-info .chapter-text, .text-info a")
            latest = latest_el.get_text(strip=True) if latest_el else ""
            results.append(
                NovelSearchResult(slug=slug, title=title, url=full_url, latest_chapter=latest)
            )
            if len(results) >= limit:
                break
        return results

    def _parse_chapter_links(self, soup: BeautifulSoup, start_index: int) -> list[ChapterRef]:
        refs: list[ChapterRef] = []
        idx = start_index
        for a in soup.select("ul.list-chapter li a"):
            href = a.get("href")
            if not href:
                continue
            title = a.get_text(strip=True) or str(a.get("title", "")).strip() or f"Chapter {idx}"
            refs.append(
                ChapterRef(
                    number=idx,
                    title=title,
                    url=urljoin(f"{self.base_url}/", str(href)),
                )
            )
            idx += 1
        return refs

    def _extract_last_page(self, soup: BeautifulSoup) -> int:
        max_page = 1
        for a in soup.select("ul.pagination a"):
            href = str(a.get("href", ""))
            qs = parse_qs(urlparse(href).query)
            if "page" in qs:
                try:
                    max_page = max(max_page, int(qs["page"][0]))
                except ValueError:
                    pass
            text = a.get_text(strip=True)
            if text.isdigit():
                max_page = max(max_page, int(text))
        return max_page

    async def get_chapter_list(
        self,
        novel_slug: str,
        needed_up_to: int | None = None,
    ) -> list[ChapterRef]:
        novel_url = f"{self.base_url}/{novel_slug}.html"
        first_html = await self._get_html(novel_url, params={"page": "1"})
        first_soup = BeautifulSoup(first_html, "lxml")

        chapters = self._parse_chapter_links(first_soup, start_index=1)
        last_page = self._extract_last_page(first_soup)

        page = 2
        while page <= last_page:
            if needed_up_to is not None and len(chapters) >= needed_up_to:
                break
            if self.delay_seconds > 0:
                await asyncio.sleep(self.delay_seconds)
            html = await self._get_html(novel_url, params={"page": str(page)})
            soup = BeautifulSoup(html, "lxml")
            page_refs = self._parse_chapter_links(soup, start_index=len(chapters) + 1)
            if not page_refs:
                break
            chapters.extend(page_refs)
            page += 1

        return chapters

    async def fetch_chapter(self, chapter_ref: ChapterRef) -> ChapterContent:
        html = await self._get_html(chapter_ref.url)
        soup = BeautifulSoup(html, "lxml")

        title_el = soup.select_one("a.chapter-title, h2, .chapter-title")
        title = title_el.get_text(strip=True) if title_el else chapter_ref.title

        container = soup.select_one("#chapter-content")
        if container is None:
            raise ValueError(f"Missing #chapter-content in {chapter_ref.url}")

        for unwanted in container.select("script, style, ins, iframe, .ads, .adsbygoogle"):
            unwanted.decompose()

        raw_paragraphs = [p.get_text(" ", strip=True) for p in container.find_all("p")]
        if not raw_paragraphs:
            text_blob = container.get_text("\n", strip=True)
            raw_paragraphs = [line.strip() for line in text_blob.splitlines() if line.strip()]

        paragraphs: list[str] = []
        for para in raw_paragraphs:
            cleaned = re.sub(r"\s+", " ", para).strip()
            if not cleaned:
                continue
            lower = cleaned.lower()
            if any(pat in lower for pat in WATERMARK_PATTERNS):
                continue
            paragraphs.append(cleaned)

        if not paragraphs:
            raise ValueError(f"Empty chapter body for {chapter_ref.url}")

        return ChapterContent(
            number=chapter_ref.number,
            title=title,
            url=chapter_ref.url,
            paragraphs=paragraphs,
        )

    async def fetch_chapters(
        self,
        novel_slug: str,
        novel_title: str,
        start_chapter: int,
        count: int,
        on_progress: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> DownloadBatchResult:
        end_chapter = start_chapter + count - 1
        all_refs = await self.get_chapter_list(novel_slug, needed_up_to=end_chapter)
        target_refs = [ref for ref in all_refs if start_chapter <= ref.number <= end_chapter]

        semaphore = asyncio.Semaphore(self.max_concurrency)
        succeeded: list[ChapterContent] = []
        failed: list[int] = []
        completed = 0
        total = len(target_refs)
        progress_lock = asyncio.Lock()

        async def _worker(ref: ChapterRef) -> None:
            nonlocal completed
            async with semaphore:
                if self.delay_seconds > 0:
                    await asyncio.sleep(self.delay_seconds)
                try:
                    content = await self.fetch_chapter(ref)
                    succeeded.append(content)
                except Exception:
                    failed.append(ref.number)
                finally:
                    async with progress_lock:
                        completed += 1
                        if on_progress is not None:
                            await on_progress(completed, total)

        await asyncio.gather(*(_worker(ref) for ref in target_refs))

        succeeded.sort(key=lambda c: c.number)
        failed.sort()
        return DownloadBatchResult(
            novel_slug=novel_slug,
            novel_title=novel_title,
            chapters=succeeded,
            failed_chapters=failed,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_scraper.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add novel_agent/scraper/__init__.py novel_agent/scraper/novelfull.py tests/test_scraper.py
git commit -m "feat: add NovelFull async scraper with pagination and partial-failure resilience"
```

---

### Task 4: Multi-Provider Voice & Tool-Calling Router (`Gemini → Groq → OpenAI`)

**Files:**
- Create: `novel_agent/voice/__init__.py`
- Create: `novel_agent/voice/router.py`
- Test: `tests/test_voice.py`

**Interfaces:**
- Consumes: `Settings` from `novel_agent/config.py`; `ModelTurn`, `ToolCall` from `novel_agent/models.py`.
- Produces:
  - `ProviderUnavailableError(Exception)`
  - `AllProvidersFailedError(Exception)`
  - `VoiceLLMProvider` protocol (`name: str`, `async def run_turn(system_prompt, messages, tools, audio_bytes=None, audio_mime=None) -> ModelTurn`)
  - `VoiceRouter(providers: list[VoiceLLMProvider], timeout_seconds: float = 20.0)` with `async def run_turn(...) -> ModelTurn`
  - `build_voice_router(settings: Settings) -> VoiceRouter`

- [ ] **Step 1: Write the failing test (`tests/test_voice.py`)**

```python
import pytest

from novel_agent.models import ModelTurn, ToolCall
from novel_agent.voice.router import (
    AllProvidersFailedError,
    ProviderUnavailableError,
    VoiceRouter,
)


class FakeProvider:
    def __init__(self, name: str, result: ModelTurn | None = None, exc: Exception | None = None):
        self.name = name
        self._result = result
        self._exc = exc
        self.calls = 0

    async def run_turn(self, system_prompt, messages, tools, audio_bytes=None, audio_mime=None):
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        assert self._result is not None
        return self._result


@pytest.mark.asyncio
async def test_voice_router_falls_back_on_rate_limit():
    gemini = FakeProvider("gemini", exc=ProviderUnavailableError("429 Resource Exhausted"))
    groq = FakeProvider(
        "groq",
        result=ModelTurn(
            provider_used="groq",
            transcript="download next 5 chapters",
            tool_calls=[ToolCall(id="1", name="download_chapters", arguments={"count": 5})],
        ),
    )
    openai = FakeProvider("openai", result=ModelTurn(provider_used="openai", reply_text="unused"))

    router = VoiceRouter([gemini, groq, openai], timeout_seconds=5.0)
    turn = await router.run_turn(
        system_prompt="sys",
        messages=[],
        tools=[],
        audio_bytes=b"fake-audio",
        audio_mime="audio/webm",
    )

    assert turn.provider_used == "groq"
    assert turn.transcript == "download next 5 chapters"
    assert gemini.calls == 1
    assert groq.calls == 1
    assert openai.calls == 0


@pytest.mark.asyncio
async def test_voice_router_raises_when_all_providers_fail():
    p1 = FakeProvider("gemini", exc=ProviderUnavailableError("503 Unavailable"))
    p2 = FakeProvider("groq", exc=TimeoutError("timed out"))

    router = VoiceRouter([p1, p2], timeout_seconds=1.0)
    with pytest.raises(AllProvidersFailedError):
        await router.run_turn(system_prompt="sys", messages=[], tools=[])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_voice.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'novel_agent.voice'`

- [ ] **Step 3: Implement `novel_agent/voice/__init__.py` and `novel_agent/voice/router.py`**

Create `novel_agent/voice/__init__.py`:
```python
from novel_agent.voice.router import (
    AllProvidersFailedError,
    ProviderUnavailableError,
    VoiceLLMProvider,
    VoiceRouter,
    build_voice_router,
)

__all__ = [
    "AllProvidersFailedError",
    "ProviderUnavailableError",
    "VoiceLLMProvider",
    "VoiceRouter",
    "build_voice_router",
]
```

Create `novel_agent/voice/router.py`:
```python
from __future__ import annotations

import asyncio
import io
import json
from typing import Any, Protocol

from novel_agent.config import Settings
from novel_agent.models import ModelTurn, ToolCall


class ProviderUnavailableError(Exception):
    """Raised when a single AI provider fails with a retryable/fallback error."""


class AllProvidersFailedError(Exception):
    """Raised when every configured AI provider fails."""


class VoiceLLMProvider(Protocol):
    name: str

    async def run_turn(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        audio_bytes: bytes | None = None,
        audio_mime: str | None = None,
    ) -> ModelTurn: ...


def _ext_for_mime(mime: str | None) -> str:
    if not mime:
        return "webm"
    if "ogg" in mime:
        return "ogg"
    if "mp4" in mime or "m4a" in mime:
        return "mp4"
    if "wav" in mime:
        return "wav"
    return "webm"


class GeminiVoiceProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    async def run_turn(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        audio_bytes: bytes | None = None,
        audio_mime: str | None = None,
    ) -> ModelTurn:
        from google.genai import types

        declarations = [
            types.FunctionDeclaration(
                name=t["function"]["name"],
                description=t["function"]["description"],
                parameters_json_schema=t["function"]["parameters"],
            )
            for t in tools
        ]
        gemini_tools = [types.Tool(function_declarations=declarations)] if declarations else None

        contents: list[Any] = []
        for msg in messages:
            role = "user" if msg["role"] in ("user", "tool") else "model"
            text = msg.get("content") or ""
            if msg["role"] == "tool":
                text = f"[Tool result for {msg.get('name', 'tool')}]: {text}"
            if text:
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

        if audio_bytes is not None:
            mime = audio_mime or "audio/webm"
            audio_parts = [
                types.Part.from_bytes(data=audio_bytes, mime_type=mime),
                types.Part.from_text(
                    text="Listen to the user's voice request and either call the appropriate tool(s) or reply concisely."
                ),
            ]
            contents.append(types.Content(role="user", parts=audio_parts))

        try:
            response = await asyncio.to_thread(
                self._client.models.generate_content,
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    tools=gemini_tools,
                    temperature=0.1,
                ),
            )
        except Exception as exc:
            raise ProviderUnavailableError(f"Gemini error: {exc}") from exc

        tool_calls: list[ToolCall] = []
        if response.function_calls:
            for idx, fc in enumerate(response.function_calls):
                tool_calls.append(
                    ToolCall(
                        id=f"gemini-call-{idx}",
                        name=fc.name,
                        arguments=dict(fc.args or {}),
                    )
                )

        reply_text = None
        if not tool_calls:
            reply_text = (response.text or "").strip() or None

        return ModelTurn(
            provider_used=self.name,
            transcript=None,
            tool_calls=tool_calls,
            reply_text=reply_text,
        )


class OpenAICompatibleVoiceProvider:
    """Two-step STT + Chat Tool-Calling provider used for Groq and OpenAI."""

    def __init__(
        self,
        name: str,
        api_key: str,
        stt_model: str,
        llm_model: str,
        base_url: str | None = None,
    ) -> None:
        from openai import AsyncOpenAI

        self.name = name
        self._stt_model = stt_model
        self._llm_model = llm_model
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def _transcribe(self, audio_bytes: bytes, audio_mime: str | None) -> str:
        ext = _ext_for_mime(audio_mime)
        buf = io.BytesIO(audio_bytes)
        buf.name = f"voice.{ext}"
        try:
            result = await self._client.audio.transcriptions.create(
                model=self._stt_model,
                file=buf,
            )
            return (result.text or "").strip()
        except Exception as exc:
            raise ProviderUnavailableError(f"{self.name} STT error: {exc}") from exc

    async def run_turn(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        audio_bytes: bytes | None = None,
        audio_mime: str | None = None,
    ) -> ModelTurn:
        transcript: str | None = None
        chat_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        chat_messages.extend(messages)

        if audio_bytes is not None:
            transcript = await self._transcribe(audio_bytes, audio_mime)
            chat_messages.append({"role": "user", "content": transcript or "(empty audio)"})

        try:
            completion = await self._client.chat.completions.create(
                model=self._llm_model,
                messages=chat_messages,
                tools=tools or None,
                temperature=0.1,
            )
        except Exception as exc:
            raise ProviderUnavailableError(f"{self.name} LLM error: {exc}") from exc

        msg = completion.choices[0].message
        tool_calls: list[ToolCall] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

        return ModelTurn(
            provider_used=self.name,
            transcript=transcript,
            tool_calls=tool_calls,
            reply_text=(msg.content or "").strip() or None,
        )


class VoiceRouter:
    """Tries configured voice/LLM providers in order with timeout & fallback."""

    def __init__(self, providers: list[VoiceLLMProvider], timeout_seconds: float = 20.0) -> None:
        self._providers = providers
        self._timeout_seconds = timeout_seconds

    async def run_turn(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        audio_bytes: bytes | None = None,
        audio_mime: str | None = None,
    ) -> ModelTurn:
        if not self._providers:
            raise AllProvidersFailedError("No AI providers are configured. Set at least one API key in .env.")

        errors: list[str] = []
        for provider in self._providers:
            try:
                return await asyncio.wait_for(
                    provider.run_turn(
                        system_prompt=system_prompt,
                        messages=messages,
                        tools=tools,
                        audio_bytes=audio_bytes,
                        audio_mime=audio_mime,
                    ),
                    timeout=self._timeout_seconds,
                )
            except (ProviderUnavailableError, TimeoutError, asyncio.TimeoutError, Exception) as exc:
                errors.append(f"{provider.name}: {exc}")

        raise AllProvidersFailedError("All configured AI providers failed: " + " | ".join(errors))


def build_voice_router(settings: Settings) -> VoiceRouter:
    providers: list[VoiceLLMProvider] = []
    if settings.gemini_api_key:
        providers.append(GeminiVoiceProvider(settings.gemini_api_key, settings.gemini_model))
    if settings.groq_api_key:
        providers.append(
            OpenAICompatibleVoiceProvider(
                name="groq",
                api_key=settings.groq_api_key,
                stt_model=settings.groq_stt_model,
                llm_model=settings.groq_llm_model,
                base_url="https://api.groq.com/openai/v1",
            )
        )
    if settings.openai_api_key:
        providers.append(
            OpenAICompatibleVoiceProvider(
                name="openai",
                api_key=settings.openai_api_key,
                stt_model=settings.openai_stt_model,
                llm_model=settings.openai_llm_model,
            )
        )
    return VoiceRouter(providers=providers, timeout_seconds=settings.provider_timeout_seconds)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_voice.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add novel_agent/voice/__init__.py novel_agent/voice/router.py tests/test_voice.py
git commit -m "feat: add multi-provider voice router with Gemini -> Groq -> OpenAI fallback"
```

---

### Task 5: Custom Async Voice Agent Loop & Confirmation Policy

**Files:**
- Create: `novel_agent/agent/__init__.py`
- Create: `novel_agent/agent/orchestrator.py`
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes: `StorageRepository`, `NovelFullScraper`, `VoiceRouter`, shared dataclasses from `novel_agent/models.py`
- Produces: `VoiceAgent(router, scraper, storage, max_auto_batch: int = 30, max_steps: int = 5)` with:
  - `async def handle_voice(audio_bytes: bytes, audio_mime: str, on_status=None) -> AgentResult`
  - `async def handle_text(text: str, on_status=None) -> AgentResult`

- [ ] **Step 1: Write the failing test (`tests/test_agent.py`)**

```python
import pytest

from novel_agent.agent.orchestrator import VoiceAgent
from novel_agent.models import (
    ChapterContent,
    DownloadBatchResult,
    ModelTurn,
    NovelSearchResult,
    ToolCall,
)
from novel_agent.storage.repository import StorageRepository


class StubRouter:
    def __init__(self, turns: list[ModelTurn]):
        self._turns = list(turns)

    async def run_turn(self, system_prompt, messages, tools, audio_bytes=None, audio_mime=None):
        return self._turns.pop(0)


class StubScraper:
    async def search_novels(self, query: str, limit: int = 5):
        return [
            NovelSearchResult(
                slug="shadow-slave",
                title="Shadow Slave",
                url="https://novelfull.com/shadow-slave.html",
                latest_chapter="Chapter 1800",
            )
        ]

    async def fetch_chapters(self, novel_slug, novel_title, start_chapter, count, on_progress=None):
        chapters = [
            ChapterContent(
                number=n,
                title=f"Chapter {n}",
                url=f"https://novelfull.com/{novel_slug}/ch-{n}.html",
                paragraphs=[f"Body of chapter {n}."],
            )
            for n in range(start_chapter, start_chapter + count)
        ]
        if on_progress:
            await on_progress(len(chapters), len(chapters))
        return DownloadBatchResult(
            novel_slug=novel_slug,
            novel_title=novel_title,
            chapters=chapters,
            failed_chapters=[],
        )


@pytest.mark.asyncio
async def test_agent_auto_downloads_small_batch():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()
    await storage.upsert_novel("shadow-slave", "Shadow Slave", "https://novelfull.com/shadow-slave.html", 120)
    await storage.set_active_novel("shadow-slave")

    router = StubRouter(
        [
            ModelTurn(
                provider_used="gemini",
                transcript="Download the next 3 chapters",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="download_chapters",
                        arguments={"novel_slug": "shadow-slave", "start_chapter": 121, "count": 3},
                    )
                ],
            ),
            ModelTurn(
                provider_used="gemini",
                reply_text="Downloaded chapters 121 to 123 of Shadow Slave. Ready for lunch!",
            ),
        ]
    )

    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage)
    result = await agent.handle_voice(b"audio", "audio/webm")

    assert result.provider == "gemini"
    assert [c.number for c in result.chapters] == [121, 122, 123]
    assert result.novel is not None
    assert result.novel.last_chapter == 123
    await storage.close()


@pytest.mark.asyncio
async def test_agent_asks_confirmation_for_large_batch():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()
    await storage.upsert_novel("shadow-slave", "Shadow Slave", "https://novelfull.com/shadow-slave.html", 100)
    await storage.set_active_novel("shadow-slave")

    router = StubRouter(
        [
            ModelTurn(
                provider_used="groq",
                transcript="Download 50 chapters",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="download_chapters",
                        arguments={"novel_slug": "shadow-slave", "start_chapter": 101, "count": 50},
                    )
                ],
            )
        ]
    )

    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage, max_auto_batch=30)
    result = await agent.handle_voice(b"audio", "audio/webm")

    assert result.chapters == []
    assert len(result.choices) == 2
    assert "50 chapters" in result.reply
    await storage.close()


@pytest.mark.asyncio
async def test_agent_direct_download_slash_command_works_without_llm():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()
    await storage.upsert_novel("shadow-slave", "Shadow Slave", "https://novelfull.com/shadow-slave.html", 10)
    await storage.set_active_novel("shadow-slave")

    agent = VoiceAgent(router=StubRouter([]), scraper=StubScraper(), storage=storage)
    result = await agent.handle_text("/download 11 2")

    assert result.provider == "direct"
    assert [c.number for c in result.chapters] == [11, 12]
    await storage.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_agent.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'novel_agent.agent'`

- [ ] **Step 3: Implement `novel_agent/agent/__init__.py` and `novel_agent/agent/orchestrator.py`**

Create `novel_agent/agent/__init__.py`:
```python
from novel_agent.agent.orchestrator import VoiceAgent

__all__ = ["VoiceAgent"]
```

Create `novel_agent/agent/orchestrator.py`:
```python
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
                    "confirmed": {"type": "boolean", "description": "True only if user explicitly confirmed >30 chapters"},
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
        match = re.match(r"^/download\s+(\d+)\s+(\d+)(?:\s+([a-z0-9-]+))?$", text.strip(), re.IGNORECASE)
        if not match:
            return None

        start_ch = int(match.group(1))
        count = min(int(match.group(2)), 100)
        slug_override = match.group(3)

        novel = (
            await self._storage.get_novel(slug_override)
            if slug_override
            else await self._storage.get_active_novel()
        )
        if novel is None:
            return AgentResult(
                reply="No active novel is set yet. Search or select a novel first.",
                provider="direct",
            )

        return await self._execute_download(novel, start_ch, count, provider="direct", on_status=on_status)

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
            await self._emit(on_status, f"Downloading {novel.title} Ch. {start_chapter}–{end_chapter} ({done}/{total})...")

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
            reply = f"Could not fetch chapters {start_chapter}–{end_chapter} of {novel.title}. Please check the chapter range."
        elif batch.failed_chapters:
            failed_str = ", ".join(str(n) for n in batch.failed_chapters)
            reply = (
                f"Downloaded {len(batch.chapters)} chapters of {novel.title} "
                f"(failed: Ch. {failed_str}). Saved offline!"
            )
        else:
            reply = f"Downloaded {novel.title} Ch. {start_chapter}–{end_chapter} ({len(batch.chapters)} chapters). Ready for offline reading!"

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
            turn = await self._router.run_turn(
                system_prompt=system_prompt,
                messages=messages,
                tools=TOOLS_SCHEMA,
                audio_bytes=audio_bytes if step == 0 else None,
                audio_mime=audio_mime if step == 0 else None,
            )
            provider_used = turn.provider_used
            if step == 0 and turn.transcript:
                transcript = turn.transcript
                messages.append({"role": "user", "content": transcript})

            if not turn.tool_calls:
                reply = turn.reply_text or "Done!"
                self._remember(transcript or user_text, reply)
                return AgentResult(
                    reply=reply,
                    provider=provider_used,
                    transcript=transcript,
                    novel=downloaded_novel,
                    chapters=downloaded_chapters,
                    failed_chapters=failed_chapters,
                )

            for call in turn.tool_calls:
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
                    self._remember(transcript or user_text, question)
                    return AgentResult(
                        reply=question,
                        provider=provider_used,
                        transcript=transcript,
                        choices=choices,
                    )

                if name == "get_library":
                    tool_output = await self._library_snapshot()
                elif name == "search_novel":
                    query = str(args.get("query", "")).strip()
                    await self._emit(on_status, f"Searching NovelFull for '{query}'...")
                    found = await self._scraper.search_novels(query, limit=5)
                    tool_output = [r.to_dict() for r in found]
                elif name == "set_active_novel":
                    record = await self._storage.upsert_novel(
                        slug=str(args["novel_slug"]),
                        title=str(args["title"]),
                        url=str(args["url"]),
                        last_chapter=args.get("chapter_number"),
                    )
                    await self._storage.set_active_novel(record.slug)
                    tool_output = record.to_dict()
                elif name == "download_chapters":
                    slug = str(args["novel_slug"])
                    start_ch = max(1, int(args["start_chapter"]))
                    count = max(1, int(args["count"]))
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
                        return AgentResult(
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
                    downloaded_novel = dl_result.novel
                    downloaded_chapters = dl_result.chapters
                    failed_chapters = dl_result.failed_chapters
                    tool_output = {
                        "downloaded_count": len(dl_result.chapters),
                        "failed_chapters": dl_result.failed_chapters,
                        "last_chapter": dl_result.novel.last_chapter if dl_result.novel else start_ch,
                    }
                else:
                    tool_output = {"error": f"Unknown tool: {name}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": name,
                        "content": json.dumps(tool_output),
                    }
                )

        fallback_reply = (
            f"Downloaded {len(downloaded_chapters)} chapters!"
            if downloaded_chapters
            else "I finished the steps, let me know if you need anything else."
        )
        self._remember(transcript or user_text, fallback_reply)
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_agent.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add novel_agent/agent/__init__.py novel_agent/agent/orchestrator.py tests/test_agent.py
git commit -m "feat: add custom async voice agent loop with confirmation guardrails"
```

---

### Task 6: FastAPI Backend, Passcode Auth & NDJSON Streaming Endpoints

**Files:**
- Create: `novel_agent/web/__init__.py`
- Create: `novel_agent/web/auth.py`
- Create: `novel_agent/web/app.py`
- Test: `tests/test_web.py`

**Interfaces:**
- Consumes: `Settings`, `StorageRepository`, `NovelFullScraper`, `VoiceRouter`, `VoiceAgent`
- Produces:
  - `create_session_token(secret: str) -> str` and `verify_session_token(token: str | None, secret: str) -> bool` in `novel_agent/web/auth.py`
  - `create_app(settings: Settings | None = None, agent: VoiceAgent | None = None, storage: StorageRepository | None = None) -> FastAPI` in `novel_agent/web/app.py`

- [ ] **Step 1: Write the failing test (`tests/test_web.py`)**

```python
import json

from fastapi.testclient import TestClient

from novel_agent.config import load_settings
from novel_agent.models import AgentResult, ChapterContent, NovelRecord
from novel_agent.storage.repository import StorageRepository
from novel_agent.web.app import create_app


class FakeAgent:
    async def handle_voice(self, audio_bytes, audio_mime, on_status=None):
        if on_status:
            await on_status("Listening...")
            await on_status("Downloading Shadow Slave Ch. 1–1 (1/1)...")
        return AgentResult(
            reply="Downloaded 1 chapter!",
            provider="gemini",
            transcript="Download chapter 1",
            novel=NovelRecord(slug="shadow-slave", title="Shadow Slave", url="https://novelfull.com/shadow-slave.html", last_chapter=1),
            chapters=[ChapterContent(number=1, title="Chapter 1", url="https://novelfull.com/shadow-slave/1.html", paragraphs=["Hello"])],
        )

    async def handle_text(self, text, on_status=None):
        if on_status:
            await on_status("Thinking...")
        return AgentResult(reply=f"Echo: {text}", provider="gemini")


def _make_client():
    settings = load_settings(env={"APP_PASSCODE": "1234", "SESSION_SECRET": "test-secret"})
    storage = StorageRepository("sqlite:///:memory:")
    app = create_app(settings=settings, agent=FakeAgent(), storage=storage)
    return TestClient(app)


def test_health_and_auth_protection():
    with _make_client() as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/api/library").status_code == 401

        bad = client.post("/api/auth/login", json={"passcode": "wrong"})
        assert bad.status_code == 401

        ok = client.post("/api/auth/login", json={"passcode": "1234"})
        assert ok.status_code == 200
        assert client.get("/api/library").status_code == 200


def test_voice_ndjson_streaming_and_progress_sync():
    with _make_client() as client:
        client.post("/api/auth/login", json={"passcode": "1234"})

        resp = client.post(
            "/api/voice",
            files={"audio": ("voice.webm", b"fake-webm-bytes", "audio/webm")},
        )
        assert resp.status_code == 200
        assert "application/x-ndjson" in resp.headers["content-type"]

        events = [json.loads(line) for line in resp.text.strip().splitlines()]
        assert events[0] == {"type": "status", "text": "Listening..."}
        assert events[-1]["type"] == "result"
        assert events[-1]["chapters"][0]["title"] == "Chapter 1"

        chat_resp = client.post("/api/chat", json={"text": "hello"})
        chat_events = [json.loads(line) for line in chat_resp.text.strip().splitlines()]
        assert chat_events[-1]["reply"] == "Echo: hello"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_web.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'novel_agent.web'`

- [ ] **Step 3: Implement `novel_agent/web/__init__.py`, `novel_agent/web/auth.py`, and `novel_agent/web/app.py`**

Create `novel_agent/web/__init__.py`:
```python
from novel_agent.web.app import create_app

__all__ = ["create_app"]
```

Create `novel_agent/web/auth.py`:
```python
from __future__ import annotations

import hashlib
import hmac
import time

SESSION_COOKIE_NAME = "novel_agent_session"
SESSION_MAX_AGE_SECONDS = 30 * 24 * 60 * 60


def create_session_token(secret: str, issued_at: int | None = None) -> str:
    ts = str(issued_at if issued_at is not None else int(time.time()))
    sig = hmac.new(secret.encode("utf-8"), ts.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{ts}.{sig}"


def verify_session_token(token: str | None, secret: str) -> bool:
    if not token or "." not in token:
        return False
    ts_str, provided_sig = token.split(".", 1)
    if not ts_str.isdigit():
        return False
    age = int(time.time()) - int(ts_str)
    if age < 0 or age > SESSION_MAX_AGE_SECONDS:
        return False
    expected_sig = hmac.new(secret.encode("utf-8"), ts_str.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided_sig, expected_sig)
```

Create `novel_agent/web/app.py`:
```python
from __future__ import annotations

import asyncio
import hmac
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from novel_agent.agent.orchestrator import VoiceAgent
from novel_agent.config import Settings, load_settings
from novel_agent.scraper.novelfull import NovelFullScraper
from novel_agent.storage.repository import StorageRepository
from novel_agent.voice.router import build_voice_router
from novel_agent.web.auth import (
    SESSION_COOKIE_NAME,
    SESSION_MAX_AGE_SECONDS,
    create_session_token,
    verify_session_token,
)

STATIC_DIR = Path(__file__).parent / "static"


class LoginPayload(BaseModel):
    passcode: str


class ChatPayload(BaseModel):
    text: str


class ProgressPayload(BaseModel):
    slug: str
    last_chapter: int


def _ndjson_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def create_app(
    settings: Settings | None = None,
    agent: Any | None = None,
    storage: StorageRepository | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    repo = storage or StorageRepository(cfg.database_url)
    scraper = NovelFullScraper(base_url=cfg.novelfull_base_url) if agent is None else None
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
        updated = await repo.update_progress(payload.slug, payload.last_chapter)
        if updated is None:
            raise HTTPException(status_code=404, detail="Novel not found")
        return {"novel": updated.to_dict()}

    async def _stream_agent_call(coro_factory: Any) -> AsyncIterator[str]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def on_status(text: str) -> None:
            await queue.put({"type": "status", "text": text})

        async def runner() -> None:
            try:
                result = await coro_factory(on_status)
                await queue.put(result.to_dict())
            except Exception as exc:
                await queue.put({"type": "error", "message": str(exc)})
            finally:
                await queue.put(None)

        task = asyncio.create_task(runner())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield _ndjson_line(item)
        finally:
            await task

    @app.post("/api/voice", dependencies=[Depends(require_auth)])
    async def post_voice(audio: UploadFile = File(...)) -> StreamingResponse:
        audio_bytes = await audio.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        if len(audio_bytes) > cfg.max_audio_bytes:
            raise HTTPException(status_code=413, detail="Audio file exceeds maximum allowed size")
        mime = audio.content_type or "audio/webm"
        return StreamingResponse(
            _stream_agent_call(lambda on_status: active_agent.handle_voice(audio_bytes, mime, on_status=on_status)),
            media_type="application/x-ndjson",
        )

    @app.post("/api/chat", dependencies=[Depends(require_auth)])
    async def post_chat(payload: ChatPayload) -> StreamingResponse:
        text = payload.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Empty message")
        return StreamingResponse(
            _stream_agent_call(lambda on_status: active_agent.handle_text(text, on_status=on_status)),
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_web.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add novel_agent/web/__init__.py novel_agent/web/auth.py novel_agent/web/app.py tests/test_web.py
git commit -m "feat: add FastAPI backend with passcode auth and NDJSON streaming endpoints"
```

---

### Task 7: Lightweight Offline-First PWA Frontend & Docker Deployment

**Files:**
- Create: `novel_agent/web/static/index.html`
- Create: `novel_agent/web/static/styles.css`
- Create: `novel_agent/web/static/db.js`
- Create: `novel_agent/web/static/app.js`
- Create: `novel_agent/web/static/sw.js`
- Create: `novel_agent/web/static/manifest.json`
- Create: `Dockerfile`
- Create: `README.md`
- Test: `tests/test_pwa_assets.py`

**Interfaces:**
- Consumes: FastAPI endpoints (`/api/auth/status`, `/api/auth/login`, `/api/voice`, `/api/chat`, `/api/library`, `/api/progress`)
- Produces: Installable offline-first PWA served at `/`, `/sw.js`, `/manifest.json`, `/static/*`, plus container image via `Dockerfile`.

- [ ] **Step 1: Write the failing test (`tests/test_pwa_assets.py`)**

```python
from fastapi.testclient import TestClient

from novel_agent.config import load_settings
from novel_agent.storage.repository import StorageRepository
from novel_agent.web.app import create_app


def test_pwa_shell_and_offline_assets_served():
    settings = load_settings(env={"APP_PASSCODE": ""})
    app = create_app(settings=settings, storage=StorageRepository("sqlite:///:memory:"))

    with TestClient(app) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "Novel Voice Reader" in index.text
        assert "https://fonts.googleapis.com" not in index.text

        sw = client.get("/sw.js")
        assert sw.status_code == 200
        assert "caches.open" in sw.text

        manifest = client.get("/manifest.json")
        assert manifest.status_code == 200
        assert manifest.json()["display"] == "standalone"

        db_js = client.get("/static/db.js")
        assert db_js.status_code == 200
        assert "indexedDB" in db_js.text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pwa_assets.py -v`
Expected: FAIL with 404 on `/` (static directory not yet created)

- [ ] **Step 3: Create the lightweight PWA files (`manifest.json`, `sw.js`, `db.js`, `styles.css`, `index.html`, `app.js`)**

Create `novel_agent/web/static/manifest.json`:
```json
{
  "name": "Novel Voice Reader",
  "short_name": "NovelVoice",
  "start_url": "/",
  "display": "standalone",
  "background_color": "#16181d",
  "theme_color": "#16181d",
  "description": "Voice agent to download NovelFull chapters for offline reading"
}
```

Create `novel_agent/web/static/sw.js`:
```javascript
const CACHE_NAME = "novel-voice-reader-v1";
const SHELL_ASSETS = [
  "/",
  "/manifest.json",
  "/static/styles.css",
  "/static/db.js",
  "/static/app.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (url.pathname.startsWith("/api/") || url.pathname === "/health") {
    return;
  }
  event.respondWith(
    caches.match(event.request).then((cached) => {
      return cached || fetch(event.request).catch(() => caches.match("/"));
    })
  );
});
```

Create `novel_agent/web/static/db.js`:
```javascript
const DB_NAME = "novel_voice_offline_db";
const DB_VERSION = 1;

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains("novels")) {
        db.createObjectStore("novels", { keyPath: "slug" });
      }
      if (!db.objectStoreNames.contains("chapters")) {
        const store = db.createObjectStore("chapters", { keyPath: "key" });
        store.createIndex("by_slug", "slug", { unique: false });
      }
      if (!db.objectStoreNames.contains("settings")) {
        db.createObjectStore("settings", { keyPath: "id" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveNovelAndChapters(novel, chapters) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(["novels", "chapters"], "readwrite");
    const novelStore = tx.objectStore("novels");
    const chapterStore = tx.objectStore("chapters");
    const now = new Date().toISOString();

    novelStore.put({
      slug: novel.slug,
      title: novel.title,
      lastReadChapter: novel.last_chapter || (chapters[0]?.number ?? 1),
      updatedAt: now,
    });

    for (const ch of chapters) {
      chapterStore.put({
        key: `${novel.slug}:${ch.number}`,
        slug: novel.slug,
        number: ch.number,
        title: ch.title,
        paragraphs: ch.paragraphs,
        downloadedAt: now,
      });
    }

    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listOfflineNovels() {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(["novels", "chapters"], "readonly");
    const novelsReq = tx.objectStore("novels").getAll();
    const chaptersReq = tx.objectStore("chapters").getAll();
    tx.oncomplete = () => {
      const counts = {};
      for (const ch of chaptersReq.result) {
        if (!counts[ch.slug]) counts[ch.slug] = [];
        counts[ch.slug].push(ch.number);
      }
      const list = novelsReq.result.map((n) => {
        const nums = (counts[n.slug] || []).sort((a, b) => a - b);
        return {
          ...n,
          chapterCount: nums.length,
          minChapter: nums[0] ?? null,
          maxChapter: nums[nums.length - 1] ?? null,
        };
      });
      list.sort((a, b) => (b.updatedAt || "").localeCompare(a.updatedAt || ""));
      resolve(list);
    };
    tx.onerror = () => reject(tx.error);
  });
}

export async function getChaptersForNovel(slug) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("chapters", "readonly");
    const idx = tx.objectStore("chapters").index("by_slug");
    const req = idx.getAll(slug);
    req.onsuccess = () => {
      const chapters = req.result.sort((a, b) => a.number - b.number);
      resolve(chapters);
    };
    req.onerror = () => reject(req.error);
  });
}

export async function deleteOfflineNovel(slug) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(["novels", "chapters"], "readwrite");
    tx.objectStore("novels").delete(slug);
    const idx = tx.objectStore("chapters").index("by_slug");
    const req = idx.getAllKeys(slug);
    req.onsuccess = () => {
      const store = tx.objectStore("chapters");
      for (const key of req.result) store.delete(key);
    };
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function loadReaderSettings() {
  const db = await openDB();
  return new Promise((resolve) => {
    const tx = db.transaction("settings", "readonly");
    const req = tx.objectStore("settings").get("reader");
    req.onsuccess = () => {
      resolve(
        req.result || {
          id: "reader",
          theme: "dark",
          fontSize: 18,
          fontFamily: "serif",
          lineHeight: 1.75,
          positions: {},
        }
      );
    };
    req.onerror = () =>
      resolve({ id: "reader", theme: "dark", fontSize: 18, fontFamily: "serif", lineHeight: 1.75, positions: {} });
  });
}

export async function saveReaderSettings(settings) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("settings", "readwrite");
    tx.objectStore("settings").put({ ...settings, id: "reader" });
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}
```

Create `novel_agent/web/static/styles.css`:
```css
:root {
  --bg: #14171c;
  --surface: #1e232b;
  --text: #e6e9ef;
  --muted: #9aa4b2;
  --accent: #3b82f6;
  --accent-hover: #2563eb;
  --border: #2d3440;
  --danger: #ef4444;
}

body.theme-light {
  --bg: #f4f4f4;
  --surface: #ffffff;
  --text: #1f242c;
  --muted: #5c6573;
  --border: #dddddd;
}

body.theme-sepia {
  --bg: #f4ecd8;
  --surface: #fbf6e9;
  --text: #3a2e1f;
  --muted: #78664e;
  --border: #dfd2b5;
}

* { box-sizing: border-box; }

body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  min-height: 100vh;
}

.topbar {
  position: sticky;
  top: 0;
  z-index: 10;
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.75rem 1rem;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}

.brand { font-weight: 700; font-size: 1rem; }

.tabs { display: flex; gap: 0.5rem; }

button {
  cursor: pointer;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  border-radius: 8px;
  padding: 0.5rem 0.85rem;
  font-size: 0.9rem;
}

button.primary {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}

button.primary:hover { background: var(--accent-hover); }
button.danger { border-color: var(--danger); color: var(--danger); }

.container {
  max-width: 780px;
  margin: 0 auto;
  padding: 1rem;
}

.hidden { display: none !important; }

.voice-card, .shelf-card, .auth-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.25rem;
  margin-bottom: 1rem;
}

.mic-area {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.75rem;
  margin: 0.5rem 0 1rem;
}

.mic-btn {
  width: 84px;
  height: 84px;
  border-radius: 50%;
  font-size: 1.75rem;
  background: var(--accent);
  border: none;
  color: #fff;
  box-shadow: 0 4px 16px rgba(59, 130, 246, 0.35);
}

.mic-btn.recording {
  background: var(--danger);
  box-shadow: 0 0 0 8px rgba(239, 68, 68, 0.25);
}

.status-box {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.75rem;
  font-size: 0.95rem;
  min-height: 2.75rem;
  margin-bottom: 0.75rem;
}

.choices {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-bottom: 0.75rem;
}

.chat-form {
  display: flex;
  gap: 0.5rem;
}

.chat-form input, .auth-card input, select {
  flex: 1;
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.6rem 0.75rem;
  font-size: 0.95rem;
}

.novel-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.75rem;
  padding: 0.75rem 0;
  border-bottom: 1px solid var(--border);
}

.novel-item:last-child { border-bottom: none; }
.novel-meta { color: var(--muted); font-size: 0.85rem; }

/* NovelFull-style Reader */
.reader-header {
  text-align: center;
  margin-bottom: 1rem;
}

.reader-nav {
  display: flex;
  gap: 0.5rem;
  justify-content: center;
  align-items: center;
  flex-wrap: wrap;
  margin: 1rem 0;
}

.reader-settings {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  justify-content: center;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.75rem;
  margin-bottom: 1rem;
}

.reader-body {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.5rem 1.25rem;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 18px;
  line-height: 1.75;
}

.reader-body.font-sans {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

.reader-body p {
  margin: 0 0 1.15em;
}
```

Create `novel_agent/web/static/index.html`:
```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Novel Voice Reader</title>
  <link rel="manifest" href="/manifest.json" />
  <link rel="stylesheet" href="/static/styles.css" />
</head>
<body class="theme-dark">
  <header class="topbar">
    <div class="brand">Novel Voice Reader</div>
    <nav class="tabs">
      <button id="tab-home" class="primary" type="button">Voice &amp; Library</button>
      <button id="tab-reader" type="button">Reader</button>
    </nav>
  </header>

  <main class="container">
    <section id="auth-view" class="auth-card hidden">
      <h2>Enter Passcode</h2>
      <p class="novel-meta">Sign in once on this device to use the voice agent.</p>
      <form id="login-form" class="chat-form">
        <input id="passcode-input" type="password" placeholder="Passcode" required />
        <button class="primary" type="submit">Unlock</button>
      </form>
      <p id="auth-error" class="novel-meta"></p>
    </section>

    <section id="home-view">
      <div class="voice-card">
        <div class="mic-area">
          <button id="mic-btn" class="mic-btn" type="button" aria-label="Record voice command">🎙️</button>
          <span id="mic-hint" class="novel-meta">Tap to speak (e.g. "Download next 10 chapters")</span>
        </div>
        <div id="status-box" class="status-box">Ready. Offline chapters stay saved on your phone.</div>
        <div id="choices-box" class="choices"></div>
        <form id="chat-form" class="chat-form">
          <input id="chat-input" type="text" placeholder="Or type a command (/download 121 10)..." />
          <button class="primary" type="submit">Send</button>
        </form>
      </div>

      <div class="shelf-card">
        <h3>Offline Library (Saved on Device)</h3>
        <div id="offline-shelf"></div>
      </div>
    </section>

    <section id="reader-view" class="hidden">
      <div class="reader-header">
        <h2 id="reader-novel-title">No Novel Selected</h2>
        <div id="reader-chapter-title" class="novel-meta"></div>
      </div>

      <div class="reader-nav">
        <button id="prev-top" type="button">← Prev</button>
        <select id="chapter-select"></select>
        <button id="next-top" type="button">Next →</button>
        <button id="toggle-settings" type="button">Aa</button>
      </div>

      <div id="reader-settings" class="reader-settings hidden">
        <button data-theme="light" type="button">Light</button>
        <button data-theme="sepia" type="button">Sepia</button>
        <button data-theme="dark" type="button">Dark</button>
        <button id="font-dec" type="button">A-</button>
        <button id="font-inc" type="button">A+</button>
        <button id="font-toggle" type="button">Serif / Sans</button>
      </div>

      <article id="reader-body" class="reader-body"></article>

      <div class="reader-nav">
        <button id="prev-bottom" type="button">← Prev</button>
        <button id="next-bottom" type="button">Next →</button>
      </div>
    </section>
  </main>

  <script type="module" src="/static/app.js"></script>
</body>
</html>
```

Create `novel_agent/web/static/app.js`:
```javascript
import {
  deleteOfflineNovel,
  getChaptersForNovel,
  listOfflineNovels,
  loadReaderSettings,
  saveNovelAndChapters,
  saveReaderSettings,
} from "/static/db.js";

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}

const el = (id) => document.getElementById(id);

let mediaRecorder = null;
let audioChunks = [];
let readerSettings = null;
let currentNovelSlug = null;
let currentNovelTitle = "";
let currentChapters = [];
let currentIndex = 0;

function showTab(tab) {
  const isHome = tab === "home";
  el("home-view").classList.toggle("hidden", !isHome);
  el("reader-view").classList.toggle("hidden", isHome);
  el("tab-home").classList.toggle("primary", isHome);
  el("tab-reader").classList.toggle("primary", !isHome);
}

function setStatus(text) {
  el("status-box").textContent = text;
}

function renderChoices(choices) {
  const box = el("choices-box");
  box.innerHTML = "";
  for (const choice of choices || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "primary";
    btn.textContent = choice.label;
    btn.addEventListener("click", () => sendTextCommand(choice.value));
    box.appendChild(btn);
  }
}

async function readNdjsonStream(response) {
  if (response.status === 401) {
    el("auth-view").classList.remove("hidden");
    setStatus("Please unlock with your passcode first.");
    return;
  }
  if (!response.ok || !response.body) {
    setStatus(`Request failed (${response.status}).`);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      if (!line.trim()) continue;
      const evt = JSON.parse(line);
      if (evt.type === "status") {
        setStatus(evt.text);
      } else if (evt.type === "error") {
        setStatus(`Error: ${evt.message}`);
      } else if (evt.type === "result") {
        const providerTag = evt.provider ? ` (${evt.provider})` : "";
        setStatus(`${evt.reply}${providerTag}`);
        renderChoices(evt.choices);
        if (evt.novel && evt.chapters && evt.chapters.length > 0) {
          await saveNovelAndChapters(evt.novel, evt.chapters);
          await refreshOfflineShelf();
          await openNovelInReader(evt.novel.slug, evt.novel.title, evt.chapters[0].number);
        }
      }
    }
  }
}

async function sendTextCommand(text) {
  if (!navigator.onLine) {
    setStatus("You are offline — voice/text downloads need internet, but your Offline Library is ready below!");
    return;
  }
  renderChoices([]);
  setStatus("Sending...");
  const resp = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  await readNdjsonStream(resp);
}

async function sendVoiceBlob(blob, mimeType) {
  if (!navigator.onLine) {
    setStatus("You are offline — open a saved novel from your Offline Library below.");
    return;
  }
  renderChoices([]);
  const form = new FormData();
  const ext = mimeType.includes("mp4") ? "mp4" : "webm";
  form.append("audio", blob, `voice.${ext}`);
  const resp = await fetch("/api/voice", { method: "POST", body: form });
  await readNdjsonStream(resp);
}

async function toggleRecording() {
  const micBtn = el("mic-btn");
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    micBtn.classList.remove("recording");
    el("mic-hint").textContent = "Uploading voice command...";
    return;
  }

  if (!navigator.onLine) {
    setStatus("You are offline — voice downloads require internet.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "audio/mp4";
    audioChunks = [];
    mediaRecorder = new MediaRecorder(stream, { mimeType });
    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) audioChunks.push(e.data);
    };
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(audioChunks, { type: mimeType });
      el("mic-hint").textContent = 'Tap to speak (e.g. "Download next 10 chapters")';
      await sendVoiceBlob(blob, mimeType);
    };
    mediaRecorder.start();
    micBtn.classList.add("recording");
    el("mic-hint").textContent = "Recording... tap again to send";
  } catch (err) {
    setStatus(`Microphone unavailable: ${err.message}`);
  }
}

async function refreshOfflineShelf() {
  const shelf = el("offline-shelf");
  const novels = await listOfflineNovels();
  if (!novels.length) {
    shelf.innerHTML = '<p class="novel-meta">No offline chapters saved yet. Tap the mic before lunch to download some!</p>';
    return;
  }
  shelf.innerHTML = "";
  for (const novel of novels) {
    const row = document.createElement("div");
    row.className = "novel-item";

    const info = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = novel.title;
    const meta = document.createElement("div");
    meta.className = "novel-meta";
    meta.textContent = `${novel.chapterCount} chapters offline (Ch. ${novel.minChapter}–${novel.maxChapter})`;
    info.append(title, meta);

    const actions = document.createElement("div");
    actions.style.display = "flex";
    actions.style.gap = "0.5rem";

    const readBtn = document.createElement("button");
    readBtn.className = "primary";
    readBtn.type = "button";
    readBtn.textContent = "Read";
    readBtn.addEventListener("click", () => openNovelInReader(novel.slug, novel.title));

    const delBtn = document.createElement("button");
    delBtn.className = "danger";
    delBtn.type = "button";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", async () => {
      await deleteOfflineNovel(novel.slug);
      await refreshOfflineShelf();
    });

    actions.append(readBtn, delBtn);
    row.append(info, actions);
    shelf.appendChild(row);
  }
}

function applyReaderSettings() {
  document.body.className = `theme-${readerSettings.theme}`;
  const body = el("reader-body");
  body.style.fontSize = `${readerSettings.fontSize}px`;
  body.style.lineHeight = String(readerSettings.lineHeight);
  body.classList.toggle("font-sans", readerSettings.fontFamily === "sans");
}

async function openNovelInReader(slug, title, preferredChapter = null) {
  currentNovelSlug = slug;
  currentNovelTitle = title;
  currentChapters = await getChaptersForNovel(slug);
  if (!currentChapters.length) return;

  const savedPos = readerSettings.positions?.[slug];
  const targetChapter = preferredChapter ?? savedPos?.chapter ?? currentChapters[0].number;
  const idx = currentChapters.findIndex((c) => c.number === targetChapter);
  currentIndex = idx >= 0 ? idx : 0;

  const select = el("chapter-select");
  select.innerHTML = "";
  currentChapters.forEach((ch, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `Ch. ${ch.number}: ${ch.title}`;
    select.appendChild(opt);
  });

  renderCurrentChapter(savedPos?.chapter === targetChapter ? savedPos?.scrollY || 0 : 0);
  showTab("reader");
}

function renderCurrentChapter(scrollY = 0) {
  const ch = currentChapters[currentIndex];
  if (!ch) return;

  el("reader-novel-title").textContent = currentNovelTitle;
  el("reader-chapter-title").textContent = ch.title;
  el("chapter-select").value = String(currentIndex);

  const body = el("reader-body");
  body.innerHTML = "";
  for (const para of ch.paragraphs) {
    const p = document.createElement("p");
    p.textContent = para;
    body.appendChild(p);
  }

  const atStart = currentIndex <= 0;
  const atEnd = currentIndex >= currentChapters.length - 1;
  el("prev-top").disabled = atStart;
  el("prev-bottom").disabled = atStart;
  el("next-top").disabled = atEnd;
  el("next-bottom").disabled = atEnd;

  window.scrollTo(0, scrollY);
  persistPosition(ch.number, scrollY);
}

async function persistPosition(chapterNumber, scrollY) {
  if (!currentNovelSlug) return;
  readerSettings.positions = readerSettings.positions || {};
  readerSettings.positions[currentNovelSlug] = { chapter: chapterNumber, scrollY };
  await saveReaderSettings(readerSettings);

  if (navigator.onLine) {
    fetch("/api/progress", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ slug: currentNovelSlug, last_chapter: chapterNumber }),
    }).catch(() => {});
  }
}

async function checkAuth() {
  if (!navigator.onLine) return;
  try {
    const resp = await fetch("/api/auth/status");
    const data = await resp.json();
    el("auth-view").classList.toggle("hidden", data.authenticated);
  } catch {
    // Offline or unreachable — offline shelf still works.
  }
}

async function init() {
  readerSettings = await loadReaderSettings();
  applyReaderSettings();
  await refreshOfflineShelf();
  await checkAuth();

  el("tab-home").addEventListener("click", () => showTab("home"));
  el("tab-reader").addEventListener("click", () => showTab("reader"));
  el("mic-btn").addEventListener("click", toggleRecording);

  el("chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = el("chat-input");
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    await sendTextCommand(text);
  });

  el("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const passcode = el("passcode-input").value;
    const resp = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode }),
    });
    if (resp.ok) {
      el("auth-view").classList.add("hidden");
      el("auth-error").textContent = "";
    } else {
      el("auth-error").textContent = "Wrong passcode.";
    }
  });

  const stepChapter = (delta) => {
    const next = currentIndex + delta;
    if (next >= 0 && next < currentChapters.length) {
      currentIndex = next;
      renderCurrentChapter(0);
    }
  };

  el("prev-top").addEventListener("click", () => stepChapter(-1));
  el("prev-bottom").addEventListener("click", () => stepChapter(-1));
  el("next-top").addEventListener("click", () => stepChapter(1));
  el("next-bottom").addEventListener("click", () => stepChapter(1));

  el("chapter-select").addEventListener("change", (e) => {
    currentIndex = Number(e.target.value);
    renderCurrentChapter(0);
  });

  el("toggle-settings").addEventListener("click", () => {
    el("reader-settings").classList.toggle("hidden");
  });

  document.querySelectorAll("[data-theme]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      readerSettings.theme = btn.dataset.theme;
      applyReaderSettings();
      await saveReaderSettings(readerSettings);
    });
  });

  el("font-dec").addEventListener("click", async () => {
    readerSettings.fontSize = Math.max(14, readerSettings.fontSize - 2);
    applyReaderSettings();
    await saveReaderSettings(readerSettings);
  });

  el("font-inc").addEventListener("click", async () => {
    readerSettings.fontSize = Math.min(28, readerSettings.fontSize + 2);
    applyReaderSettings();
    await saveReaderSettings(readerSettings);
  });

  el("font-toggle").addEventListener("click", async () => {
    readerSettings.fontFamily = readerSettings.fontFamily === "serif" ? "sans" : "serif";
    applyReaderSettings();
    await saveReaderSettings(readerSettings);
  });
}

init();
```

- [ ] **Step 4: Create `Dockerfile` and `README.md`**

Create `Dockerfile`:
```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY novel_agent ./novel_agent

RUN pip install --no-cache-dir ".[postgres]"

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn novel_agent.web.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

Create `README.md`:
```markdown
# Novel Download Voice Agent

A personal, offline-first PWA voice agent that downloads web novel chapters from `novelfull.com` on voice command so you can read them offline in a clean NovelFull-style reader UI.

## Features
- **Voice-First PWA:** Tap the mic before lunch, speak naturally, and chapters stream straight into your phone's `IndexedDB` for 100% offline reading.
- **Multi-Provider AI Fallback:** Google Gemini (`gemini-3.5-flash-lite`) primary → Groq (`whisper-large-v3-turbo` + `openai/gpt-oss-20b`) → OpenAI (`gpt-transcribe` + `gpt-6-luna`).
- **Dual Storage:** Local SQLite by default; supports Supabase/PostgreSQL via `DATABASE_URL` for free ephemeral cloud hosts.
- **Offline Reader UI:** Light / Sepia / Dark themes, font size & family toggles, chapter picker, and automatic resume.

## Local Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
# Add at least one API key (GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY) and APP_PASSCODE
uvicorn novel_agent.web.app:app --reload
```

## Running Tests
```bash
pytest -v
```
```

- [ ] **Step 5: Run full test suite**

Run: `pytest -v`
Expected: PASS (all tests across config, storage, scraper, voice, agent, web, and pwa assets pass)

- [ ] **Step 6: Commit**

```bash
git add novel_agent/web/static/ Dockerfile README.md tests/test_pwa_assets.py
git commit -m "feat: add offline-first PWA reader frontend and Docker deployment config"
```
