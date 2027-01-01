# Novel Download Voice Agent — Design Specification

**Date:** 2027-01-01  
**Status:** Draft for Review  
**Target Source:** `https://novelfull.com/`  
**Primary Interface:** Lightweight Offline-First Web App (PWA)  
**Future Extension:** Telegram Bot adapter (shares the exact same core backend)

---

## 1. Problem & Goal

The user reads web novels from `novelfull.com` during lunch in an area without internet access. Before heading to lunch (while online), the user wants to speak naturally to a personal voice agent (e.g., *"Download the next 10 chapters of what I'm reading"* or *"Grab chapters 50 to 58 of Shadow Slave"*), have the agent fetch and save those chapters onto their phone, and read them downstairs completely offline in a clean, NovelFull-style reading UI.

### Core Requirements
- **Unified Interface:** Talk to the agent and read offline chapters in the same lightweight web app (installable PWA on the phone's Home Screen).
- **100% Offline Reading:** Downloaded chapters and reader UI must work with zero internet connectivity (Service Worker + `IndexedDB`).
- **24/7 Cloud-Hosted:** Runs lightweight in Docker on Railway, Render, or Fly.io so it works even when the user's laptop is off.
- **Resilient Voice AI:** Uses Google Gemini as the primary provider, with automatic fallback to Groq and OpenAI on rate limits (`429`), service errors (`503`), or timeouts.
- **Decoupled Core:** All voice, agent, scraping, and storage logic lives outside the web layer so a Telegram bot interface can be plugged in later without rewriting business logic.

---

## 2. High-Level Architecture

The Python 3.12 application is organized into 5 focused, independent modules:

```text
novel_agent/
├── config.py          # Typed settings loaded from .env (keys, model IDs, DB URL, passcode)
├── voice/             # Multi-provider voice & tool-calling router (Gemini -> Groq -> OpenAI)
├── agent/             # Custom async tool-calling loop + confirmation policy
├── scraper/           # NovelFull async search, chapter index, and chapter text extractor
├── storage/           # Dual-backend repository (SQLite default, Postgres/Supabase via DATABASE_URL)
└── web/               # FastAPI server (NDJSON streaming endpoints, passcode auth, static PWA)
    └── static/        # Lightweight Vanilla HTML/CSS/JS PWA (Service Worker + IndexedDB + Reader UI)
```

### Key Architectural Boundary
- `web/` only handles HTTP, authentication, streaming serialization, and serving static PWA files.
- `agent/` owns conversation orchestration and tool execution, taking an async `on_status(message)` callback so any interface (Web NDJSON stream or future Telegram status edits) can display live progress.
- `voice/`, `scraper/`, and `storage/` have no knowledge of FastAPI or Telegram and are independently testable.

---

## 3. Component Design

### 3.1 `voice/` — Multi-Provider Voice & Agent Router

Defines a single internal protocol (`VoiceLLMProvider`) that accepts:
- User input: either raw audio bytes + MIME type (`audio/webm`, `audio/mp4`, `audio/ogg`) or plain text
- Conversation context + current reading library summary
- Tool schemas (JSON Schema)

And returns a normalized `ModelTurn`:
- `transcript: str | None` (what the user said, when audio was provided)
- `tool_calls: list[ToolCall]`
- `reply_text: str | None`
- `provider_used: str` (e.g., `"gemini"`, `"groq"`, `"openai"`)

#### Provider Chain (Configured via `.env`)
1. **Primary — Google Gemini (`gemini-3.5-flash-lite`)**
   - Sends audio bytes directly as inline multimodal input alongside system prompt + tool definitions in **one API call**.
2. **Fallback #1 — Groq (`whisper-large-v3-turbo` + `openai/gpt-oss-20b`)**
   - Step 1: Transcribes audio via Groq Audio Transcriptions API (`whisper-large-v3-turbo`).
   - Step 2: Runs tool-calling chat completion with `openai/gpt-oss-20b` (OpenAI-compatible client).
3. **Fallback #2 — OpenAI (`gpt-transcribe` + `gpt-6-luna`)**
   - Step 1: Transcribes audio via OpenAI Audio Transcriptions API (`gpt-transcribe`).
   - Step 2: Runs tool-calling chat completion with `gpt-6-luna` (or `gpt-5-nano` via `.env` override).

#### Fallback Rules
- Only providers with a non-empty API key in `.env` are registered in the chain.
- Trigger fallback on HTTP `429`, `500`, `502`, `503`, `504`, network errors, or request timeouts (default 20s per provider).
- Do not silently swallow all failures: if every configured provider fails, raise `AllProvidersFailedError` so the UI shows a clear error and offers a direct non-AI fallback command (`/download <start> <count>`).

---

### 3.2 `agent/` — Custom Tool-Calling Agent Loop

A clean, bounded async loop (max 5 tool-calling iterations per turn) without a heavy agent framework.

#### Tools Exposed to the Model
1. `search_novel(query: str)` — Searches `novelfull.com` and returns top matching novels (`slug`, `title`, `url`, `latest_chapter`).
2. `get_library()` — Returns the user's saved novels, active novel, and last downloaded/read chapter numbers.
3. `set_active_novel(novel_slug: str, title: str, url: str, chapter_number: int | None)` — Sets or updates the active novel bookmark.
4. `download_chapters(novel_slug: str, start_chapter: int, count: int)` — Fetches the requested chapter range from NovelFull, updates `last_chapter` in storage, and returns the chapter payloads to be streamed to the PWA.
5. `ask_user(question: str, options: list[ChoiceOption] | None)` — Ends the turn early with a clarifying question and optional tappable quick-reply buttons.

#### Confirmation Policy (Fast by Default, Safe When Uncertain)
- **Auto-download immediately (no extra prompt)** when:
  - Intent is clear (e.g., *"next 10 chapters"* with an active novel, or exact top novel match with a clear range), AND
  - Batch size is `<= 30` chapters.
- **Ask user first (using `ask_user` with tappable buttons)** when:
  - Audio is unclear or missing a novel when no active novel exists;
  - `search_novel` returns multiple close/ambiguous matches;
  - Requested batch size is `> 30` chapters (guards against mishearing *"15"* as *"50"*).

---

### 3.3 `scraper/` — NovelFull Fetcher (`novelfull.com`)

Uses `httpx.AsyncClient` + `BeautifulSoup4` (`lxml` parser) with realistic browser headers.

#### Public Interface
- `search_novels(query: str, limit: int = 5) -> list[NovelSearchResult]`
  - Calls `https://novelfull.com/search?keyword=<query>` and parses novel title, relative slug, absolute URL, and latest chapter metadata.
- `get_chapter_list(novel_slug: str) -> list[ChapterRef]`
  - Fetches the novel's page and resolves paginated chapter lists (`?page=1`, `?page=2`, ...) as needed to locate the exact requested chapter range.
- `fetch_chapter(chapter_url: str) -> ChapterContent`
  - Extracts the chapter title and clean paragraph list from the main chapter container, stripping ads, `<script>`, `<style>`, and site watermarks.
- `fetch_chapters(novel_slug: str, start_chapter: int, count: int, on_progress=None) -> DownloadBatchResult`
  - Concurrency cap: max 3 concurrent HTTP requests (`asyncio.Semaphore(3)`) with a small polite delay (`0.25s`) and up to 3 retries with exponential backoff per chapter.
  - **Partial failure handling:** If a subset of chapters fails after retries, still returns all successfully downloaded chapters alongside a `failed_chapters` list so the user still has chapters to read at lunch.

---

### 3.4 `storage/` — Dual-Backend Reading State

Provides a small async repository interface (`StorageRepository`) backed by **SQLite by default** and **PostgreSQL / Supabase** when `DATABASE_URL` points to Postgres.

- **Default (`DATABASE_URL` unset or `sqlite:///...`):** Local SQLite file (`data/novel_agent.db`), ideal for local development, tests (`:memory:`), and cloud hosts with persistent volumes (Railway, Fly.io, VPS).
- **Cloud Ephemeral Host (`DATABASE_URL=postgresql://...`):** Connects to Supabase Postgres (or any Postgres DB) so bookmarks survive container restarts and redeploys on free tiers like Render Free.

#### Schema (3 Tables)
1. **`novels`**
   - `slug` (PK, text), `title` (text), `url` (text), `last_chapter` (int), `updated_at` (timestamp)
2. **`user_state`**
   - `id` (PK, int, single-user row `1`), `active_novel_slug` (text nullable), `pending_context_json` (text nullable), `updated_at` (timestamp)
3. **`download_history`**
   - `id` (PK, autoincrement), `novel_slug` (text), `start_chapter` (int), `end_chapter` (int), `chapter_count` (int), `provider_used` (text), `created_at` (timestamp)

---

### 3.5 `web/` — FastAPI Backend & Lightweight Offline PWA

#### Authentication
- Single-user passcode protection via `APP_PASSCODE` environment variable.
- `POST /api/auth/login` verifies the passcode and sets a signed, `HttpOnly`, `SameSite=Lax` session cookie valid for 30 days.
- All `/api/*` routes (except `/api/auth/login` and `/health`) require a valid session cookie.

#### HTTP Endpoints
- `GET /` — Serves the PWA (`index.html`).
- `GET /health` — Returns `{"status": "ok"}` for cloud platform health checks.
- `POST /api/auth/login` / `POST /api/auth/logout` — Passcode sign-in/out.
- `POST /api/voice` — **Single-call NDJSON streaming (`application/x-ndjson`)**:
  - Request: `multipart/form-data` containing `audio` file (`webm`/`mp4`/`ogg`).
  - Streamed response lines:
    - `{"type": "status", "text": "Listening..."}`
    - `{"type": "transcript", "text": "Download the next 10 chapters"}`
    - `{"type": "status", "text": "Downloading Shadow Slave Ch. 121–130 (4/10)..."}`
    - `{"type": "result", "reply": "...", "provider": "gemini", "choices": [...], "novel": {...}, "chapters": [...], "failed_chapters": [...]}`
    - Or on fatal error: `{"type": "error", "message": "..."}`
- `POST /api/chat` — **Single-call NDJSON streaming** for typed messages, `/download <start> <count>` non-AI fallback, or tapping confirmation buttons.
- `GET /api/library` — Returns saved novels and active novel from server storage.
- `POST /api/progress` — Syncs the user's latest read chapter from the phone back to server storage when online.

#### Lightweight Frontend PWA (`novel_agent/web/static/`)
Built with **zero frontend build tools** (plain HTML, CSS, and modular ES6 JavaScript) so the bundle is tiny, fast to load, and trivial to cache offline:
- **`manifest.json` + `sw.js` (Service Worker):** Cache-first for the app shell (`/`, CSS, JS, icons) so launching from the Home Screen works instantly in airplane mode.
- **`db.js` (`IndexedDB` wrapper):**
  - Object store `novels`: `{ slug, title, lastReadChapter, updatedAt }`
  - Object store `chapters`: `{ key: "<slug>:<number>", slug, number, title, paragraphs, downloadedAt }`
  - Object store `settings`: `{ theme, fontSize, fontFamily, lineHeight, scrollPositions }`
- **UI Views (Single Page, 2 Clean Tabs):**
  1. **Voice & Library View:**
     - Large tap-to-record Mic button (`MediaRecorder` API with automatic format detection for Chrome `audio/webm` and Safari `audio/mp4`) + compact text input bar.
     - Live streaming status area + tappable confirmation buttons when the agent asks for clarification.
     - Offline Library shelf showing every novel & chapter range currently saved on the phone (`IndexedDB`), with a "Delete old chapters" cleanup button.
  2. **NovelFull-Style Offline Reader View:**
     - Clean centered reading layout modeled after NovelFull.
     - Top and bottom **Prev / Next Chapter** buttons + **Chapter Picker** dropdown.
     - Collapsible Reader Settings bar: **Light / Sepia / Dark** theme, **Font Size (`A-` / `A+`)**, **Font Family (Serif / Sans)**, and **Line Height**.
     - Auto-saves current chapter and scroll offset to `IndexedDB`, and best-effort syncs `last_chapter` to `POST /api/progress` when online.

---

## 4. Error Handling & Edge Cases

- **No Internet on Phone:** Service Worker serves the cached app shell; Reader View and Offline Library work normally from `IndexedDB`. Voice button displays a clear *"You're offline — voice downloads require internet"* notice while keeping all saved chapters readable.
- **Provider Rate Limit (`429`) / Outage (`503`):** Automatically falls through `Gemini → Groq → OpenAI`; the final result subtly tags which provider answered (`via Gemini`, `via Groq`, `via OpenAI`).
- **All AI Providers Unavailable:** User can still type `/download 121 10` in the text input to download directly from the active novel without calling any LLM.
- **NovelFull HTML Layout Change or Partial Failure:** Scraper validates non-empty chapter paragraphs and reports specific failed chapter numbers without discarding successfully downloaded chapters.
- **Large Audio Recording:** Caps browser recording at 60 seconds and enforces a 10 MB upload limit on `POST /api/voice`.

---

## 5. Testing Strategy (`pytest`)

Every module has isolated unit tests that run offline with zero live API or network calls:
- **`tests/test_scraper.py`:** Parses saved NovelFull HTML fixtures (search results, multi-page chapter lists, chapter body cleaning, ad stripping, retry & partial-failure handling).
- **`tests/test_voice.py`:** Verifies Gemini native audio request shaping, Groq two-step STT+tool call, OpenAI two-step STT+tool call, and automatic fallback on `429`/`503`/timeout.
- **`tests/test_agent.py`:** Tests auto-download for clear commands, `ask_user` disambiguation for multiple novel matches, `ask_user` confirmation for batches `> 30` chapters, and bookmark updates.
- **`tests/test_storage.py`:** Tests all repository operations against in-memory SQLite.
- **`tests/test_web.py`:** Tests FastAPI `TestClient` auth (passcode cookie), `/health`, NDJSON streaming output on `/api/voice` and `/api/chat`, `/download` non-AI fallback, and `/api/progress`.

---

## 6. Deployment (24/7 Cloud)

- Ships with a slim `Dockerfile` (`python:3.12-slim`) running `uvicorn novel_agent.web.app:app --host 0.0.0.0 --port $PORT`.
- Ships with `.env.example` documenting all variables:
  - `APP_PASSCODE`
  - `SESSION_SECRET`
  - `GEMINI_API_KEY`, `GEMINI_MODEL=gemini-3.5-flash-lite`
  - `GROQ_API_KEY`, `GROQ_STT_MODEL=whisper-large-v3-turbo`, `GROQ_LLM_MODEL=openai/gpt-oss-20b`
  - `OPENAI_API_KEY`, `OPENAI_STT_MODEL=gpt-transcribe`, `OPENAI_LLM_MODEL=gpt-6-luna`
  - `DATABASE_URL=sqlite:///data/novel_agent.db` (or Supabase Postgres URI)
- Works out of the box on **Render Free** (+ Supabase Postgres), **Railway**, **Fly.io**, or any VPS.
