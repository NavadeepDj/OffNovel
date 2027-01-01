# Novel Download Voice Agent

A personal, offline-first PWA voice agent that downloads web novel chapters from `novelfull.com` on voice command so you can read them offline in a clean NovelFull-style reader UI.

## Features
- **Voice-First PWA:** Tap the mic before lunch, speak naturally, and chapters stream straight into your phone's `IndexedDB` for 100% offline reading.
- **Multi-Provider AI Fallback:** Google Gemini (`gemini-3.5-flash-lite`) primary → Groq (`whisper-large-v3-turbo` + `openai/gpt-oss-20b`) → OpenAI (`gpt-transcribe` + `gpt-6-luna`).
- **Dual Storage:** Local SQLite by default; supports Supabase/PostgreSQL via `DATABASE_URL` for free ephemeral cloud hosts.
- **Offline Reader UI:** Light / Sepia / Dark themes, font size & family toggles, chapter picker, and automatic resume.

## Local Setup

The novel app uses a private ContextPortal build based on `v0.7.0`. Its `fetch --format html` option preserves chapter and pagination links. Keep this option in the private build for now and revisit a public release if another integration needs the full page HTML.

With `uv` and a ContextPortal checkout containing the `v0.7.0` tag, build and install the private CLI from this repository:

```powershell
python scripts/build_private_contextportal.py ../ContextPortal
```

The script saves the wheel under `dist/` and installs it into `dist/contextportal-venv`. The app looks there by default. The global `contextportal` command continues to use its own installation. For other layouts, including containers, install the private wheel in the server environment and set `CONTEXTPORTAL_EXECUTABLE` to the full path of its CLI.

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
