from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from typing import Mapping

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Typed application settings loaded from environment variables."""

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
    contextportal_executable: str | None = None

    def configured_providers(self) -> list[str]:
        """Return configured AI provider names in fallback priority order."""
        providers: list[str] = []
        if self.gemini_api_key:
            providers.append("gemini")
        if self.groq_api_key:
            providers.append("groq")
        if self.openai_api_key:
            providers.append("openai")
        return providers


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Load settings from a provided mapping or `.env` + `os.environ`."""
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
        contextportal_executable=source.get("CONTEXTPORTAL_EXECUTABLE", "").strip() or None,
    )
