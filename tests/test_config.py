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
