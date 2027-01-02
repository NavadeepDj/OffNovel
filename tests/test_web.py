import json
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

from novel_agent.config import load_settings
from novel_agent.models import AgentResult, ChapterContent, NovelRecord
from novel_agent.storage.repository import StorageRepository
from novel_agent.voice.usage import track_call
from novel_agent.web.app import create_app
from novel_agent.web.auth import create_session_token, verify_session_token


class FakeAgent:
    async def handle_voice(self, audio_bytes, audio_mime, on_status=None):
        try:
            with track_call("groq", "transcription-model", "transcription"):
                raise TimeoutError
        except TimeoutError:
            pass
        with track_call("gemini", "audio-model", "audio_generation") as usage:
            usage.record_tokens(
                SimpleNamespace(prompt=100, output=20, total=130), "prompt", "output", "total"
            )
        if on_status:
            await on_status("Listening...")
            await on_status("Downloading Shadow Slave Ch. 1–1 (1/1)...")
        return AgentResult(
            reply="Downloaded 1 chapter!",
            provider="gemini",
            transcript="Download chapter 1",
            novel=NovelRecord(
                slug="shadow-slave",
                title="Shadow Slave",
                url="https://novelfull.com/shadow-slave.html",
                last_chapter=1,
            ),
            chapters=[
                ChapterContent(
                    number=1,
                    title="Chapter 1",
                    url="https://novelfull.com/shadow-slave/1.html",
                    paragraphs=["Hello"],
                )
            ],
        )

    async def handle_text(self, text, on_status=None):
        if on_status:
            await on_status("Thinking...")
        if text == "boom":
            raise RuntimeError("Simulated agent failure")
        return AgentResult(reply=f"Echo: {text}", provider="gemini")


def _make_client(passcode: str = "1234", max_audio_bytes: int = 10 * 1024 * 1024):
    settings = load_settings(
        env={
            "APP_PASSCODE": passcode,
            "SESSION_SECRET": "test-secret",
            "MAX_AUDIO_BYTES": str(max_audio_bytes),
        }
    )
    storage = StorageRepository("sqlite:///:memory:")
    app = create_app(settings=settings, agent=FakeAgent(), storage=storage)
    return TestClient(app), storage


def test_session_token_creation_and_verification():
    secret = "super-secret"
    now = int(time.time())
    token = create_session_token(secret, issued_at=now)
    assert verify_session_token(token, secret) is True
    assert verify_session_token(token, "wrong-secret") is False
    assert verify_session_token(None, secret) is False
    assert verify_session_token("malformed", secret) is False
    assert verify_session_token("not-a-timestamp.abcdef", secret) is False

    expired = create_session_token(secret, issued_at=now - (31 * 24 * 60 * 60))
    assert verify_session_token(expired, secret) is False

    future = create_session_token(secret, issued_at=now + 60)
    assert verify_session_token(future, secret) is False


def test_health_and_auth_protection():
    client, _ = _make_client()
    with client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/api/auth/status").json() == {
            "authenticated": False,
            "passcode_enabled": True,
        }
        assert client.get("/api/library").status_code == 401

        bad = client.post("/api/auth/login", json={"passcode": "wrong"})
        assert bad.status_code == 401

        ok = client.post("/api/auth/login", json={"passcode": "1234"})
        assert ok.status_code == 200
        assert ok.json() == {"authenticated": True}
        assert client.get("/api/auth/status").json() == {
            "authenticated": True,
            "passcode_enabled": True,
        }
        assert client.get("/api/library").status_code == 200

        out = client.post("/api/auth/logout")
        assert out.status_code == 200
        assert out.json() == {"authenticated": False}
        assert client.get("/api/library").status_code == 401


def test_auth_bypass_when_passcode_empty():
    client, _ = _make_client(passcode="")
    with client:
        assert client.get("/api/auth/status").json() == {
            "authenticated": True,
            "passcode_enabled": False,
        }
        assert client.get("/api/library").status_code == 200


def test_voice_ndjson_streaming_and_progress_sync():
    client, storage = _make_client()
    with client:
        client.post("/api/auth/login", json={"passcode": "1234"})

        resp = client.post(
            "/api/voice",
            files={"audio": ("voice.webm", b"fake-webm-bytes", "audio/webm")},
            data={"recording_seconds": "2.5"},
        )
        assert resp.status_code == 200
        assert "application/x-ndjson" in resp.headers["content-type"]

        events = [json.loads(line) for line in resp.text.strip().splitlines()]
        assert events[0] == {"type": "status", "text": "Listening..."}
        assert events[-1]["type"] == "result"
        assert events[-1]["chapters"][0]["title"] == "Chapter 1"
        usage = events[-1]["usage"]
        assert usage["known_tokens"] == 130
        assert usage["unknown_calls"] == 1
        assert usage["recording_seconds"] == 2.5
        assert [call["succeeded"] for call in usage["calls"]] == [False, True]
        row = client.portal.call(
            storage._run, storage._exec_sync,
            "SELECT usage_json FROM ai_usage_history WHERE request_type = ?", ("voice",), "one"
        )
        assert json.loads(row["usage_json"]) == usage

        chat_resp = client.post("/api/chat", json={"text": "hello"})
        chat_events = [json.loads(line) for line in chat_resp.text.strip().splitlines()]
        assert chat_events[-1]["reply"] == "Echo: hello"
        assert chat_events[-1]["usage"]["known_tokens"] == 0
        assert chat_events[-1]["usage"]["unknown_calls"] == 0

        err_resp = client.post("/api/chat", json={"text": "boom"})
        err_events = [json.loads(line) for line in err_resp.text.strip().splitlines()]
        assert err_events[-1]["type"] == "error"
        assert err_events[-1]["message"] == "Simulated agent failure"

        missing = client.post("/api/progress", json={"slug": "missing-novel", "last_chapter": 5})
        assert missing.status_code == 404

        client.portal.call(
            storage.upsert_novel,
            "shadow-slave",
            "Shadow Slave",
            "https://novelfull.com/shadow-slave.html",
            1,
        )
        client.portal.call(storage.set_active_novel, "shadow-slave")

        prog = client.post("/api/progress", json={"slug": "shadow-slave", "last_chapter": 12})
        assert prog.status_code == 200
        assert prog.json()["novel"]["last_chapter"] == 12

        lib = client.get("/api/library")
        assert lib.status_code == 200
        assert lib.json()["active_novel"]["slug"] == "shadow-slave"
        assert lib.json()["active_novel"]["last_chapter"] == 12


def test_voice_and_chat_input_validation():
    client, _ = _make_client(passcode="", max_audio_bytes=16)
    with client:
        empty_audio = client.post(
            "/api/voice",
            files={"audio": ("empty.webm", b"", "audio/webm")},
        )
        assert empty_audio.status_code == 400

        large_audio = client.post(
            "/api/voice",
            files={"audio": ("big.webm", b"x" * 17, "audio/webm")},
        )
        assert large_audio.status_code == 413

        empty_chat = client.post("/api/chat", json={"text": "   "})
        assert empty_chat.status_code == 400


def test_progress_is_monotonic_and_rejects_negative_chapters():
    client, storage = _make_client(passcode="")
    with client:
        client.portal.call(
            storage.upsert_novel,
            "shadow-slave",
            "Shadow Slave",
            "https://novelfull.com/shadow-slave.html",
            130,
        )
        client.portal.call(storage.set_active_novel, "shadow-slave")

        earlier = client.post("/api/progress", json={"slug": "shadow-slave", "last_chapter": 121})
        assert earlier.status_code == 200
        assert earlier.json()["novel"]["last_chapter"] == 130

        higher = client.post("/api/progress", json={"slug": "shadow-slave", "last_chapter": 135})
        assert higher.status_code == 200
        assert higher.json()["novel"]["last_chapter"] == 135

        negative = client.post("/api/progress", json={"slug": "shadow-slave", "last_chapter": -1})
        assert negative.status_code == 422
