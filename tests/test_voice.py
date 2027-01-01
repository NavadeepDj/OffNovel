import asyncio

from types import SimpleNamespace

import pytest

from novel_agent.config import load_settings
from novel_agent.models import ModelTurn, ToolCall
from novel_agent.voice import (
    AllProvidersFailedError,
    GeminiVoiceProvider,
    OpenAICompatibleVoiceProvider,
    ProviderUnavailableError,
    VoiceRouter,
    build_voice_router,
)


class FakeProvider:
    def __init__(
        self,
        name: str,
        result: ModelTurn | None = None,
        exc: Exception | None = None,
        delay_seconds: float = 0.0,
    ):
        self.name = name
        self._result = result
        self._exc = exc
        self._delay_seconds = delay_seconds
        self.calls = 0

    async def run_turn(self, system_prompt, messages, tools, audio_bytes=None, audio_mime=None):
        self.calls += 1
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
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
async def test_voice_router_falls_back_on_timeout():
    slow_gemini = FakeProvider(
        "gemini",
        result=ModelTurn(provider_used="gemini", reply_text="too late"),
        delay_seconds=0.2,
    )
    groq = FakeProvider("groq", result=ModelTurn(provider_used="groq", reply_text="ok"))

    router = VoiceRouter([slow_gemini, groq], timeout_seconds=0.05)
    turn = await router.run_turn(system_prompt="sys", messages=[], tools=[])

    assert turn.provider_used == "groq"
    assert turn.reply_text == "ok"
    assert slow_gemini.calls == 1
    assert groq.calls == 1


@pytest.mark.asyncio
async def test_voice_router_raises_when_all_providers_fail():
    p1 = FakeProvider("gemini", exc=ProviderUnavailableError("503 Unavailable"))
    p2 = FakeProvider("groq", exc=TimeoutError("timed out"))

    router = VoiceRouter([p1, p2], timeout_seconds=1.0)
    with pytest.raises(AllProvidersFailedError):
        await router.run_turn(system_prompt="sys", messages=[], tools=[])


@pytest.mark.asyncio
async def test_voice_router_raises_when_no_providers_configured():
    settings = load_settings(env={})
    router = build_voice_router(settings)
    with pytest.raises(AllProvidersFailedError):
        await router.run_turn(system_prompt="sys", messages=[], tools=[])


def test_build_voice_router_orders_gemini_groq_openai():
    settings = load_settings(
        env={
            "GEMINI_API_KEY": "g-key",
            "GROQ_API_KEY": "q-key",
            "OPENAI_API_KEY": "o-key",
            "PROVIDER_TIMEOUT_SECONDS": "12.5",
        }
    )
    router = build_voice_router(settings)
    assert [p.name for p in router._providers] == ["gemini", "groq", "openai"]
    assert router._timeout_seconds == 12.5
    assert isinstance(router._providers[0], GeminiVoiceProvider)
    assert isinstance(router._providers[1], OpenAICompatibleVoiceProvider)
    assert isinstance(router._providers[2], OpenAICompatibleVoiceProvider)


@pytest.mark.asyncio
async def test_gemini_provider_run_turn_with_audio_and_tool_call():
    provider = GeminiVoiceProvider(api_key="test-key", model="gemini-3.5-flash-lite")
    captured = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                function_calls=[SimpleNamespace(name="search_novel", args={"query": "Shadow Slave"})],
                text=None,
            )

    provider._client = SimpleNamespace(models=FakeModels())

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_novel",
                "description": "Search NovelFull for a novel.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    turn = await provider.run_turn(
        system_prompt="sys",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        audio_bytes=b"webm-bytes",
        audio_mime="audio/webm",
    )

    assert captured["model"] == "gemini-3.5-flash-lite"
    assert len(captured["contents"]) == 2
    assert turn.provider_used == "gemini"
    assert turn.transcript is None
    assert turn.reply_text is None
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "search_novel"
    assert turn.tool_calls[0].arguments == {"query": "Shadow Slave"}


@pytest.mark.asyncio
async def test_openai_compatible_provider_transcribes_and_calls_tool():
    provider = OpenAICompatibleVoiceProvider(
        name="groq",
        api_key="test-key",
        stt_model="whisper-large-v3-turbo",
        llm_model="openai/gpt-oss-20b",
        base_url="https://api.groq.com/openai/v1",
    )

    async def fake_transcribe(*, model, file):
        assert model == "whisper-large-v3-turbo"
        assert file.name == "voice.ogg"
        return SimpleNamespace(text="download 5 chapters")

    async def fake_create(**kwargs):
        assert kwargs["model"] == "openai/gpt-oss-20b"
        assert kwargs["messages"][-1] == {"role": "user", "content": "download 5 chapters"}
        tc = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="download_chapters", arguments='{"count": 5}'),
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[tc], content=None))])

    provider._client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=fake_transcribe)),
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
    )

    turn = await provider.run_turn(
        system_prompt="sys",
        messages=[],
        tools=[{"type": "function", "function": {"name": "download_chapters", "parameters": {}}}],
        audio_bytes=b"ogg-bytes",
        audio_mime="audio/ogg",
    )

    assert turn.provider_used == "groq"
    assert turn.transcript == "download 5 chapters"
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0] == ToolCall(id="call_1", name="download_chapters", arguments={"count": 5})


@pytest.mark.asyncio
async def test_gemini_provider_preserves_tool_calls_and_places_audio_before_tool_step():
    provider = GeminiVoiceProvider(api_key="test-key", model="gemini-3.5-flash-lite")
    captured = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["contents"] = contents
            return SimpleNamespace(function_calls=None, text="Downloaded Shadow Slave!")

    provider._client = SimpleNamespace(models=FakeModels())

    messages = [
        {"role": "user", "content": "Earlier message"},
        {"role": "assistant", "content": "Earlier reply"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "gemini-call-0",
                    "type": "function",
                    "function": {"name": "search_novel", "arguments": '{"query": "Shadow Slave"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "gemini-call-0",
            "name": "search_novel",
            "content": '[{"slug": "shadow-slave"}]',
        },
    ]

    turn = await provider.run_turn(
        system_prompt="sys",
        messages=messages,
        tools=[],
        audio_bytes=b"voice-payload",
        audio_mime="audio/webm",
    )

    assert turn.reply_text == "Downloaded Shadow Slave!"
    contents = captured["contents"]
    assert len(contents) == 5
    # Prior history first
    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "Earlier message"
    assert contents[1].role == "model"
    assert contents[1].parts[0].text == "Earlier reply"
    # Current turn audio placed BEFORE assistant tool_calls and tool result
    assert contents[2].role == "user"
    assert contents[2].parts[0].inline_data.data == b"voice-payload"
    # Assistant tool_calls preserved even when content was None
    assert contents[3].role == "model"
    assert "[Called tools:" in contents[3].parts[0].text
    assert "search_novel" in contents[3].parts[0].text
    # Tool result follows
    assert contents[4].role == "user"
    assert "[Tool result for search_novel]:" in contents[4].parts[0].text
