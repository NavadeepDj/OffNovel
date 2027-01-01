import copy
import json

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
        self.calls = 0
        self.recorded_messages: list[list[dict]] = []
        self.recorded_audio: list[tuple[bytes | None, str | None]] = []

    async def run_turn(self, system_prompt, messages, tools, audio_bytes=None, audio_mime=None):
        self.calls += 1
        self.recorded_messages.append(copy.deepcopy(messages))
        self.recorded_audio.append((audio_bytes, audio_mime))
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

    statuses: list[str] = []

    async def on_status(msg: str) -> None:
        statuses.append(msg)

    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage)
    result = await agent.handle_voice(b"audio", "audio/webm", on_status=on_status)

    assert result.provider == "gemini"
    assert [c.number for c in result.chapters] == [121, 122, 123]
    assert result.novel is not None
    assert result.novel.last_chapter == 123
    assert statuses[0] == "Listening..."
    assert any("Downloading Shadow Slave" in s for s in statuses)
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
    assert result.choices[0].value == "/download 101 50 shadow-slave"
    assert "50 chapters" in result.reply
    await storage.close()


@pytest.mark.asyncio
async def test_agent_direct_download_slash_command_works_without_llm():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()
    await storage.upsert_novel("shadow-slave", "Shadow Slave", "https://novelfull.com/shadow-slave.html", 10)
    await storage.set_active_novel("shadow-slave")

    router = StubRouter([])
    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage)
    result = await agent.handle_text("/download 11 2")

    assert result.provider == "direct"
    assert [c.number for c in result.chapters] == [11, 12]
    assert router.calls == 0
    await storage.close()


@pytest.mark.asyncio
async def test_agent_direct_download_without_active_novel():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()

    agent = VoiceAgent(router=StubRouter([]), scraper=StubScraper(), storage=storage)
    result = await agent.handle_text("/download 1 5")

    assert result.provider == "direct"
    assert result.chapters == []
    assert "No active novel" in result.reply
    await storage.close()


@pytest.mark.asyncio
async def test_agent_search_set_active_and_ask_user_flow():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()

    router = StubRouter(
        [
            ModelTurn(
                provider_used="openai",
                tool_calls=[
                    ToolCall(id="s1", name="search_novel", arguments={"query": "Shadow Slave"}),
                ],
            ),
            ModelTurn(
                provider_used="openai",
                tool_calls=[
                    ToolCall(
                        id="a1",
                        name="ask_user",
                        arguments={
                            "question": "Which novel did you mean?",
                            "options": [
                                {"label": "Shadow Slave", "value": "Use Shadow Slave"},
                            ],
                        },
                    )
                ],
            ),
        ]
    )

    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage)
    result = await agent.handle_text("Download Shadow Slave")

    assert result.provider == "openai"
    assert result.reply == "Which novel did you mean?"
    assert len(result.choices) == 1
    assert result.choices[0].label == "Shadow Slave"
    assert result.choices[0].value == "Use Shadow Slave"
    await storage.close()


@pytest.mark.asyncio
async def test_agent_bounds_tool_loop_at_max_steps():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()

    turns = [
        ModelTurn(
            provider_used="gemini",
            tool_calls=[ToolCall(id=f"g{i}", name="get_library", arguments={})],
        )
        for i in range(5)
    ]
    router = StubRouter(turns)
    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage, max_steps=3)
    result = await agent.handle_text("Check library forever")

    assert router.calls == 3
    assert result.provider == "gemini"
    assert result.chapters == []
    await storage.close()


@pytest.mark.asyncio
async def test_agent_appends_assistant_tool_calls_before_tool_messages():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()
    await storage.upsert_novel("shadow-slave", "Shadow Slave", "https://novelfull.com/shadow-slave.html", 10)
    await storage.set_active_novel("shadow-slave")

    router = StubRouter(
        [
            ModelTurn(
                provider_used="openai",
                tool_calls=[
                    ToolCall(
                        id="call_abc",
                        name="get_library",
                        arguments={},
                    )
                ],
            ),
            ModelTurn(
                provider_used="openai",
                reply_text="Active novel is Shadow Slave at chapter 10.",
            ),
        ]
    )

    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage)
    result = await agent.handle_text("What novel am I reading?")

    assert result.reply == "Active novel is Shadow Slave at chapter 10."
    assert len(router.recorded_messages) == 2

    step2_messages = router.recorded_messages[1]
    tool_idx = next(i for i, m in enumerate(step2_messages) if m.get("role") == "tool")
    assert tool_idx >= 1
    preceding = step2_messages[tool_idx - 1]
    assert preceding["role"] == "assistant"
    assert preceding["content"] is None
    assert preceding["tool_calls"] == [
        {
            "id": "call_abc",
            "type": "function",
            "function": {
                "name": "get_library",
                "arguments": json.dumps({}),
            },
        }
    ]
    assert step2_messages[tool_idx]["tool_call_id"] == "call_abc"
    await storage.close()


@pytest.mark.asyncio
async def test_agent_remembers_confirmation_prompt_in_subsequent_turn():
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
            ),
            ModelTurn(
                provider_used="groq",
                reply_text="Canceled the download.",
            ),
        ]
    )

    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage, max_auto_batch=30)
    confirm_result = await agent.handle_voice(b"audio", "audio/webm")
    assert len(confirm_result.choices) == 2

    followup = await agent.handle_text("Cancel")
    assert followup.reply == "Canceled the download."
    assert len(router.recorded_messages) == 2

    followup_messages = router.recorded_messages[1]
    assert any(m["role"] == "user" and m["content"] == "Download 50 chapters" for m in followup_messages)
    assert any(
        m["role"] == "assistant" and m["content"] == confirm_result.reply
        for m in followup_messages
    )
    assert followup_messages[-1] == {"role": "user", "content": "Cancel"}
    await storage.close()


@pytest.mark.asyncio
async def test_agent_passes_audio_on_subsequent_steps_when_transcript_is_none():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()

    router = StubRouter(
        [
            ModelTurn(
                provider_used="gemini",
                transcript=None,
                tool_calls=[ToolCall(id="g0", name="search_novel", arguments={"query": "Shadow Slave"})],
            ),
            ModelTurn(
                provider_used="gemini",
                transcript=None,
                reply_text="Found Shadow Slave!",
            ),
        ]
    )

    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage)
    result = await agent.handle_voice(b"native-audio", "audio/webm")

    assert result.reply == "Found Shadow Slave!"
    assert router.calls == 2
    assert router.recorded_audio[0] == (b"native-audio", "audio/webm")
    assert router.recorded_audio[1] == (b"native-audio", "audio/webm")
    assert agent._recent_messages[-2] == {"role": "user", "content": "(voice request)"}
    assert agent._recent_messages[-1] == {"role": "assistant", "content": "Found Shadow Slave!"}
    await storage.close()


@pytest.mark.asyncio
async def test_agent_direct_download_auto_upserts_unpersisted_novel_and_normalizes_slug():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()

    agent = VoiceAgent(router=StubRouter([]), scraper=StubScraper(), storage=storage)
    result = await agent.handle_text("/download 1 40 New-Novel")

    assert result.provider == "direct"
    assert len(result.chapters) == 40
    assert result.novel is not None
    assert result.novel.slug == "new-novel"
    assert result.novel.title == "New Novel"
    assert result.novel.last_chapter == 40

    active = await storage.get_active_novel()
    assert active is not None
    assert active.slug == "new-novel"
    await storage.close()


@pytest.mark.asyncio
async def test_agent_download_chapters_clamps_confirmed_count_to_100():
    storage = StorageRepository("sqlite:///:memory:")
    await storage.init()
    await storage.upsert_novel("shadow-slave", "Shadow Slave", "https://novelfull.com/shadow-slave.html", 1)
    await storage.set_active_novel("shadow-slave")

    router = StubRouter(
        [
            ModelTurn(
                provider_used="gemini",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="download_chapters",
                        arguments={
                            "novel_slug": "shadow-slave",
                            "start_chapter": 2,
                            "count": 500,
                            "confirmed": True,
                        },
                    )
                ],
            ),
            ModelTurn(
                provider_used="gemini",
                reply_text="Downloaded 100 chapters.",
            ),
        ]
    )

    agent = VoiceAgent(router=router, scraper=StubScraper(), storage=storage)
    result = await agent.handle_text("Download 500 chapters confirmed")

    assert len(result.chapters) == 100
    assert result.chapters[0].number == 2
    assert result.chapters[-1].number == 101
    await storage.close()
