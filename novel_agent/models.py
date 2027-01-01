from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class NovelRecord:
    """Persisted metadata and reading progress for a tracked novel."""

    slug: str
    title: str
    url: str
    last_chapter: int = 0
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class NovelSearchResult:
    """Search result entry returned from NovelFull."""

    slug: str
    title: str
    url: str
    latest_chapter: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize search result to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class ChapterRef:
    """Reference to an individual chapter entry in a novel's table of contents."""

    number: int
    title: str
    url: str


@dataclass
class ChapterContent:
    """Downloaded chapter text structured as cleaned paragraphs."""

    number: int
    title: str
    url: str
    paragraphs: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize chapter content to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class DownloadBatchResult:
    """Result of a multi-chapter download batch, including partial failures."""

    novel_slug: str
    novel_title: str
    chapters: list[ChapterContent] = field(default_factory=list)
    failed_chapters: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch download result to a JSON-compatible dictionary."""
        return {
            "novel_slug": self.novel_slug,
            "novel_title": self.novel_title,
            "chapters": [c.to_dict() for c in self.chapters],
            "failed_chapters": list(self.failed_chapters),
        }


@dataclass
class ChoiceOption:
    """Interactive disambiguation or confirmation choice returned to the client."""

    label: str
    value: str

    def to_dict(self) -> dict[str, str]:
        """Serialize choice option to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class ToolCall:
    """Normalized model tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelTurn:
    """Normalized turn response returned by a voice/LLM provider."""

    provider_used: str
    transcript: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reply_text: str | None = None


@dataclass
class AgentResult:
    """Final structured result emitted by the voice/text agent."""

    reply: str
    provider: str
    transcript: str | None = None
    choices: list[ChoiceOption] = field(default_factory=list)
    novel: NovelRecord | None = None
    chapters: list[ChapterContent] = field(default_factory=list)
    failed_chapters: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize agent result to the NDJSON result payload dictionary."""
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
