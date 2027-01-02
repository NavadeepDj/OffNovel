from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any


@dataclass
class ProviderUsage:
    provider: str
    model: str
    operation: str
    succeeded: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    audio_seconds: float | None = None

    def record_tokens(
        self, metadata: Any, input_field: str, output_field: str, total_field: str
    ) -> None:
        self.input_tokens = getattr(metadata, input_field, None)
        self.output_tokens = getattr(metadata, output_field, None)
        self.total_tokens = getattr(metadata, total_field, None)
        if self.total_tokens is None and self.input_tokens is not None and self.output_tokens is not None:
            self.total_tokens = self.input_tokens + self.output_tokens


request_usage: ContextVar[list[ProviderUsage] | None] = ContextVar("request_usage", default=None)


@contextmanager
def track_call(provider: str, model: str, operation: str):
    call = ProviderUsage(provider, model, operation)
    calls = request_usage.get()
    if calls is not None:
        calls.append(call)
    yield call
    call.succeeded = True
