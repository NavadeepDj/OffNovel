from __future__ import annotations

import asyncio
import io
import json
from typing import Any, Protocol

from novel_agent.config import Settings
from novel_agent.models import ModelTurn, ToolCall
from novel_agent.voice.usage import track_call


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
    """Native audio + tool-calling provider backed by Google Gemini."""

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

        audio_content: Any | None = None
        if audio_bytes is not None:
            mime = audio_mime or "audio/webm"
            audio_content = types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime),
                    types.Part.from_text(
                        text="Listen to the user's voice request and either call the appropriate tool(s) or reply concisely."
                    ),
                ],
            )

        contents: list[Any] = []
        audio_inserted = False
        for msg in messages:
            is_current_turn_tool_step = msg["role"] == "tool" or (
                msg["role"] == "assistant" and bool(msg.get("tool_calls"))
            )
            if audio_content is not None and not audio_inserted and is_current_turn_tool_step:
                contents.append(audio_content)
                audio_inserted = True

            role = "user" if msg["role"] in ("user", "tool") else "model"
            text = msg.get("content") or ""
            if msg["role"] == "tool":
                text = f"[Tool result for {msg.get('name', 'tool')}]: {text}"
            elif msg["role"] == "assistant" and msg.get("tool_calls"):
                calls_text = f"[Called tools: {json.dumps(msg['tool_calls'])}]"
                text = f"{text}\n{calls_text}" if text else calls_text
            if text:
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

        if audio_content is not None and not audio_inserted:
            contents.append(audio_content)

        try:
            operation = "audio_generation" if audio_bytes is not None else "generation"
            with track_call(self.name, self._model, operation) as usage:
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
                usage.record_tokens(
                    getattr(response, "usage_metadata", None),
                    "prompt_token_count", "candidates_token_count", "total_token_count",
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
            with track_call(self.name, self._stt_model, "transcription") as usage:
                result = await self._client.audio.transcriptions.create(
                    model=self._stt_model,
                    file=buf,
                )
                metadata = getattr(result, "usage", None)
                usage.record_tokens(metadata, "input_tokens", "output_tokens", "total_tokens")
                usage.audio_seconds = getattr(metadata, "seconds", None)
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
            kwargs: dict[str, Any] = {
                "model": self._llm_model,
                "messages": chat_messages,
                "temperature": 0.1,
            }
            if tools:
                kwargs["tools"] = tools
            with track_call(self.name, self._llm_model, "generation") as usage:
                completion = await self._client.chat.completions.create(**kwargs)
                usage.record_tokens(
                    getattr(completion, "usage", None),
                    "prompt_tokens", "completion_tokens", "total_tokens",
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
            raise AllProvidersFailedError(
                "No AI providers are configured. Set at least one API key in .env."
            )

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
    """Construct a VoiceRouter from configured API keys in priority order."""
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
