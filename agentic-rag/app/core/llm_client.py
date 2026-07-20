import contextvars
from collections.abc import AsyncIterator
from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.core.config import settings

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T: ...

    def stream_text(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        """Stream a plain-text completion token-by-token (no forced structured
        output — tool-use JSON streams as fragmentary deltas, not readable text)."""
        ...


# Per-request token usage accounting. A node can call the LLM client multiple
# times (e.g. the router does a follow-up resolution call plus a routing
# call); observability wraps each node's execution with reset/read of this
# accumulator so it can attach a per-node token total to its trace span.
# contextvars keep this correct under concurrent requests (each gets its own
# copy), unlike a plain module-level variable on the client instance.
_usage_accumulator: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "llm_usage_accumulator", default=None
)


def reset_usage_accumulator() -> None:
    _usage_accumulator.set({"input_tokens": 0, "output_tokens": 0, "calls": 0})


def get_usage_accumulator() -> dict | None:
    accumulator = _usage_accumulator.get()
    return dict(accumulator) if accumulator is not None else None


def _record_usage(input_tokens: int, output_tokens: int) -> None:
    accumulator = _usage_accumulator.get()
    if accumulator is None:
        return
    accumulator["input_tokens"] += input_tokens
    accumulator["output_tokens"] += output_tokens
    accumulator["calls"] += 1


class AnthropicLLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        import anthropic

        self._api_key = api_key or settings.anthropic_api_key
        self._client = anthropic.Anthropic(api_key=self._api_key)
        self._async_client = None  # lazy: only needed for stream_text
        self._model = model or settings.anthropic_model
        self._max_tokens = max_tokens or settings.anthropic_max_tokens

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        tool_name = response_model.__name__
        schema = response_model.model_json_schema()
        schema.pop("title", None)

        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            tools=[
                {
                    "name": tool_name,
                    "description": f"Return the result as {tool_name}.",
                    "input_schema": schema,
                }
            ],
            tool_choice={"type": "tool", "name": tool_name},
        )

        usage = getattr(response, "usage", None)
        if usage is not None:
            _record_usage(
                getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0
            )

        for block in response.content:
            if block.type == "tool_use" and block.name == tool_name:
                return response_model.model_validate(block.input)

        raise ValueError(f"No structured tool_use block returned for {tool_name}")

    async def stream_text(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        import anthropic

        if self._async_client is None:
            self._async_client = anthropic.AsyncAnthropic(api_key=self._api_key)

        async with self._async_client.messages.stream(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield text

            final_message = await stream.get_final_message()
            usage = getattr(final_message, "usage", None)
            if usage is not None:
                _record_usage(
                    getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0
                )


_default_client: LLMClient | None = None


def get_default_llm_client() -> LLMClient:
    global _default_client
    if _default_client is None:
        _default_client = AnthropicLLMClient()
    return _default_client
