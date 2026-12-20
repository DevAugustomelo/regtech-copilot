"""Shared interface and data models for LLM providers."""

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    """Parameters controlling text generation."""

    temperature: float
    top_p: float
    max_tokens: int


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool invocation requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized response returned by an LLM provider."""

    content: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    tool_calls: tuple[ToolCall, ...] = field(default_factory=tuple)


class LLMProvider(Protocol):
    """Contract that every LLM provider must implement."""

    async def generate(
        self,
        prompt: str,
        *,
        options: GenerationOptions,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Generate a response from a prompt."""
        ...

    async def aclose(self) -> None:
        """Close resources owned by the provider."""
        ...


@runtime_checkable
class ToolCallingProvider(LLMProvider, Protocol):
    """Contract for LLM providers that support tool calling."""

    async def generate_with_tools(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        options: GenerationOptions,
        system_prompt: str | None = None,
        tool_choice: str = "auto",
        messages: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Generate a response that may request tool calls."""
        ...
