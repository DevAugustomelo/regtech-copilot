"""Provider capability checks for the agent."""

from regtech_copilot.llm.base import LLMProvider, ToolCallingProvider


class ToolCallingNotSupportedError(RuntimeError):
    """Raised when the configured provider does not support tool calling."""


def require_tool_calling_provider(
    provider: LLMProvider,
) -> ToolCallingProvider:
    """Validate and return a provider that supports tool calling."""

    if not isinstance(provider, ToolCallingProvider):
        raise ToolCallingNotSupportedError(
            f"Provider '{provider.__class__.__name__}' does not support "
            "tool calling. Select a compatible LLM provider."
        )

    return provider
