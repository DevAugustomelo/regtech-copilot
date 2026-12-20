"""NVIDIA NIM LLM provider implementation."""

import json
from typing import Any

import httpx

from regtech_copilot.llm.base import (
    GenerationOptions,
    LLMResponse,
    ToolCall,
)


class NvidiaProviderError(Exception):
    """Base exception for NVIDIA provider errors."""


class NvidiaAuthenticationError(NvidiaProviderError):
    """Raised when NVIDIA authentication fails."""


class NvidiaConnectionError(NvidiaProviderError):
    """Raised when the NVIDIA service cannot be reached."""


class NvidiaResponseError(NvidiaProviderError):
    """Raised when NVIDIA returns an unexpected response."""


class NvidiaClient:
    """HTTP client for generating text with NVIDIA NIM."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("NVIDIA API key cannot be empty.")

        if not base_url.strip():
            raise ValueError("NVIDIA base URL cannot be empty.")

        if not model.strip():
            raise ValueError("NVIDIA model cannot be empty.")

        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero.")

        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self._owns_client = http_client is None

        self._http_client = http_client or httpx.AsyncClient(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    def _build_messages(
        self,
        prompt: str,
        system_prompt: str | None,
    ) -> list[dict[str, Any]]:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        messages: list[dict[str, Any]] = []

        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})
        return messages

    async def _post_completion(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            response = await self._http_client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()

        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 403):
                raise NvidiaAuthenticationError(
                    "NVIDIA authentication failed. Check your API key."
                ) from exc

            raise NvidiaProviderError(
                f"NVIDIA returned HTTP status {exc.response.status_code}."
            ) from exc

        except httpx.RequestError as exc:
            raise NvidiaConnectionError(
                "Could not communicate with the NVIDIA service."
            ) from exc

        try:
            data: Any = response.json()
        except ValueError as exc:
            raise NvidiaResponseError(
                "NVIDIA returned an invalid JSON response."
            ) from exc

        if not isinstance(data, dict):
            raise NvidiaResponseError("NVIDIA returned an invalid response.")

        return data

    def _parse_usage(
        self,
        data: dict[str, Any],
    ) -> tuple[int | None, int | None, str]:
        usage = data.get("usage", {})

        if not isinstance(usage, dict):
            raise NvidiaResponseError("Invalid token usage information.")

        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")
        response_model = data.get("model", self.model)

        if input_tokens is not None and type(input_tokens) is not int:
            raise NvidiaResponseError("Invalid input token count.")

        if output_tokens is not None and type(output_tokens) is not int:
            raise NvidiaResponseError("Invalid output token count.")

        if not isinstance(response_model, str):
            raise NvidiaResponseError("Invalid model information.")

        return input_tokens, output_tokens, response_model

    async def generate(
        self,
        prompt: str,
        *,
        options: GenerationOptions,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Generate a response using the NVIDIA NIM chat API."""

        payload = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": options.temperature,
            "top_p": options.top_p,
            "max_tokens": options.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }

        data = await self._post_completion(payload)

        try:
            choices = data.get("choices")

            if not isinstance(choices, list) or not choices:
                raise ValueError("Response does not contain valid choices.")

            first_choice = choices[0]

            if not isinstance(first_choice, dict):
                raise ValueError("Invalid response choice.")

            message = first_choice.get("message")

            if not isinstance(message, dict):
                raise ValueError("Response does not contain a valid message.")

            finish_reason = first_choice.get("finish_reason")

            if finish_reason == "length":
                raise NvidiaResponseError(
                    "NVIDIA reached the token limit before completing "
                    "the response. Increase max_tokens or simplify the prompt."
                )

            content = message.get("content")

            if not isinstance(content, str) or not content.strip():
                raise ValueError("Response message does not contain valid content.")

            input_tokens, output_tokens, response_model = self._parse_usage(data)

        except (ValueError, TypeError) as exc:
            raise NvidiaResponseError("NVIDIA returned an invalid response.") from exc

        return LLMResponse(
            content=content,
            provider="nvidia",
            model=response_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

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
        """Generate a response that may request one or more tool calls."""

        if not tools:
            raise ValueError("At least one tool must be provided.")

        if tool_choice not in {"auto", "none", "required"}:
            raise ValueError("Invalid tool_choice value.")

        if messages is not None and not messages:
            raise ValueError("Messages cannot be empty.")

        payload = {
            "model": self.model,
            "messages": messages
            if messages is not None
            else self._build_messages(prompt, system_prompt),
            "temperature": options.temperature,
            "top_p": options.top_p,
            "max_tokens": options.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "tools": tools,
            "tool_choice": tool_choice,
            "stream": False,
        }

        data = await self._post_completion(payload)

        try:
            choices = data.get("choices")

            if not isinstance(choices, list) or not choices:
                raise ValueError("Response does not contain valid choices.")

            first_choice = choices[0]

            if not isinstance(first_choice, dict):
                raise ValueError("Invalid response choice.")

            message = first_choice.get("message")

            if not isinstance(message, dict):
                raise ValueError("Response does not contain a valid message.")

            finish_reason = first_choice.get("finish_reason")

            if finish_reason == "length":
                raise NvidiaResponseError(
                    "NVIDIA reached the token limit before completing the response."
                )

            content = message.get("content")
            if content is None:
                content = ""

            if not isinstance(content, str):
                raise ValueError("Invalid response content.")

            raw_tool_calls = message.get("tool_calls", [])

            if not isinstance(raw_tool_calls, list):
                raise ValueError("Invalid tool_calls structure.")

            tool_calls: list[ToolCall] = []

            for raw_call in raw_tool_calls:
                if not isinstance(raw_call, dict):
                    raise ValueError("Invalid tool call.")

                call_id = raw_call.get("id")
                function = raw_call.get("function")

                if not isinstance(call_id, str) or not call_id:
                    raise ValueError("Tool call does not contain a valid ID.")

                if not isinstance(function, dict):
                    raise ValueError("Tool call does not contain a function.")

                name = function.get("name")
                raw_arguments = function.get("arguments")

                if not isinstance(name, str) or not name:
                    raise ValueError("Tool call does not contain a valid name.")

                if isinstance(raw_arguments, str):
                    arguments = json.loads(raw_arguments)
                elif isinstance(raw_arguments, dict):
                    arguments = raw_arguments
                else:
                    raise ValueError("Invalid tool call arguments.")

                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object.")

                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=name,
                        arguments=arguments,
                    )
                )

            if finish_reason == "tool_calls" and not tool_calls:
                raise ValueError("NVIDIA indicated tool calls but returned none.")

            input_tokens, output_tokens, response_model = self._parse_usage(data)

        except NvidiaResponseError:
            raise
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise NvidiaResponseError(
                "NVIDIA returned an invalid tool response."
            ) from exc

        return LLMResponse(
            content=content,
            provider="nvidia",
            model=response_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tool_calls=tuple(tool_calls),
        )

    async def aclose(self) -> None:
        """Close the HTTP client if this instance owns it."""

        if self._owns_client:
            await self._http_client.aclose()
