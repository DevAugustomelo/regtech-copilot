"""Orchestration loop for the tool-using agent."""

import json
import logging
from contextlib import suppress
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from regtech_copilot.agent.tool_registry import (
    ToolInputError,
    ToolNotFoundError,
    ToolRegistry,
)
from regtech_copilot.llm.base import (
    GenerationOptions,
    ToolCall,
    ToolCallingProvider,
)
from regtech_copilot.schemas.compliance import Assessment

logger = logging.getLogger(__name__)


class AgentRequest(BaseModel):
    """Input received by the agent."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    system_prompt: str | None = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Reject queries containing only whitespace."""

        value = value.strip()
        if not value:
            raise ValueError("Query cannot be empty.")

        return value


class AgentResponse(BaseModel):
    """Final response returned by the agent."""

    answer: str
    provider: str
    model: str
    iterations: int
    tool_calls_count: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    assessments: list[Assessment] = Field(default_factory=list)


class AgentOrchestratorError(RuntimeError):
    """Base exception for agent orchestration errors."""


class AgentResponseError(AgentOrchestratorError):
    """Raised when the provider returns no usable final answer."""


class AgentMaxIterationsError(AgentOrchestratorError):
    """Raised when the agent reaches its maximum LLM iterations."""


class AgentOrchestrator:
    """Coordinate LLM requests and controlled tool execution."""

    def __init__(
        self,
        provider: ToolCallingProvider,
        tool_registry: ToolRegistry,
        options: GenerationOptions,
        max_iterations: int = 5,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self.provider = provider
        self.tool_registry = tool_registry
        self.options = options
        self.max_iterations = max_iterations

    async def run(self, request: AgentRequest) -> AgentResponse:
        """Run the agent until the provider returns a final answer."""

        tools = self.tool_registry.get_schemas()
        messages: list[dict[str, Any]] = []

        if request.system_prompt is not None:
            messages.append(
                {
                    "role": "system",
                    "content": request.system_prompt,
                }
            )

        messages.append(
            {
                "role": "user",
                "content": request.query,
            }
        )

        input_tokens = 0
        output_tokens = 0
        has_input_tokens = False
        has_output_tokens = False
        tool_calls_count = 0
        assessments: list[Assessment] = []

        for iteration in range(1, self.max_iterations + 1):
            response = await self.provider.generate_with_tools(
                request.query,
                tools=tools,
                options=self.options,
                system_prompt=request.system_prompt,
                tool_choice="auto",
                messages=messages,
            )

            logger.info(
                "Agent iteration %s/%s: requested tools=%s",
                iteration,
                self.max_iterations,
                [call.name for call in response.tool_calls],
            )

            if response.input_tokens is not None:
                input_tokens += response.input_tokens
                has_input_tokens = True

            if response.output_tokens is not None:
                output_tokens += response.output_tokens
                has_output_tokens = True

            if not response.tool_calls:
                answer = response.content.strip()

                if not answer:
                    raise AgentResponseError(
                        "The provider returned an empty final answer."
                    )

                return AgentResponse(
                    answer=answer,
                    provider=response.provider,
                    model=response.model,
                    iterations=iteration,
                    tool_calls_count=tool_calls_count,
                    input_tokens=input_tokens if has_input_tokens else None,
                    output_tokens=output_tokens if has_output_tokens else None,
                    assessments=assessments,
                )

            if iteration == self.max_iterations:
                raise AgentMaxIterationsError(
                    "The agent reached the maximum number of LLM iterations "
                    "without receiving a final answer."
                )

            messages.append(self._build_assistant_message(response))

            for tool_call in response.tool_calls:
                tool_calls_count += 1

                try:
                    result = await self.tool_registry.execute(
                        ToolCall(
                            id=tool_call.id,
                            name=tool_call.name,
                            arguments=tool_call.arguments,
                        )
                    )
                except ToolNotFoundError:
                    logger.warning(
                        "Agent requested an unknown tool: %s", tool_call.name
                    )
                    result = self._tool_error(
                        "unknown_tool",
                        "The requested tool is not available.",
                    )
                except ToolInputError:
                    logger.exception("Invalid input for agent tool: %s", tool_call.name)
                    result = self._tool_error(
                        "invalid_arguments",
                        "The tool arguments are invalid. Check the required "
                        "parameters and try again.",
                    )
                except Exception:
                    logger.exception("Agent tool execution failed: %s", tool_call.name)
                    result = self._tool_error(
                        "execution_error",
                        "The tool could not be executed.",
                    )

                if tool_call.name in {
                    "assess_requirement",
                    "reassess_requirement",
                }:
                    with suppress(ValidationError):
                        assessments.append(Assessment.model_validate_json(result))

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

        raise AgentMaxIterationsError(
            "The agent stopped without producing a final answer."
        )

    @staticmethod
    def _build_assistant_message(response: Any) -> dict[str, Any]:
        """Convert provider tool calls to OpenAI-compatible messages."""

        return {
            "role": "assistant",
            "content": response.content or None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(
                            call.arguments,
                            ensure_ascii=False,
                        ),
                    },
                }
                for call in response.tool_calls
            ],
        }

    @staticmethod
    def _tool_error(error: str, message: str) -> str:
        """Return a safe error payload for the provider."""

        return json.dumps(
            {
                "error": error,
                "message": message,
            },
            ensure_ascii=False,
        )
