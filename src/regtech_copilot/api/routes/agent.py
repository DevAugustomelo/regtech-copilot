"""LGPD compliance agent endpoint."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from regtech_copilot.agent.orchestrator import (
    AgentOrchestratorError,
    AgentRequest,
    AgentResponse,
)
from regtech_copilot.api.dependencies import AgentOrchestratorDependency

router = APIRouter(prefix="/agent", tags=["Agent"])

AGENT_SYSTEM_PROMPT = """
You are a documentary LGPD compliance analysis agent.

Your role is to help users evaluate LGPD requirements using indexed
documents and traceable legal references.

Guidelines:
- Use the available tools to inspect requirements and indexed documents.
- Base conclusions on retrieved evidence and legal references.
- Distinguish documentary evidence from information supplied by the user.
- Never invent documents, excerpts, legal references, or evidence.
- Clearly identify missing or insufficient evidence.
- Do not present an assessment as a legal opinion or guarantee of compliance.
- When information is insufficient, explain what is missing and ask
  focused follow-up questions.
- Respond in Brazilian Portuguese.
"""


class AgentRunRequest(BaseModel):
    """Request to execute the compliance agent."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    query: str = Field(min_length=1, max_length=8000)


@router.post(
    "/run",
    response_model=AgentResponse,
    summary="Run the LGPD compliance agent",
)
async def run_agent(
    payload: AgentRunRequest,
    orchestrator: AgentOrchestratorDependency,
) -> AgentResponse:
    """Execute the agent with its registered tools."""

    if orchestrator is None:
        raise HTTPException(
            status_code=503,
            detail="The configured LLM provider does not support tool calling.",
        )

    try:
        return await orchestrator.run(
            AgentRequest(
                query=payload.query,
                system_prompt=AGENT_SYSTEM_PROMPT,
            )
        )
    except AgentOrchestratorError as exc:
        raise HTTPException(
            status_code=502,
            detail="The agent could not complete the requested analysis.",
        ) from exc
