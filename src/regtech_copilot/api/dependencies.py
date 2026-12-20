"""FastAPI dependencies for shared application services."""

from typing import Annotated, cast

from fastapi import Depends, Request

from regtech_copilot.agent.orchestrator import AgentOrchestrator
from regtech_copilot.compliance.orchestrator import ComplianceOrchestrator
from regtech_copilot.generation.service import GenerationService
from regtech_copilot.ingestion.service import IngestionService


def get_ingestion_service(request: Request) -> IngestionService:
    """Retrieve the shared ingestion service from application state."""

    return cast(
        IngestionService,
        request.app.state.ingestion_service,
    )


def get_generation_service(request: Request) -> GenerationService:
    """Retrieve the shared generation service from application state."""

    return cast(
        GenerationService,
        request.app.state.generation_service,
    )


IngestionServiceDependency = Annotated[
    IngestionService,
    Depends(get_ingestion_service),
]

GenerationServiceDependency = Annotated[
    GenerationService,
    Depends(get_generation_service),
]


def get_compliance_orchestrator(
    request: Request,
) -> ComplianceOrchestrator:
    """Retrieve the shared compliance orchestrator."""

    return cast(
        ComplianceOrchestrator,
        request.app.state.compliance_orchestrator,
    )


ComplianceOrchestratorDependency = Annotated[
    ComplianceOrchestrator,
    Depends(get_compliance_orchestrator),
]


def get_agent_orchestrator(
    request: Request,
) -> AgentOrchestrator | None:
    """Retrieve the agent orchestrator when the configured provider supports it."""

    return cast(
        AgentOrchestrator | None,
        request.app.state.agent_orchestrator,
    )


AgentOrchestratorDependency = Annotated[
    AgentOrchestrator | None,
    Depends(get_agent_orchestrator),
]
