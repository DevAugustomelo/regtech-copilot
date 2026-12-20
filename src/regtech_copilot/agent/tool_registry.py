"""Registry and execution of tools available to the agent."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from regtech_copilot.agent.assessment_store import AssessmentStore
from regtech_copilot.compliance.orchestrator import ComplianceOrchestrator
from regtech_copilot.compliance.requirement_catalog import (
    get_lgpd_requirements,
)
from regtech_copilot.documents.catalog import DocumentCatalog
from regtech_copilot.llm.base import ToolCall
from regtech_copilot.schemas.compliance import FollowUpResponse


class EmptyToolInput(BaseModel):
    """Input for tools that do not require arguments."""

    model_config = ConfigDict(extra="forbid")


class SearchLegalReferenceInput(BaseModel):
    """Arguments for searching an LGPD legal article."""

    model_config = ConfigDict(extra="forbid")

    article: int = Field(
        gt=0,
        le=99,
        description="Article number of the LGPD to retrieve.",
    )


class SearchEvidenceInput(BaseModel):
    """Arguments for searching documentary evidence."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3, description="Evidence search query.")
    document_ids: list[UUID] = Field(
        min_length=1,
        description="IDs of the indexed documents to search.",
    )
    top_k: int = Field(default=5, ge=1, le=20)


class AssessRequirementInput(BaseModel):
    """Arguments for assessing an LGPD requirement."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str = Field(
        min_length=1,
        description="ID of the LGPD requirement to assess.",
    )
    document_ids: list[UUID] = Field(
        min_length=1,
        description="IDs of the indexed documents to assess.",
    )


class ReassessRequirementInput(BaseModel):
    """Arguments for reassessing an LGPD requirement."""

    model_config = ConfigDict(extra="forbid")

    assessment_id: UUID = Field(
        description="ID of the previous application-generated assessment.",
    )
    responses: list[FollowUpResponse] = Field(
        min_length=1,
        description="User responses to the previous follow-up questions.",
    )
    document_ids: list[UUID] = Field(
        min_length=1,
        description="IDs of the indexed documents to consider.",
    )


class ToolNotFoundError(Exception):
    """Raised when the requested tool is not registered."""


class ToolInputError(Exception):
    """Raised when tool arguments fail validation."""


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Definition of a tool available to the LLM."""

    name: str
    description: str
    arguments_model: type[BaseModel]
    handler: Callable[[BaseModel], Awaitable[Any]]


class ToolRegistry:
    """Register tools, expose their schemas, and execute requests."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        """Register a tool by its unique name."""

        if definition.name in self._tools:
            raise ValueError(f"Tool already registered: {definition.name}")

        self._tools[definition.name] = definition

    def get_schemas(self) -> list[dict[str, Any]]:
        """Return tool definitions in OpenAI-compatible format."""

        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.arguments_model.model_json_schema(),
                },
            }
            for tool in self._tools.values()
        ]

    async def execute(self, tool_call: ToolCall) -> str:
        """Validate and execute a tool call, returning JSON content."""

        definition = self._tools.get(tool_call.name)

        if definition is None:
            raise ToolNotFoundError(f"Tool is not registered: {tool_call.name}")

        try:
            arguments = definition.arguments_model.model_validate(tool_call.arguments)
        except ValidationError as exc:
            raise ToolInputError(
                f"Invalid arguments for tool: {tool_call.name}"
            ) from exc

        result = await definition.handler(arguments)

        if isinstance(result, BaseModel):
            result = result.model_dump(mode="json")
        elif isinstance(result, list):
            result = [
                item.model_dump(mode="json") if isinstance(item, BaseModel) else item
                for item in result
            ]

        return json.dumps(result, ensure_ascii=False)


def create_tool_registry(
    compliance_orchestrator: ComplianceOrchestrator,
    document_catalog: DocumentCatalog,
    assessment_store: AssessmentStore,
) -> ToolRegistry:
    """Build the registry with the initial LGPD agent tools."""

    legal_reference_tool = compliance_orchestrator.legal_reference_tool
    evidence_search_tool = compliance_orchestrator.evidence_search_tool

    requirements = {item.requirement_id: item for item in get_lgpd_requirements()}

    async def list_requirements(
        arguments: BaseModel,
    ) -> list[BaseModel]:
        del arguments
        return list(get_lgpd_requirements())

    async def list_documents(
        arguments: BaseModel,
    ) -> list[dict[str, Any]]:
        del arguments

        return [
            {
                "document_id": str(document.document_id),
                "filename": document.filename,
                "page_count": document.page_count,
                "chunks_created": document.chunks_created,
            }
            for document in document_catalog.list_all()
        ]

    async def search_legal_reference(
        arguments: BaseModel,
    ) -> list[Any]:
        payload = cast(SearchLegalReferenceInput, arguments)
        article = payload.article

        return await legal_reference_tool.search(
            query=f"Art. {article} da LGPD",
            legal_reference=f"Art. {article}",
            top_k=5,
        )

    async def search_evidence(
        arguments: BaseModel,
    ) -> list[Any]:
        payload = cast(SearchEvidenceInput, arguments)

        return await evidence_search_tool.search(
            query=payload.query,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
        )

    async def assess_requirement(
        arguments: BaseModel,
    ) -> Any:
        payload = cast(AssessRequirementInput, arguments)

        requirement = requirements.get(payload.requirement_id)

        if requirement is None:
            raise ValueError(f"Unknown requirement ID: {payload.requirement_id}")

        assessments = await compliance_orchestrator.assess(
            requirements=[requirement],
            document_ids=payload.document_ids,
        )

        return assessment_store.save(assessments[0])

    async def reassess_requirement(
        arguments: BaseModel,
    ) -> Any:
        payload = cast(ReassessRequirementInput, arguments)

        previous_assessment = assessment_store.get(payload.assessment_id)

        reassessed = await compliance_orchestrator.reassess(
            previous_assessment=previous_assessment,
            responses=payload.responses,
            document_ids=payload.document_ids,
        )

        return assessment_store.save(reassessed)

    registry = ToolRegistry()

    definitions = [
        ToolDefinition(
            name="list_requirements",
            description=(
                "List the available LGPD documentary compliance "
                "requirements and their descriptions."
            ),
            arguments_model=EmptyToolInput,
            handler=list_requirements,
        ),
        ToolDefinition(
            name="list_documents",
            description=(
                "List indexed documents available for documentary "
                "compliance analysis, including their IDs and filenames."
            ),
            arguments_model=EmptyToolInput,
            handler=list_documents,
        ),
        ToolDefinition(
            name="search_legal_reference",
            description=("Retrieve traceable excerpts from a specific LGPD article."),
            arguments_model=SearchLegalReferenceInput,
            handler=search_legal_reference,
        ),
        ToolDefinition(
            name="search_evidence",
            description=(
                "Search selected indexed documents for evidence relevant "
                "to a question or compliance topic."
            ),
            arguments_model=SearchEvidenceInput,
            handler=search_evidence,
        ),
        ToolDefinition(
            name="assess_requirement",
            description=(
                "Perform a complete documentary assessment of one LGPD "
                "requirement using the selected indexed documents. "
                "This operation retrieves legal references, searches "
                "documentary evidence, and evaluates the requirement."
            ),
            arguments_model=AssessRequirementInput,
            handler=assess_requirement,
        ),
        ToolDefinition(
            name="reassess_requirement",
            description=(
                "Reassess a previous LGPD requirement assessment using "
                "the user's follow-up responses and selected indexed "
                "documents. Preserve the previous assessment context "
                "and evaluate new documentary evidence."
            ),
            arguments_model=ReassessRequirementInput,
            handler=reassess_requirement,
        ),
    ]

    for definition in definitions:
        registry.register(definition)

    return registry
