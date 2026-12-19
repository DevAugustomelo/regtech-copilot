"""Documentary LGPD compliance assessment endpoints."""

from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from regtech_copilot.api.dependencies import (
    ComplianceOrchestratorDependency,
)
from regtech_copilot.compliance.requirement_catalog import (
    get_lgpd_requirements,
)
from regtech_copilot.schemas.compliance import (
    Assessment,
    FollowUpResponse,
)

router = APIRouter(prefix="/compliance", tags=["Compliance"])


class ComplianceAssessmentRequest(BaseModel):
    """Request to start a compliance assessment."""

    model_config = ConfigDict(str_strip_whitespace=True)

    requirement_ids: list[str] = Field(min_length=1)
    document_ids: list[UUID] = Field(min_length=1)


class ComplianceReassessmentRequest(BaseModel):
    """Request to reassess a requirement after user responses."""

    previous_assessment: Assessment
    responses: list[FollowUpResponse] = Field(min_length=1)
    document_ids: list[UUID] = Field(min_length=1)


class ComplianceAssessmentResponse(BaseModel):
    """Response containing the generated assessments."""

    assessments: list[Assessment]


@router.post(
    "/assess",
    response_model=ComplianceAssessmentResponse,
    summary="Start an LGPD documentary compliance assessment",
)
async def assess_compliance(
    payload: ComplianceAssessmentRequest,
    orchestrator: ComplianceOrchestratorDependency,
) -> ComplianceAssessmentResponse:
    """Assess selected LGPD requirements against indexed documents."""

    catalog = {item.requirement_id: item for item in get_lgpd_requirements()}

    unknown_ids = set(payload.requirement_ids) - set(catalog)

    if unknown_ids:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown requirement IDs: {sorted(unknown_ids)}",
        )

    requirements = [
        catalog[requirement_id] for requirement_id in payload.requirement_ids
    ]

    try:
        assessments = await orchestrator.assess(
            requirements=requirements,
            document_ids=payload.document_ids,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return ComplianceAssessmentResponse(
        assessments=assessments,
    )


@router.post(
    "/reassess",
    response_model=Assessment,
    summary="Reassess a requirement using follow-up responses",
)
async def reassess_compliance(
    payload: ComplianceReassessmentRequest,
    orchestrator: ComplianceOrchestratorDependency,
) -> Assessment:
    """Reassess a requirement using new user responses and documents."""

    try:
        return await orchestrator.reassess(
            previous_assessment=payload.previous_assessment,
            responses=payload.responses,
            document_ids=payload.document_ids,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
