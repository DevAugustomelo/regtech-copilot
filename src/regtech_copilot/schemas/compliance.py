"""Domain models for LGPD documentary compliance assessments."""

from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AssessmentStatus(StrEnum):
    """Possible outcomes of a compliance requirement assessment."""

    ATENDIDO = "atendido"
    NAO_ATENDIDO = "nao_atendido"
    NAO_AVALIADO = "nao_avaliado"
    EVIDENCIA_INSUFICIENTE = "evidencia_insuficiente"


class EvidenceSource(StrEnum):
    """Origin of an evidence item."""

    DOCUMENT = "document"
    USER_RESPONSE = "user_response"


class Requirement(BaseModel):
    """Legal requirement selected for documentary assessment."""

    model_config = ConfigDict(str_strip_whitespace=True)

    requirement_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1)
    legal_reference: str = Field(min_length=1, max_length=200)


class Evidence(BaseModel):
    """Information supporting an assessment, with its origin."""

    model_config = ConfigDict(str_strip_whitespace=True)

    evidence_id: UUID = Field(default_factory=uuid4)
    source_type: EvidenceSource
    source_reference: str = Field(min_length=1, max_length=500)
    excerpt: str = Field(min_length=1)
    document_id: UUID | None = None
    filename: str | None = Field(default=None, max_length=255)
    chunk_id: UUID | None = None
    page_number: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_source(self) -> "Evidence":
        """Require document identification for documentary evidence."""

        if self.source_type == EvidenceSource.DOCUMENT and (
            self.document_id is None or self.filename is None
        ):
            raise ValueError("Document evidence requires document_id and filename.")

        return self


class LegalReference(BaseModel):
    """A traceable excerpt from the legal reference document."""

    model_config = ConfigDict(str_strip_whitespace=True)

    legal_reference: str = Field(min_length=1, max_length=200)
    source_reference: str = Field(min_length=1, max_length=500)
    excerpt: str = Field(min_length=1)
    document_id: UUID
    filename: str = Field(min_length=1, max_length=255)
    chunk_id: UUID
    page_number: int | None = Field(default=None, ge=1)


class Assessment(BaseModel):
    """Assessment result for an individual legal requirement."""

    model_config = ConfigDict(str_strip_whitespace=True)

    assessment_id: UUID = Field(default_factory=uuid4)
    requirement: Requirement
    status: AssessmentStatus
    justification: str = Field(min_length=1)
    evidence: list[Evidence] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    legal_references: list[LegalReference] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence(self) -> "Assessment":
        """Require documentary evidence for conclusive assessments."""

        conclusive_statuses = {
            AssessmentStatus.ATENDIDO,
            AssessmentStatus.NAO_ATENDIDO,
        }

        has_document_evidence = any(
            item.source_type == EvidenceSource.DOCUMENT for item in self.evidence
        )

        if self.status in conclusive_statuses and not has_document_evidence:
            raise ValueError(
                "Conclusive assessments require at least one documentary evidence item."
            )

        return self


class FollowUpResponse(BaseModel):
    """A user's response to an assessment follow-up question."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
