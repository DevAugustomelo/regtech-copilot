"""In-memory storage for application-generated compliance assessments."""

from uuid import UUID

from regtech_copilot.schemas.compliance import Assessment


class AssessmentNotFoundError(LookupError):
    """Raised when an assessment does not exist in the store."""


class AssessmentStore:
    """Store and retrieve assessments by their application-generated IDs."""

    def __init__(self) -> None:
        self._assessments: dict[UUID, Assessment] = {}

    def save(self, assessment: Assessment) -> Assessment:
        """Store an assessment and return an isolated copy."""

        stored = assessment.model_copy(deep=True)
        self._assessments[stored.assessment_id] = stored

        return stored.model_copy(deep=True)

    def get(self, assessment_id: UUID) -> Assessment:
        """Retrieve an isolated copy of a stored assessment."""

        assessment = self._assessments.get(assessment_id)

        if assessment is None:
            raise AssessmentNotFoundError(f"Assessment not found: {assessment_id}")

        return assessment.model_copy(deep=True)
