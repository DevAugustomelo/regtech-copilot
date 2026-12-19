"""Orchestrate LGPD documentary compliance assessments."""

from uuid import UUID

from regtech_copilot.compliance.assessment_engine import AssessmentEngine
from regtech_copilot.compliance.evidence_search import EvidenceSearchTool
from regtech_copilot.compliance.legal_reference import LegalReferenceTool
from regtech_copilot.schemas.compliance import (
    Assessment,
    AssessmentStatus,
    Evidence,
    EvidenceSource,
    FollowUpResponse,
    Requirement,
)


class ComplianceOrchestrator:
    """Coordinate legal retrieval, evidence search, and assessment."""

    def __init__(
        self,
        legal_reference_tool: LegalReferenceTool,
        evidence_search_tool: EvidenceSearchTool,
        assessment_engine: AssessmentEngine,
    ) -> None:
        self.legal_reference_tool = legal_reference_tool
        self.evidence_search_tool = evidence_search_tool
        self.assessment_engine = assessment_engine

    async def assess(
        self,
        requirements: list[Requirement],
        document_ids: list[UUID],
        legal_top_k: int = 5,
        evidence_top_k: int = 5,
    ) -> list[Assessment]:
        """Assess selected requirements against selected documents."""

        if not requirements:
            raise ValueError("At least one requirement must be selected.")

        if not document_ids:
            raise ValueError("At least one document must be selected.")

        if legal_top_k <= 0 or evidence_top_k <= 0:
            raise ValueError("Retrieval limits must be greater than zero.")

        assessments: list[Assessment] = []

        for requirement in requirements:
            query = f"{requirement.title}. {requirement.description}"

            legal_references = await self.legal_reference_tool.search(
                query=query,
                legal_reference=requirement.legal_reference,
                top_k=legal_top_k,
            )

            if not legal_references:
                assessments.append(
                    Assessment(
                        requirement=requirement,
                        status=AssessmentStatus.NAO_AVALIADO,
                        justification=(
                            "Não foi possível recuperar trechos da "
                            "legislação correspondentes ao requisito."
                        ),
                        gaps=[
                            "Referência legal não localizada no documento "
                            "legislativo indexado."
                        ],
                        recommendations=[
                            "Verificar a disponibilidade e a indexação "
                            "do documento oficial da LGPD."
                        ],
                    )
                )
                continue

            evidence = await self.evidence_search_tool.search(
                query=query,
                document_ids=document_ids,
                top_k=evidence_top_k,
            )

            assessment = await self.assessment_engine.assess(
                requirement=requirement,
                legal_references=legal_references,
                evidence=evidence,
            )

            assessments.append(assessment)

        return assessments

    async def reassess(
        self,
        previous_assessment: Assessment,
        responses: list[FollowUpResponse],
        document_ids: list[UUID],
        legal_top_k: int = 5,
        evidence_top_k: int = 5,
    ) -> Assessment:
        """Reassess a requirement using previous evidence and user responses."""

        if not responses:
            raise ValueError("At least one response is required.")

        if not document_ids:
            raise ValueError("At least one document must be selected.")

        if legal_top_k <= 0 or evidence_top_k <= 0:
            raise ValueError("Retrieval limits must be greater than zero.")

        requirement = previous_assessment.requirement

        response_evidence = [
            Evidence(
                source_type=EvidenceSource.USER_RESPONSE,
                source_reference=f"Resposta à pergunta: {item.question}",
                excerpt=item.answer,
            )
            for item in responses
        ]

        base_query = f"{requirement.title}. {requirement.description}"

        response_context = " ".join(
            f"{item.question} {item.answer}" for item in responses
        )
        evidence_query = f"{base_query}. {response_context}"

        legal_references = previous_assessment.legal_references

        if not legal_references:
            legal_references = await self.legal_reference_tool.search(
                query=base_query,
                legal_reference=requirement.legal_reference,
                top_k=legal_top_k,
            )

        if not legal_references:
            raise ValueError(
                "Legal references could not be retrieved for reassessment."
            )

        new_evidence = await self.evidence_search_tool.search(
            query=evidence_query,
            document_ids=document_ids,
            top_k=evidence_top_k,
        )

        combined_evidence: list[Evidence] = []
        seen_chunks: set[UUID] = set()

        for item in previous_assessment.evidence + new_evidence:
            if item.source_type == EvidenceSource.DOCUMENT:
                if item.chunk_id in seen_chunks:
                    continue

                if item.chunk_id is not None:
                    seen_chunks.add(item.chunk_id)

            combined_evidence.append(item)

        combined_evidence.extend(response_evidence)

        return await self.assessment_engine.assess(
            requirement=requirement,
            legal_references=legal_references,
            evidence=combined_evidence,
        )
