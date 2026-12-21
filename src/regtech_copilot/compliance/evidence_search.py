"""Search selected documents and return traceable evidence."""

from uuid import UUID

from regtech_copilot.documents.catalog import (
    DocumentCatalog,
    DocumentCategory,
)
from regtech_copilot.retrieval.service import RetrievalService
from regtech_copilot.schemas.compliance import Evidence, EvidenceSource


class EvidenceSearchTool:
    """Retrieve documentary evidence from selected indexed documents."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        document_catalog: DocumentCatalog,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.document_catalog = document_catalog

    async def search(
        self,
        query: str,
        document_ids: list[UUID],
        top_k: int = 5,
    ) -> list[Evidence]:
        """Search selected documents and convert chunks into evidence."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not document_ids:
            raise ValueError("At least one document must be selected.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        organizational_document_ids: list[UUID] = []
        for document_id in dict.fromkeys(document_ids):
            record = self.document_catalog.get(str(document_id))
            if record is None:
                raise ValueError(f"Document not found: {document_id}")
            if record.category == DocumentCategory.ORGANIZATIONAL:
                organizational_document_ids.append(document_id)

        if not organizational_document_ids:
            return []

        results = await self.retrieval_service.retrieve(
            query=query,
            top_k=top_k,
            document_ids=organizational_document_ids,
            expand_article_context=False,
        )

        documents: dict[UUID, str] = {}
        evidence_items: list[Evidence] = []
        seen_chunks: set[UUID] = set()

        for result in results:
            chunk = result.chunk

            if chunk.chunk_id in seen_chunks:
                continue

            seen_chunks.add(chunk.chunk_id)

            filename = chunk.metadata.get("filename")

            if not isinstance(filename, str) or not filename.strip():
                document = documents.get(chunk.document_id)

                if document is None:
                    record = self.document_catalog.get(str(chunk.document_id))

                    if record is None:
                        raise ValueError(f"Document not found: {chunk.document_id}")

                    document = record.filename
                    documents[chunk.document_id] = document

                filename = document

            page_reference = (
                f", página {chunk.page_number}" if chunk.page_number is not None else ""
            )

            source_reference = f"{filename}{page_reference}, trecho {chunk.chunk_index}"

            evidence_items.append(
                Evidence(
                    source_type=EvidenceSource.DOCUMENT,
                    source_reference=source_reference,
                    excerpt=chunk.content,
                    document_id=chunk.document_id,
                    filename=filename,
                    chunk_id=chunk.chunk_id,
                    page_number=chunk.page_number,
                )
            )

        return evidence_items
