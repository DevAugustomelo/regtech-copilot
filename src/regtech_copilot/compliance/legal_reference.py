"""Search the indexed LGPD document for traceable legal references."""

import re
from uuid import UUID

from regtech_copilot.documents.catalog import DocumentCatalog, DocumentCategory
from regtech_copilot.retrieval.service import RetrievalService
from regtech_copilot.schemas.compliance import LegalReference


class LegalReferenceTool:
    """Retrieve legal excerpts exclusively from the indexed LGPD document."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        document_catalog: DocumentCatalog,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.document_catalog = document_catalog

    @staticmethod
    def _extract_article_number(legal_reference: str) -> str:
        """Extract the article number from a legal reference."""

        match = re.search(
            r"\bart(?:igo)?\.?\s*(\d+)",
            legal_reference,
            re.IGNORECASE,
        )

        if match is None:
            raise ValueError("Legal reference must contain a valid article number.")

        return match.group(1)

    async def search(
        self,
        query: str,
        legal_reference: str,
        top_k: int = 5,
    ) -> list[LegalReference]:
        """Search the LGPD document and return matching legal excerpts."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not legal_reference.strip():
            raise ValueError("Legal reference cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        article_number = self._extract_article_number(legal_reference)

        documents = self.document_catalog.list_by_category(
            DocumentCategory.LEGAL_REFERENCE
        )

        if not documents:
            raise ValueError("No indexed legal-reference document was found.")

        documents_by_id = {
            UUID(document.document_id): document for document in documents
        }
        document_ids = list(documents_by_id)

        results = await self.retrieval_service.retrieve(
            query=query,
            top_k=top_k,
            document_ids=document_ids,
        )

        references: list[LegalReference] = []
        seen_chunks: set[UUID] = set()

        for result in results:
            chunk = result.chunk

            chunk_article = chunk.metadata.get("article_reference")

            if (
                not isinstance(chunk_article, str)
                or chunk_article.strip() != article_number
            ):
                continue

            if chunk.chunk_id in seen_chunks:
                continue

            seen_chunks.add(chunk.chunk_id)

            page_reference = (
                f", página {chunk.page_number}" if chunk.page_number is not None else ""
            )

            filename = chunk.metadata.get("filename")

            if not isinstance(filename, str) or not filename.strip():
                document = documents_by_id.get(chunk.document_id)
                filename = (
                    document.filename if document is not None else "Documento legal"
                )

            references.append(
                LegalReference(
                    legal_reference=legal_reference,
                    source_reference=(
                        f"{filename}{page_reference}, trecho {chunk.chunk_index}"
                    ),
                    excerpt=chunk.content,
                    document_id=chunk.document_id,
                    filename=filename,
                    chunk_id=chunk.chunk_id,
                    page_number=chunk.page_number,
                )
            )

        return references
