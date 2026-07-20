from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.dependencies import get_current_user, require_role
from app.api.schemas import (
    DeleteDocumentResponse,
    DocumentIngestResult,
    DocumentInfo,
    IngestResponse,
)
from app.core.config import settings
from app.ingestion.chunker import chunk_document
from app.ingestion.contextualizer import contextualize_chunks
from app.ingestion.loader import load_pdf_bytes
from app.ingestion.metadata import enrich_metadata
from app.ingestion.models import Chunk
from app.retrieval.bm25_index import get_bm25_index
from app.retrieval.vector_store import add_chunks, delete_document, list_documents

router = APIRouter(prefix="/documents", tags=["documents"], dependencies=[Depends(get_current_user)])


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_role("hr_admin"))],
)
async def ingest_documents(
    files: list[UploadFile] = File(...),
    doc_category: str = Form(...),
    effective_date: str | None = Form(None),
) -> IngestResponse:
    if not files:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "At least one PDF file must be uploaded.")

    all_chunks: list[Chunk] = []
    per_document: list[DocumentIngestResult] = []

    for upload in files:
        filename = upload.filename or "untitled.pdf"
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"'{filename}' is not a PDF file.")

        data = await upload.read()
        if not data:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"'{filename}' is empty.")

        try:
            pages = load_pdf_bytes(data, doc_name=filename)
        except Exception as exc:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, f"Could not parse '{filename}' as a PDF: {exc}"
            ) from exc

        if not pages:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"'{filename}' has no extractable pages.")

        doc_chunks = chunk_document(pages, settings.chunk_size, settings.chunk_overlap)

        if settings.contextualize_chunks_enabled and doc_chunks:
            full_text = "\n\n".join(page.raw_text for page in pages)
            doc_chunks = contextualize_chunks(doc_chunks, full_text)

        enriched = [enrich_metadata(chunk, doc_category, effective_date) for chunk in doc_chunks]
        all_chunks.extend(enriched)
        per_document.append(
            DocumentIngestResult(doc_name=filename, num_pages=len(pages), num_chunks=len(enriched))
        )

    add_chunks(all_chunks)

    bm25 = get_bm25_index()
    merged = {chunk.chunk_id: chunk for chunk in bm25.chunks}
    merged.update({chunk.chunk_id: chunk for chunk in all_chunks})
    bm25.build(list(merged.values()))
    bm25.save()

    avg_chunk_size = sum(len(c.chunk_text) for c in all_chunks) / len(all_chunks) if all_chunks else 0.0

    return IngestResponse(
        num_documents=len(files),
        num_chunks=len(all_chunks),
        avg_chunk_size=avg_chunk_size,
        documents=per_document,
    )


@router.get("", response_model=list[DocumentInfo])
def list_documents_endpoint() -> list[DocumentInfo]:
    return [DocumentInfo(**doc) for doc in list_documents()]


@router.delete(
    "/{doc_name}",
    response_model=DeleteDocumentResponse,
    dependencies=[Depends(require_role("hr_admin"))],
)
def delete_document_endpoint(doc_name: str) -> DeleteDocumentResponse:
    chroma_deleted = delete_document(doc_name)

    bm25 = get_bm25_index()
    bm25_deleted = bm25.remove_document(doc_name)
    if bm25_deleted:
        bm25.save()

    if chroma_deleted == 0 and bm25_deleted == 0:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"Document '{doc_name}' was not found in the index."
        )

    return DeleteDocumentResponse(doc_name=doc_name, chunks_removed=max(chroma_deleted, bm25_deleted))
