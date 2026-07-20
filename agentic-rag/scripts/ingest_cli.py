#!/usr/bin/env python
"""CLI to run PDF ingestion (load -> chunk -> contextualize -> enrich) without a vector store."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.ingestion.chunker import chunk_document
from app.ingestion.contextualizer import contextualize_chunks
from app.ingestion.loader import load_pdf
from app.ingestion.metadata import enrich_metadata
from app.ingestion.models import Chunk


def ingest_folder(
    folder: Path, doc_category: str, effective_date: str | None, contextualize: bool = True
) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for pdf_path in sorted(folder.glob("*.pdf")):
        pages = load_pdf(str(pdf_path))
        doc_chunks = chunk_document(pages, settings.chunk_size, settings.chunk_overlap)

        if contextualize and doc_chunks:
            full_text = "\n\n".join(page.raw_text for page in pages)
            doc_chunks = contextualize_chunks(doc_chunks, full_text)

        all_chunks.extend(
            enrich_metadata(chunk, doc_category, effective_date) for chunk in doc_chunks
        )
    return all_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a folder of PDFs (load, chunk, contextualize, enrich).")
    parser.add_argument("folder", type=Path, help="Folder containing PDF files")
    parser.add_argument("category", help='Document category, e.g. "HR", "Compliance"')
    parser.add_argument("--effective-date", default=None, help="Effective date, e.g. 2026-01-01")
    parser.add_argument(
        "--no-contextualize",
        action="store_true",
        help="Skip the LLM contextualization step (faster, no API calls; embeds raw chunk text).",
    )
    args = parser.parse_args()

    if not args.folder.is_dir():
        parser.error(f"{args.folder} is not a directory")

    pdf_paths = sorted(args.folder.glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {args.folder}")
        return

    all_chunks = ingest_folder(
        args.folder, args.category, args.effective_date, contextualize=not args.no_contextualize
    )

    num_docs = len(pdf_paths)
    num_chunks = len(all_chunks)
    avg_chunk_size = sum(len(c.chunk_text) for c in all_chunks) / num_chunks if num_chunks else 0

    print(f"Documents processed: {num_docs}")
    print(f"Chunks produced:     {num_chunks}")
    print(f"Avg chunk size:      {avg_chunk_size:.0f} chars")


if __name__ == "__main__":
    main()
