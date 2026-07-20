#!/usr/bin/env python
"""Ingest a folder of PDFs and index the resulting chunks into Chroma + BM25."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.retrieval.bm25_index import BM25Index
from app.retrieval.vector_store import add_chunks
from scripts.ingest_cli import ingest_folder


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest + index PDFs into Chroma and BM25.")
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

    chunks = ingest_folder(
        args.folder, args.category, args.effective_date, contextualize=not args.no_contextualize
    )
    if not chunks:
        print(f"No chunks produced from {args.folder}")
        return

    add_chunks(chunks)

    bm25 = BM25Index()
    bm25_path = Path(settings.bm25_index_path)
    if bm25_path.exists():
        bm25.load(str(bm25_path))
    merged = {chunk.chunk_id: chunk for chunk in bm25.chunks}
    merged.update({chunk.chunk_id: chunk for chunk in chunks})
    bm25.build(list(merged.values()))
    bm25.save()

    print(f"Indexed {len(chunks)} chunks from {args.folder} into Chroma + BM25.")


if __name__ == "__main__":
    main()
