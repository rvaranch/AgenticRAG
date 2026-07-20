#!/usr/bin/env python
"""Quick eyeball test: run sample questions through the full retrieve() pipeline
and print each stage's output — hybrid search alpha, cross-encoder scores, MMR
selection, and the LLM-judge re-rank if it triggered — so you can see what each
stage actually changed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.retrieval.retriever import (
    _is_ambiguous,
    classify_query_alpha,
    hybrid_search,
    llm_rerank,
    mmr_select,
    rerank,
)

SAMPLE_QUERIES: list[tuple[str, str | None]] = [
    ("How many days of annual leave am I entitled to?", None),
    ("What is the process for reporting a compliance violation?", "Compliance"),
    ("Do I need pre-approval for international travel?", "Travel"),
    ("What is the probation period for new employees?", "HR"),
    ("FMLA eligibility", "HR"),
]


def _print_stage(label: str, results) -> None:
    print(f"  {label}:")
    if not results:
        print("    (no results)")
        return
    for rank, scored in enumerate(results, start=1):
        chunk = scored.chunk
        print(f"    {rank}. score={scored.score:.4f} chunk_id={chunk.chunk_id[:8]} | {chunk.doc_name}")


def main() -> None:
    for query, category_filter in SAMPLE_QUERIES:
        print("=" * 80)
        print(f"Query: {query}")
        if category_filter:
            print(f"Filter: doc_category={category_filter}")

        alpha, reason = classify_query_alpha(query)
        print(f"Auto alpha: {alpha:.2f} ({reason})")
        print("-" * 80)

        filters = {"doc_category": category_filter} if category_filter else None

        hybrid_candidates = hybrid_search(query, alpha=alpha, filters=filters)
        _print_stage(f"1. hybrid_search ({len(hybrid_candidates)} candidates)", hybrid_candidates[:5])

        pool_size = min(len(hybrid_candidates), max(settings.retrieval_top_n, settings.mmr_candidate_pool_size))
        cross_encoder_scored = rerank(query, hybrid_candidates, top_n=pool_size)
        _print_stage("2. cross-encoder rerank (top 5 of pool)", cross_encoder_scored[:5])

        mmr_selected = mmr_select(
            cross_encoder_scored, top_n=settings.retrieval_top_n, diversity_lambda=settings.diversity_lambda
        )
        _print_stage(f"3. MMR selection (diversity_lambda={settings.diversity_lambda})", mmr_selected)

        ambiguous = _is_ambiguous(mmr_selected, settings.llm_rerank_ambiguity_margin)
        print(f"  LLM-judge rerank: enabled={settings.enable_llm_rerank}, ambiguous={ambiguous}")
        if settings.enable_llm_rerank and ambiguous:
            judged = llm_rerank(query, mmr_selected, top_n=settings.retrieval_top_n)
            _print_stage("4. LLM-judge rerank (triggered)", judged)
        else:
            print("    (skipped)")

        print()


if __name__ == "__main__":
    main()
