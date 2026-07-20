import logging
import re
import string
import time
from collections.abc import Callable
from functools import lru_cache
from typing import Any, TypeVar

import numpy as np
from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.core.llm_client import LLMClient, get_default_llm_client
from app.ingestion.models import Chunk
from app.prompts.loader import PromptRegistry, get_default_registry, log_prompt_used
from app.retrieval.bm25_index import get_bm25_index
from app.retrieval.embeddings import embed_texts
from app.retrieval.models import ScoredChunk
from app.retrieval.schemas import LLMRerankResult
from app.retrieval.vector_store import query_dense

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _in_date_range(effective_date: str | None, filters: dict) -> bool:
    if effective_date is None:
        return False
    date_from = filters.get("effective_date_from")
    date_to = filters.get("effective_date_to")
    if date_from and effective_date < date_from:
        return False
    if date_to and effective_date > date_to:
        return False
    return True


def _filter_sparse_results(
    results: list[tuple[Chunk, float]], filters: dict | None
) -> list[tuple[Chunk, float]]:
    if not filters:
        return results

    doc_category = filters.get("doc_category")
    doc_category_in = filters.get("doc_category_in")
    has_date_filter = filters.get("effective_date_from") or filters.get("effective_date_to")

    filtered = results
    if doc_category:
        filtered = [(c, s) for c, s in filtered if c.doc_category == doc_category]
    if doc_category_in is not None:
        allowed = set(doc_category_in)
        filtered = [(c, s) for c, s in filtered if c.doc_category in allowed]
    if has_date_filter:
        filtered = [(c, s) for c, s in filtered if _in_date_range(c.effective_date, filters)]
    return filtered


# ---- query-type classifier (picks alpha per query) ----

_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}\b")
_QUESTION_WORDS = {
    "what", "what's", "how", "why", "when", "who", "which", "where",
    "do", "does", "did", "is", "are", "was", "were", "can", "could",
    "should", "would", "will", "explain", "describe",
}
_STOPWORDS = _QUESTION_WORDS | {
    "a", "an", "the", "i", "my", "me", "for", "of", "to", "in", "on",
    "and", "or", "if", "need", "needs", "about", "you", "your",
}


def classify_query_alpha(
    query: str,
    sparse_alpha: float | None = None,
    dense_alpha: float | None = None,
    balanced_alpha: float | None = None,
) -> tuple[float, str]:
    """Cheap heuristic (no LLM call) picking a dense/sparse blend weight per query.

    Acronym- or short-keyword-style queries ("FMLA eligibility") lean sparse/BM25;
    longer natural-language conceptual questions lean dense.
    """
    sparse_alpha = sparse_alpha if sparse_alpha is not None else settings.hybrid_alpha_sparse_leaning
    dense_alpha = dense_alpha if dense_alpha is not None else settings.hybrid_alpha_dense_leaning
    balanced_alpha = balanced_alpha if balanced_alpha is not None else settings.retrieval_default_alpha

    tokens = query.strip().split()
    word_count = len(tokens)
    acronyms = _ACRONYM_RE.findall(query)

    normalized_tokens = [t.lower().strip(string.punctuation) for t in tokens]
    content_tokens = [t for t in normalized_tokens if t and t not in _STOPWORDS]
    keyword_density = len(content_tokens) / word_count if word_count else 0.0
    has_question_word = any(t in _QUESTION_WORDS for t in normalized_tokens)

    if acronyms:
        return sparse_alpha, f"acronym(s) detected ({', '.join(acronyms)}) -> lean sparse/BM25"

    if word_count <= 4 and keyword_density >= 0.75 and not has_question_word:
        return (
            sparse_alpha,
            f"short keyword-dense query ({word_count} words, density={keyword_density:.2f}) -> lean sparse/BM25",
        )

    if has_question_word or word_count >= 6:
        return (
            dense_alpha,
            f"natural-language/conceptual query (question_word={has_question_word}, {word_count} words) -> lean dense",
        )

    return balanced_alpha, f"no strong signal ({word_count} words, density={keyword_density:.2f}) -> balanced"


# ---- score fusion ----


def _min_max_normalize(results: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
    if not results:
        return []
    scores = [score for _, score in results]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [(chunk, 1.0) for chunk, _ in results]
    return [(chunk, (score - lo) / (hi - lo)) for chunk, score in results]


def _weighted_fusion(
    dense_results: list[tuple[Chunk, float]],
    sparse_results: list[tuple[Chunk, float]],
    alpha: float,
) -> list[ScoredChunk]:
    """score = alpha * normalized_dense_score + (1 - alpha) * normalized_sparse_score."""
    norm_dense = _min_max_normalize(dense_results)
    norm_sparse = _min_max_normalize(sparse_results)

    fused: dict[str, dict] = {}

    for rank, (chunk, norm_score) in enumerate(norm_dense, start=1):
        entry = fused.setdefault(
            chunk.chunk_id,
            {"chunk": chunk, "dense_score": 0.0, "sparse_score": 0.0, "dense_rank": None, "sparse_rank": None},
        )
        entry["dense_score"] = norm_score
        entry["dense_rank"] = rank

    for rank, (chunk, norm_score) in enumerate(norm_sparse, start=1):
        entry = fused.setdefault(
            chunk.chunk_id,
            {"chunk": chunk, "dense_score": 0.0, "sparse_score": 0.0, "dense_rank": None, "sparse_rank": None},
        )
        entry["sparse_score"] = norm_score
        entry["sparse_rank"] = rank

    scored = [
        ScoredChunk(
            chunk=entry["chunk"],
            score=alpha * entry["dense_score"] + (1 - alpha) * entry["sparse_score"],
            retrieval_method="hybrid",
            dense_rank=entry["dense_rank"],
            sparse_rank=entry["sparse_rank"],
        )
        for entry in fused.values()
    ]
    scored.sort(key=lambda sc: sc.score, reverse=True)
    return scored


def hybrid_search(
    query: str,
    alpha: float | None = None,
    top_k_dense: int = settings.retrieval_top_k_dense,
    top_k_sparse: int = settings.retrieval_top_k_sparse,
    filters: dict | None = None,
) -> list[ScoredChunk]:
    if alpha is None:
        alpha, reason = classify_query_alpha(query)
        logger.info("hybrid_search: alpha=%.2f (auto) reason=%r query=%r", alpha, reason, query)
    else:
        logger.info("hybrid_search: alpha=%.2f (explicit) query=%r", alpha, query)

    dense_results = query_dense(query, top_k_dense, filters)

    sparse_results = get_bm25_index().query(query, top_k_sparse)
    sparse_results = _filter_sparse_results(sparse_results, filters)

    return _weighted_fusion(dense_results, sparse_results, alpha)


@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    return CrossEncoder(settings.reranker_model_name)


def rerank(query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
    if not candidates:
        return []

    model = _get_reranker()
    pairs = [(query, scored.chunk.chunk_text) for scored in candidates]
    raw_scores = model.predict(pairs)

    reranked = [
        scored.model_copy(update={"score": float(score), "retrieval_method": "rerank"})
        for scored, score in zip(candidates, raw_scores)
    ]
    reranked.sort(key=lambda sc: sc.score, reverse=True)
    return reranked[:top_n]


# ---- MMR (second-stage diversity selection) ----


def mmr_select(
    candidates: list[ScoredChunk],
    top_n: int,
    diversity_lambda: float = settings.diversity_lambda,
) -> list[ScoredChunk]:
    """Select top_n from cross-encoder-scored candidates, balancing relevance
    against redundancy with chunks already selected.

    score(d) = (1 - diversity_lambda) * relevance(d) - diversity_lambda * max_sim(d, selected)

    diversity_lambda=0 -> pure relevance (equivalent to taking the top_n as-is);
    diversity_lambda=1 -> pure diversity (ignores relevance entirely).
    """
    if not candidates:
        return []
    if len(candidates) <= top_n:
        return [c.model_copy(update={"retrieval_method": "mmr"}) for c in candidates]

    texts = [c.chunk.contextualized_text or c.chunk.chunk_text for c in candidates]
    embeddings = np.array(embed_texts(texts))
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit_embeddings = embeddings / np.clip(norms, 1e-9, None)

    scores = [c.score for c in candidates]
    lo, hi = min(scores), max(scores)
    relevance = [1.0] * len(candidates) if hi == lo else [(s - lo) / (hi - lo) for s in scores]

    selected: list[int] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected) < top_n:
        best_idx, best_mmr_score = None, -float("inf")
        for i in remaining:
            redundancy = 0.0
            if selected:
                redundancy = float(np.max(unit_embeddings[i] @ unit_embeddings[selected].T))
            mmr_score = (1 - diversity_lambda) * relevance[i] - diversity_lambda * redundancy
            if mmr_score > best_mmr_score:
                best_idx, best_mmr_score = i, mmr_score
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [candidates[i].model_copy(update={"retrieval_method": "mmr"}) for i in selected]


# ---- optional LLM-judge re-rank ----


def _is_ambiguous(candidates: list[ScoredChunk], margin: float) -> bool:
    """True when the selected pool's cross-encoder scores are too close together
    to trust the ranking as-is (small spread from best to worst of the pool)."""
    if len(candidates) < 2:
        return False
    scores = [c.score for c in candidates]
    return (max(scores) - min(scores)) < margin


def _format_passages_for_judge(candidates: list[ScoredChunk]) -> str:
    return "\n\n".join(
        f"chunk_id: {c.chunk.chunk_id}\ntext: {c.chunk.chunk_text}" for c in candidates
    )


def llm_rerank(
    query: str,
    candidates: list[ScoredChunk],
    top_n: int,
    llm_client: LLMClient | None = None,
    prompt_registry: PromptRegistry | None = None,
) -> list[ScoredChunk]:
    """Ask the LLM to order candidates by how directly they answer the query.
    Meant to run selectively (see _is_ambiguous), not on every query."""
    if not candidates:
        return []

    client = llm_client or get_default_llm_client()
    registry = prompt_registry or get_default_registry()
    template = registry.get("llm_reranker")
    log_prompt_used("llm_reranker", template)

    system_prompt = template.render_system()
    user_prompt = template.render_user(query=query, passages=_format_passages_for_judge(candidates))
    result = client.generate_structured(system_prompt, user_prompt, LLMRerankResult)

    by_id = {c.chunk.chunk_id: c for c in candidates}
    ranked: list[ScoredChunk] = []
    for judgment in result.ranked:
        scored = by_id.get(judgment.chunk_id)
        if scored is None:
            continue
        ranked.append(scored.model_copy(update={"retrieval_method": "llm_rerank"}))

    mentioned_ids = {c.chunk.chunk_id for c in ranked}
    for c in candidates:
        if c.chunk.chunk_id not in mentioned_ids:
            ranked.append(c)

    return ranked[:top_n]


# ---- stage timing/logging (Langfuse span if a trace is given, else plain logging) ----


def _run_stage(
    trace: Any | None,
    stage_name: str,
    fn: Callable[[], T],
    extra_metadata: dict | None = None,
) -> T:
    start = time.perf_counter()
    span = trace.span(name=f"retrieve.{stage_name}", input={"stage": stage_name}) if trace is not None else None

    result = fn()

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    count = len(result) if hasattr(result, "__len__") else None
    metadata = {"latency_ms": latency_ms, "result_count": count, **(extra_metadata or {})}

    if span is not None:
        span.end(output={"result_count": count}, metadata=metadata)
    else:
        logger.info("retrieve stage=%s latency_ms=%.2f metadata=%s", stage_name, latency_ms, metadata)

    return result


def retrieve(
    query: str,
    doc_category_filter: str | None = None,
    allowed_categories: list[str] | None = None,
    top_n: int = settings.retrieval_top_n,
    alpha: float | None = None,
    trace: Any | None = None,
    llm_client: LLMClient | None = None,
) -> list[ScoredChunk]:
    """hybrid_search -> cross-encoder rerank -> MMR selection -> (conditionally) LLM-judge re-rank.

    allowed_categories is an RBAC filter (see app/agents/retriever_agent.py):
    when given, it's applied as a mandatory AND-ed constraint on top of
    doc_category_filter on both the dense and sparse paths — a caller can't
    widen access by also passing doc_category_filter for a category they
    aren't allowed. None means unrestricted (used by internal callers like
    the eval harness that don't have an authenticated user); an empty list
    means zero categories granted, not "all of them".
    """
    if allowed_categories is not None and len(allowed_categories) == 0:
        logger.info("retrieve: denied — allowed_categories is empty, query=%r", query)
        return []

    filters: dict = {}
    if doc_category_filter:
        filters["doc_category"] = doc_category_filter
    if allowed_categories is not None:
        filters["doc_category_in"] = allowed_categories
    filters = filters or None

    hybrid_candidates = _run_stage(
        trace,
        "hybrid_search",
        lambda: hybrid_search(
            query,
            alpha=alpha,
            top_k_dense=settings.retrieval_top_k_dense,
            top_k_sparse=settings.retrieval_top_k_sparse,
            filters=filters,
        ),
    )

    pool_size = min(len(hybrid_candidates), max(top_n, settings.mmr_candidate_pool_size))
    cross_encoder_scored = _run_stage(
        trace, "cross_encoder_rerank", lambda: rerank(query, hybrid_candidates, top_n=pool_size)
    )

    mmr_selected = _run_stage(
        trace,
        "mmr_selection",
        lambda: mmr_select(cross_encoder_scored, top_n=top_n, diversity_lambda=settings.diversity_lambda),
    )

    ambiguous = _is_ambiguous(mmr_selected, settings.llm_rerank_ambiguity_margin)
    if settings.enable_llm_rerank and ambiguous:
        client = llm_client or get_default_llm_client()
        return _run_stage(
            trace,
            "llm_judge_rerank",
            lambda: llm_rerank(query, mmr_selected, top_n, llm_client=client),
            extra_metadata={"triggered": True, "ambiguous": True},
        )

    logger.info(
        "retrieve: llm_rerank skipped (enabled=%s, ambiguous=%s)", settings.enable_llm_rerank, ambiguous
    )
    return mmr_selected
