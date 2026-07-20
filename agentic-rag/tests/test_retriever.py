import logging

from app.ingestion.models import Chunk
from app.retrieval import retriever
from app.retrieval.bm25_index import BM25Index
from app.retrieval.models import ScoredChunk
from app.retrieval.retriever import classify_query_alpha, hybrid_search, llm_rerank, mmr_select
from app.retrieval.schemas import ChunkJudgment, LLMRerankResult


def _chunk(chunk_id: str, doc_name: str = "policy.pdf") -> Chunk:
    return Chunk(chunk_id=chunk_id, doc_name=doc_name, chunk_index=0, chunk_text="some text")


def _scored(chunk_id: str, score: float, method: str = "rerank") -> ScoredChunk:
    return ScoredChunk(chunk=_chunk(chunk_id), score=score, retrieval_method=method)


# ---- classify_query_alpha ----


def test_classify_acronym_query_leans_sparse() -> None:
    alpha, reason = classify_query_alpha("FMLA eligibility")
    assert alpha == retriever.settings.hybrid_alpha_sparse_leaning
    assert "acronym" in reason


def test_classify_short_keyword_query_leans_sparse() -> None:
    alpha, reason = classify_query_alpha("annual leave days")
    assert alpha == retriever.settings.hybrid_alpha_sparse_leaning
    assert "keyword-dense" in reason


def test_classify_natural_language_question_leans_dense() -> None:
    alpha, reason = classify_query_alpha("What happens if I need extended leave for a medical condition?")
    assert alpha == retriever.settings.hybrid_alpha_dense_leaning
    assert "natural-language" in reason


def test_classify_short_acronym_question_still_leans_sparse() -> None:
    # "PTO" is an acronym, which takes priority over the question-word signal —
    # a short lookup like this is exactly the kind of query BM25 handles well.
    alpha, reason = classify_query_alpha("What is PTO?")
    assert alpha == retriever.settings.hybrid_alpha_sparse_leaning
    assert "acronym" in reason


def test_classify_question_word_without_acronym_leans_dense() -> None:
    alpha, reason = classify_query_alpha("What is the leave policy?")
    assert alpha == retriever.settings.hybrid_alpha_dense_leaning


def test_classify_custom_alpha_overrides() -> None:
    alpha, _ = classify_query_alpha("FMLA eligibility", sparse_alpha=0.1)
    assert alpha == 0.1


# ---- score fusion ----


def test_min_max_normalize_handles_equal_scores() -> None:
    chunk_a, chunk_b = _chunk("a"), _chunk("b")
    normalized = retriever._min_max_normalize([(chunk_a, 5.0), (chunk_b, 5.0)])
    assert [score for _, score in normalized] == [1.0, 1.0]


def test_min_max_normalize_scales_to_unit_range() -> None:
    chunk_a, chunk_b, chunk_c = _chunk("a"), _chunk("b"), _chunk("c")
    normalized = retriever._min_max_normalize([(chunk_a, 0.0), (chunk_b, 5.0), (chunk_c, 10.0)])
    scores = {c.chunk_id: s for c, s in normalized}
    assert scores["a"] == 0.0
    assert scores["b"] == 0.5
    assert scores["c"] == 1.0


def test_weighted_fusion_alpha_one_is_dense_only() -> None:
    dense = [(_chunk("a"), 1.0), (_chunk("b"), 0.0)]
    sparse = [(_chunk("b"), 10.0), (_chunk("a"), 0.0)]

    fused = retriever._weighted_fusion(dense, sparse, alpha=1.0)

    assert fused[0].chunk.chunk_id == "a"
    assert fused[0].score == 1.0


def test_weighted_fusion_alpha_zero_is_sparse_only() -> None:
    dense = [(_chunk("a"), 1.0), (_chunk("b"), 0.0)]
    sparse = [(_chunk("b"), 10.0), (_chunk("a"), 0.0)]

    fused = retriever._weighted_fusion(dense, sparse, alpha=0.0)

    assert fused[0].chunk.chunk_id == "b"
    assert fused[0].score == 1.0


def test_weighted_fusion_missing_side_defaults_to_zero() -> None:
    dense = [(_chunk("a"), 1.0)]
    sparse: list = []

    fused = retriever._weighted_fusion(dense, sparse, alpha=0.5)

    assert fused[0].score == 0.5  # 0.5 * 1.0 (dense) + 0.5 * 0.0 (no sparse hit)
    assert fused[0].sparse_rank is None


def test_hybrid_search_uses_auto_classified_alpha_when_not_given(monkeypatch) -> None:
    chunk = _chunk("a")
    monkeypatch.setattr(retriever, "query_dense", lambda query, top_k, filters: [(chunk, 1.0)])
    monkeypatch.setattr(retriever, "get_bm25_index", lambda: BM25Index())

    results = hybrid_search("FMLA eligibility")

    assert len(results) == 1
    # alpha=sparse_leaning and no sparse hits -> dense contributes alpha * 1.0
    assert results[0].score == retriever.settings.hybrid_alpha_sparse_leaning


def test_hybrid_search_respects_explicit_alpha(monkeypatch) -> None:
    chunk = _chunk("a")
    monkeypatch.setattr(retriever, "query_dense", lambda query, top_k, filters: [(chunk, 1.0)])
    monkeypatch.setattr(retriever, "get_bm25_index", lambda: BM25Index())

    results = hybrid_search("FMLA eligibility", alpha=1.0)

    assert results[0].score == 1.0


# ---- BM25 indexes contextualized_text ----


def test_bm25_indexes_contextualized_text_when_present() -> None:
    chunk = Chunk(
        chunk_id="c1",
        doc_name="policy.pdf",
        chunk_index=0,
        chunk_text="Employees get time off.",
        contextualized_text="This chunk is from the FMLA policy. Employees get time off.",
    )
    # rank_bm25's IDF is exactly 0 (filtered out by `score > 0`) when a term
    # appears in precisely half a corpus, so use 3 chunks (1 with the term, 2
    # without) rather than a 1-of-2 split, to keep this a realistic corpus.
    noise_chunks = [
        Chunk(chunk_id="c2", doc_name="other.pdf", chunk_index=0, chunk_text="unrelated parking policy text"),
        Chunk(chunk_id="c3", doc_name="other2.pdf", chunk_index=0, chunk_text="another unrelated document"),
    ]
    index = BM25Index()
    index.build([chunk, *noise_chunks])

    results = index.query("FMLA", top_k=5)

    assert len(results) == 1
    assert results[0][0].chunk_id == "c1"


def test_bm25_falls_back_to_raw_text_when_not_contextualized() -> None:
    chunk = Chunk(chunk_id="c1", doc_name="policy.pdf", chunk_index=0, chunk_text="parking permits")
    noise_chunks = [
        Chunk(chunk_id="c2", doc_name="other.pdf", chunk_index=0, chunk_text="unrelated FMLA text"),
        Chunk(chunk_id="c3", doc_name="other2.pdf", chunk_index=0, chunk_text="another unrelated document"),
    ]
    index = BM25Index()
    index.build([chunk, *noise_chunks])

    results = index.query("parking", top_k=5)

    assert len(results) == 1
    assert results[0][0].chunk_id == "c1"


# ---- mmr_select ----


def test_mmr_select_returns_all_tagged_when_pool_not_larger_than_top_n() -> None:
    candidates = [_scored("a", 1.0), _scored("b", 0.5)]

    result = mmr_select(candidates, top_n=2, diversity_lambda=0.5)

    assert [c.chunk.chunk_id for c in result] == ["a", "b"]
    assert all(c.retrieval_method == "mmr" for c in result)


def test_mmr_select_empty_candidates() -> None:
    assert mmr_select([], top_n=3, diversity_lambda=0.5) == []


def test_mmr_select_diversifies_near_duplicates(monkeypatch) -> None:
    # a and b are near-duplicate embeddings; c is distinct but lower relevance.
    vectors = {"a": [1.0, 0.0], "b": [1.0, 0.0], "c": [0.0, 1.0]}
    monkeypatch.setattr(
        retriever,
        "embed_texts",
        lambda texts: [vectors[cid] for cid in ["a", "b", "c"]],
    )
    candidates = [_scored("a", 1.0), _scored("b", 0.99), _scored("c", 0.5)]

    result = mmr_select(candidates, top_n=2, diversity_lambda=0.5)

    assert [c.chunk.chunk_id for c in result] == ["a", "c"]


def test_mmr_select_lambda_zero_is_pure_relevance(monkeypatch) -> None:
    vectors = {"a": [1.0, 0.0], "b": [1.0, 0.0], "c": [0.0, 1.0]}
    monkeypatch.setattr(
        retriever,
        "embed_texts",
        lambda texts: [vectors[cid] for cid in ["a", "b", "c"]],
    )
    candidates = [_scored("a", 1.0), _scored("b", 0.99), _scored("c", 0.5)]

    result = mmr_select(candidates, top_n=2, diversity_lambda=0.0)

    assert [c.chunk.chunk_id for c in result] == ["a", "b"]


# ---- llm_rerank ----


class _FakeJudgeClient:
    def __init__(self, ranked_ids: list[str]) -> None:
        self.ranked_ids = ranked_ids
        self.calls = 0

    def generate_structured(self, system_prompt, user_prompt, response_model):
        self.calls += 1
        return response_model(
            ranked=[ChunkJudgment(chunk_id=cid, justification="because") for cid in self.ranked_ids]
        )


def test_llm_rerank_orders_by_judge_and_appends_unmentioned() -> None:
    candidates = [_scored("c1", 0.5), _scored("c2", 0.4), _scored("c3", 0.3)]
    judge = _FakeJudgeClient(ranked_ids=["c3", "c1"])  # c2 omitted

    result = llm_rerank("query", candidates, top_n=3, llm_client=judge)

    assert [c.chunk.chunk_id for c in result] == ["c3", "c1", "c2"]
    assert result[0].retrieval_method == "llm_rerank"
    assert result[1].retrieval_method == "llm_rerank"
    assert judge.calls == 1


def test_llm_rerank_truncates_to_top_n() -> None:
    candidates = [_scored("c1", 0.5), _scored("c2", 0.4), _scored("c3", 0.3)]
    judge = _FakeJudgeClient(ranked_ids=["c1", "c2", "c3"])

    result = llm_rerank("query", candidates, top_n=2, llm_client=judge)

    assert len(result) == 2
    assert [c.chunk.chunk_id for c in result] == ["c1", "c2"]


def test_llm_rerank_empty_candidates_returns_empty() -> None:
    judge = _FakeJudgeClient(ranked_ids=[])
    assert llm_rerank("query", [], top_n=3, llm_client=judge) == []
    assert judge.calls == 0


# ---- ambiguity gating ----


def test_is_ambiguous_true_when_scores_close() -> None:
    candidates = [_scored("a", 0.81), _scored("b", 0.80)]
    assert retriever._is_ambiguous(candidates, margin=0.05) is True


def test_is_ambiguous_false_when_scores_spread() -> None:
    candidates = [_scored("a", 0.9), _scored("b", 0.1)]
    assert retriever._is_ambiguous(candidates, margin=0.05) is False


def test_is_ambiguous_false_for_single_candidate() -> None:
    assert retriever._is_ambiguous([_scored("a", 0.9)], margin=0.05) is False


# ---- stage logging (_run_stage) ----


class _FakeSpan:
    def __init__(self, name: str) -> None:
        self.name = name
        self.output = None
        self.metadata = None

    def end(self, output=None, metadata=None) -> None:
        self.output = output
        self.metadata = metadata


class _FakeTrace:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []

    def span(self, name: str, input: dict | None = None) -> _FakeSpan:
        span = _FakeSpan(name)
        self.spans.append(span)
        return span


def test_run_stage_logs_when_no_trace(caplog) -> None:
    caplog.set_level(logging.INFO, logger="app.retrieval.retriever")

    result = retriever._run_stage(None, "test_stage", lambda: [1, 2, 3])

    assert result == [1, 2, 3]
    assert any("stage=test_stage" in record.message for record in caplog.records)


def test_run_stage_creates_span_when_trace_given() -> None:
    trace = _FakeTrace()

    result = retriever._run_stage(trace, "test_stage", lambda: [1, 2, 3])

    assert result == [1, 2, 3]
    assert len(trace.spans) == 1
    assert trace.spans[0].name == "retrieve.test_stage"
    assert trace.spans[0].metadata["result_count"] == 3


# ---- retrieve() composition ----


def test_retrieve_skips_llm_rerank_when_disabled_by_default(monkeypatch) -> None:
    monkeypatch.setattr(retriever, "hybrid_search", lambda *a, **k: [_scored("a", 0.5), _scored("b", 0.49)])
    monkeypatch.setattr(retriever, "rerank", lambda *a, **k: [_scored("a", 0.5), _scored("b", 0.49)])
    monkeypatch.setattr(retriever, "mmr_select", lambda *a, **k: [_scored("a", 0.5), _scored("b", 0.49)])

    def fail_llm_rerank(*a, **k):
        raise AssertionError("llm_rerank should not run when disabled")

    monkeypatch.setattr(retriever, "llm_rerank", fail_llm_rerank)
    monkeypatch.setattr(retriever.settings, "enable_llm_rerank", False)

    result = retriever.retrieve("query", top_n=2)

    assert [c.chunk.chunk_id for c in result] == ["a", "b"]


def test_retrieve_runs_llm_rerank_when_enabled_and_ambiguous(monkeypatch) -> None:
    close_scores = [_scored("a", 0.51), _scored("b", 0.50)]
    monkeypatch.setattr(retriever, "hybrid_search", lambda *a, **k: close_scores)
    monkeypatch.setattr(retriever, "rerank", lambda *a, **k: close_scores)
    monkeypatch.setattr(retriever, "mmr_select", lambda *a, **k: close_scores)
    monkeypatch.setattr(
        retriever, "llm_rerank", lambda query, candidates, top_n, llm_client=None: [_scored("b", 0.0, "llm_rerank")]
    )
    monkeypatch.setattr(retriever.settings, "enable_llm_rerank", True)
    monkeypatch.setattr(retriever.settings, "llm_rerank_ambiguity_margin", 0.05)

    result = retriever.retrieve("query", top_n=2, llm_client=object())

    assert [c.chunk.chunk_id for c in result] == ["b"]


def test_retrieve_skips_llm_rerank_when_enabled_but_not_ambiguous(monkeypatch) -> None:
    spread_scores = [_scored("a", 0.9), _scored("b", 0.1)]
    monkeypatch.setattr(retriever, "hybrid_search", lambda *a, **k: spread_scores)
    monkeypatch.setattr(retriever, "rerank", lambda *a, **k: spread_scores)
    monkeypatch.setattr(retriever, "mmr_select", lambda *a, **k: spread_scores)

    def fail_llm_rerank(*a, **k):
        raise AssertionError("llm_rerank should not run when the ranking isn't ambiguous")

    monkeypatch.setattr(retriever, "llm_rerank", fail_llm_rerank)
    monkeypatch.setattr(retriever.settings, "enable_llm_rerank", True)
    monkeypatch.setattr(retriever.settings, "llm_rerank_ambiguity_margin", 0.05)

    result = retriever.retrieve("query", top_n=2)

    assert [c.chunk.chunk_id for c in result] == ["a", "b"]


# ---- RBAC: allowed_categories enforcement ----


def _chunk_with_category(chunk_id: str, doc_category: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, doc_name="policy.pdf", chunk_index=0, chunk_text="text", doc_category=doc_category
    )


def test_retrieve_short_circuits_when_allowed_categories_is_empty(monkeypatch) -> None:
    def fail_hybrid_search(*a, **k):
        raise AssertionError("hybrid_search should not run when allowed_categories is empty")

    monkeypatch.setattr(retriever, "hybrid_search", fail_hybrid_search)

    result = retriever.retrieve("query", allowed_categories=[])

    assert result == []


def test_retrieve_passes_allowed_categories_into_hybrid_search_filters(monkeypatch) -> None:
    captured_filters = {}

    def fake_hybrid_search(query, alpha, top_k_dense, top_k_sparse, filters):
        captured_filters.update(filters or {})
        return [_scored("a", 0.9)]

    monkeypatch.setattr(retriever, "hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(retriever, "rerank", lambda *a, **k: [_scored("a", 0.9)])
    monkeypatch.setattr(retriever, "mmr_select", lambda *a, **k: [_scored("a", 0.9)])

    retriever.retrieve("query", allowed_categories=["HR", "Travel"])

    assert captured_filters["doc_category_in"] == ["HR", "Travel"]


def test_retrieve_unrestricted_when_allowed_categories_is_none(monkeypatch) -> None:
    captured_filters = {"unset": True}

    def fake_hybrid_search(query, alpha, top_k_dense, top_k_sparse, filters):
        captured_filters.clear()
        if filters:
            captured_filters.update(filters)
        return [_scored("a", 0.9)]

    monkeypatch.setattr(retriever, "hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(retriever, "rerank", lambda *a, **k: [_scored("a", 0.9)])
    monkeypatch.setattr(retriever, "mmr_select", lambda *a, **k: [_scored("a", 0.9)])

    retriever.retrieve("query", allowed_categories=None)

    assert "doc_category_in" not in captured_filters


def test_filter_sparse_results_enforces_allowed_categories() -> None:
    results = [
        (_chunk_with_category("c1", "HR"), 1.0),
        (_chunk_with_category("c2", "Compliance"), 0.9),
    ]

    filtered = retriever._filter_sparse_results(results, {"doc_category_in": ["HR", "Travel"]})

    assert [c.chunk_id for c, _ in filtered] == ["c1"]


def test_filter_sparse_results_empty_allowed_categories_excludes_everything() -> None:
    results = [(_chunk_with_category("c1", "HR"), 1.0)]

    filtered = retriever._filter_sparse_results(results, {"doc_category_in": []})

    assert filtered == []


def test_filter_sparse_results_combines_doc_category_and_allowed_categories() -> None:
    # even if a caller also passes doc_category_filter, allowed_categories still
    # constrains the result — RBAC can't be widened by an explicit filter.
    results = [
        (_chunk_with_category("c1", "Compliance"), 1.0),
        (_chunk_with_category("c2", "HR"), 0.9),
    ]

    filtered = retriever._filter_sparse_results(
        results, {"doc_category": "Compliance", "doc_category_in": ["HR", "Travel"]}
    )

    assert filtered == []
