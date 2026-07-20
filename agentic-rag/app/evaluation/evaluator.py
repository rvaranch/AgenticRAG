from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.evaluation.test_set import TestCase, load_test_set

RAGAS_METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


@dataclass
class EvalResult:
    question: str
    category: str
    generated_answer: str
    ground_truth: str
    retrieved_contexts: list[str]
    citations: list[dict]
    expected_sources: list[dict]
    scores: dict[str, float] = field(default_factory=dict)


def run_pipeline(test_cases: list[TestCase], graph: Any) -> list[EvalResult]:
    """Run each test question through the full agent graph and collect raw outcomes
    (no scoring yet — that's score_results, kept separate so each step is testable
    without needing both a live graph and a live RAGAS/judge-LLM setup at once)."""
    results: list[EvalResult] = []

    for case in test_cases:
        initial_state = {
            "original_query": case.question,
            "session_id": None,
            "chat_history": [],
            "retry_count": 0,
            "validation_retry_count": 0,
        }
        outcome = graph.invoke(initial_state)

        chunks = outcome.get("graded_chunks") or outcome.get("retrieved_chunks") or []
        contexts = [scored.chunk.chunk_text for scored in chunks]
        citations = [
            {"doc_name": c.doc_name, "page_number": c.page_number} for c in outcome.get("citations", [])
        ]

        results.append(
            EvalResult(
                question=case.question,
                category=case.category,
                generated_answer=outcome.get("generated_answer", ""),
                ground_truth=case.ground_truth_answer,
                retrieved_contexts=contexts,
                citations=citations,
                expected_sources=[source.model_dump() for source in case.expected_sources],
            )
        )

    return results


def _default_ragas_scorer(results: list[EvalResult]) -> list[dict[str, float]]:
    """Score with the real RAGAS library, judged by our own Anthropic model and
    sentence-transformers embeddings instead of RAGAS's OpenAI default, so this
    doesn't require an OpenAI key the rest of the project never asks for."""
    from datasets import Dataset
    from langchain_anthropic import ChatAnthropic
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    from app.core.config import settings

    judge_llm = LangchainLLMWrapper(
        ChatAnthropic(model=settings.anthropic_model, api_key=settings.anthropic_api_key)
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=settings.embedding_model_name)
    )

    dataset = Dataset.from_dict(
        {
            "question": [r.question for r in results],
            "answer": [r.generated_answer for r in results],
            "contexts": [r.retrieved_contexts or [""] for r in results],
            "ground_truth": [r.ground_truth for r in results],
        }
    )
    scored = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    scored_df = scored.to_pandas()
    return [
        {metric: float(scored_df.iloc[i][metric]) for metric in RAGAS_METRIC_NAMES}
        for i in range(len(results))
    ]


def score_results(
    results: list[EvalResult],
    scorer: Callable[[list[EvalResult]], list[dict[str, float]]] | None = None,
) -> list[EvalResult]:
    scorer = scorer or _default_ragas_scorer
    scores = scorer(results)
    for result, score in zip(results, scores):
        result.scores = score
    return results


def run_evaluation(
    test_cases: list[TestCase] | None = None,
    graph: Any = None,
    scorer: Callable[[list[EvalResult]], list[dict[str, float]]] | None = None,
) -> list[EvalResult]:
    if test_cases is None:
        test_cases = load_test_set()
    if graph is None:
        from app.agents.graph import get_default_graph

        graph = get_default_graph()

    results = run_pipeline(test_cases, graph)
    return score_results(results, scorer=scorer)
