from app.agents.schemas import Citation
from app.evaluation.evaluator import EvalResult, run_evaluation, run_pipeline, score_results
from app.evaluation.reporter import build_markdown_report
from app.evaluation.test_set import TestCase, load_test_set
from app.ingestion.models import Chunk
from app.retrieval.models import ScoredChunk

VALID_CATEGORIES = {"HR", "Compliance", "Travel", "Healthcare"}


class FakeGraph:
    def __init__(self, result: dict) -> None:
        self._result = result
        self.invocations: list[dict] = []

    def invoke(self, state: dict) -> dict:
        self.invocations.append(state)
        return self._result


def _make_scored_chunk(chunk_id: str, text: str, doc_name: str = "policy.pdf", page: int = 1) -> ScoredChunk:
    chunk = Chunk(chunk_id=chunk_id, doc_name=doc_name, chunk_index=0, chunk_text=text, page_number=page)
    return ScoredChunk(chunk=chunk, score=1.0, retrieval_method="hybrid")


def _make_test_case(question: str = "q", category: str = "HR") -> TestCase:
    return TestCase(
        id="t1",
        category=category,
        question=question,
        ground_truth_answer="ground truth",
        expected_sources=[{"doc_name": "policy.pdf", "page_number": 1}],
    )


# ---- test_set ----


def test_load_test_set_has_minimum_coverage() -> None:
    cases = load_test_set()

    assert len(cases) >= 10
    categories = {c.category for c in cases}
    assert categories <= VALID_CATEGORIES
    assert VALID_CATEGORIES <= categories  # all four categories represented
    for case in cases:
        assert case.question.strip()
        assert case.ground_truth_answer.strip()
        assert len(case.expected_sources) >= 1


# ---- evaluator ----


def test_run_pipeline_collects_expected_fields() -> None:
    chunk = _make_scored_chunk("c1", "20 days of annual leave.", doc_name="leave_policy.pdf", page=1)
    fake_result = {
        "generated_answer": "20 days per year.",
        "graded_chunks": [chunk],
        "citations": [Citation(doc_name="leave_policy.pdf", page_number=1)],
    }
    graph = FakeGraph(fake_result)
    case = _make_test_case(question="How many leave days?", category="HR")

    results = run_pipeline([case], graph)

    assert len(results) == 1
    result = results[0]
    assert result.question == "How many leave days?"
    assert result.category == "HR"
    assert result.generated_answer == "20 days per year."
    assert result.ground_truth == "ground truth"
    assert result.retrieved_contexts == ["20 days of annual leave."]
    assert result.citations == [{"doc_name": "leave_policy.pdf", "page_number": 1}]
    assert result.expected_sources == [{"doc_name": "policy.pdf", "page_number": 1}]
    assert graph.invocations[0]["original_query"] == "How many leave days?"


def test_run_pipeline_falls_back_to_retrieved_chunks_when_none_graded() -> None:
    chunk = _make_scored_chunk("c1", "some retrieved but ungraded text")
    fake_result = {"generated_answer": "answer", "retrieved_chunks": [chunk], "citations": []}
    graph = FakeGraph(fake_result)

    results = run_pipeline([_make_test_case()], graph)

    assert results[0].retrieved_contexts == ["some retrieved but ungraded text"]


def test_score_results_applies_injected_scorer_in_order() -> None:
    results = [
        EvalResult(question="q1", category="HR", generated_answer="a1", ground_truth="g1",
                   retrieved_contexts=[], citations=[], expected_sources=[]),
        EvalResult(question="q2", category="Travel", generated_answer="a2", ground_truth="g2",
                   retrieved_contexts=[], citations=[], expected_sources=[]),
    ]

    def fake_scorer(rs: list[EvalResult]) -> list[dict[str, float]]:
        return [{"faithfulness": 0.9}, {"faithfulness": 0.4}]

    scored = score_results(results, scorer=fake_scorer)

    assert scored[0].scores == {"faithfulness": 0.9}
    assert scored[1].scores == {"faithfulness": 0.4}


def test_run_evaluation_end_to_end_with_fakes() -> None:
    chunk = _make_scored_chunk("c1", "context text")
    graph = FakeGraph({"generated_answer": "answer", "graded_chunks": [chunk], "citations": []})
    cases = [_make_test_case("q1"), _make_test_case("q2")]

    def fake_scorer(rs: list[EvalResult]) -> list[dict[str, float]]:
        return [
            {"faithfulness": 1.0, "answer_relevancy": 1.0, "context_precision": 1.0, "context_recall": 1.0}
            for _ in rs
        ]

    results = run_evaluation(test_cases=cases, graph=graph, scorer=fake_scorer)

    assert len(results) == 2
    assert all(r.scores["faithfulness"] == 1.0 for r in results)


# ---- reporter ----


def _scored_result(question: str, category: str, faithfulness: float) -> EvalResult:
    return EvalResult(
        question=question,
        category=category,
        generated_answer="a",
        ground_truth="g",
        retrieved_contexts=["c"],
        citations=[],
        expected_sources=[],
        scores={
            "faithfulness": faithfulness,
            "answer_relevancy": 0.9,
            "context_precision": 0.9,
            "context_recall": 0.9,
        },
    )


def test_report_flags_low_scoring_questions() -> None:
    results = [
        _scored_result("good question", "HR", faithfulness=0.95),
        _scored_result("bad question", "Travel", faithfulness=0.2),
    ]

    report = build_markdown_report(results, flag_threshold=0.7)

    assert "Flagged for Manual Review (1)" in report
    assert "bad question" in report
    good_section_start = report.index("Per-Question Detail")
    assert "good question" in report[good_section_start:]
    # good question should not appear in the flagged table
    flagged_section = report[report.index("Flagged for Manual Review"):report.index("Per-Question Detail")]
    assert "good question" not in flagged_section


def test_report_shows_no_flags_when_all_pass() -> None:
    results = [_scored_result("q1", "HR", faithfulness=0.9), _scored_result("q2", "Travel", faithfulness=0.85)]

    report = build_markdown_report(results, flag_threshold=0.5)

    assert "Flagged for Manual Review (0)" in report
    assert "None — all questions scored at or above the threshold." in report


def test_report_computes_correct_averages() -> None:
    results = [_scored_result("q1", "HR", faithfulness=1.0), _scored_result("q2", "HR", faithfulness=0.0)]

    report = build_markdown_report(results, flag_threshold=0.5)

    assert "| faithfulness | 0.500 |" in report
