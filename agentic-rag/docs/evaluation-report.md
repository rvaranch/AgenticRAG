# Evaluation Report

## Status

**No live evaluation run has been executed against a real Anthropic API key
and a populated document index as of this writing.** The harness below is
built, unit-tested (with fake LLM/graph responses — no real API calls in the
test suite), and ready to run; it has not yet been run end-to-end because
doing so requires live API access and an ingested document corpus that don't
exist in this environment. This document describes the methodology and how
to produce a real report — it does not report fabricated numbers.

To generate an actual report:

```bash
# 1. Ingest documents matching the test set's expected_sources (see below) —
#    or point the test set at whatever corpus you've actually loaded.
python scripts/index_chunks.py <folder> <Category>

# 2. Run the harness (needs ANTHROPIC_API_KEY set)
python scripts/run_eval.py
```

This writes a timestamped markdown report to `data/eval_reports/{timestamp}.md`
in the exact format described under [Report format](#report-format) below.

## Methodology

`app/evaluation/evaluator.py::run_evaluation` does three things, kept as
separate, independently-testable steps:

1. **`run_pipeline`** — runs each test question through the full agent graph
   (`get_default_graph().invoke(...)`), collecting the generated answer, the
   retrieved contexts (chunk text from `graded_chunks`, falling back to
   `retrieved_chunks` if grading produced nothing), and citations.
2. **`score_results`** — scores each `(question, answer, contexts, ground_truth)`
   tuple with RAGAS. The scoring function is injectable
   (`scorer: Callable[[list[EvalResult]], list[dict[str, float]]]`)
   specifically so this step never needs a real judge-LLM call in tests.
3. **`build_markdown_report`** (`app/evaluation/reporter.py`) — aggregates
   per-question scores into overall averages and flags any question scoring
   below `EVAL_FLAG_THRESHOLD` (default 0.7) on *any* metric for manual review.

### Metrics (RAGAS)

| Metric | What it measures |
| --- | --- |
| `faithfulness` | Does the generated answer's claims logically follow from the retrieved contexts (i.e., is it hallucinating)? |
| `answer_relevancy` | Does the answer actually address the question asked? |
| `context_precision` | Of the retrieved contexts, how many were actually relevant/useful? |
| `context_recall` | Did retrieval surface the contexts actually needed to answer, per the ground truth? |

### Judge model

RAGAS defaults to an OpenAI judge model, which this project doesn't otherwise
use anywhere. `_default_ragas_scorer` instead wires RAGAS to:
- **LLM judge**: our own Anthropic model (`langchain_anthropic.ChatAnthropic`,
  same `ANTHROPIC_MODEL` as the main agents), via `ragas.llms.LangchainLLMWrapper`.
- **Embeddings**: the same `sentence-transformers` model already used for
  retrieval (`EMBEDDING_MODEL_NAME`), via `ragas.embeddings.LangchainEmbeddingsWrapper`.

This keeps the whole stack on one LLM provider and avoids requiring a second
API key just to run evaluation.

## Test set

`app/evaluation/fixtures/qa_test_set.json` — 16 hand-written question/answer
pairs, 4 per category across all four `doc_category` values used elsewhere in
this project:

| Category | Count | Example question |
| --- | --- | --- |
| HR | 4 | "What is the annual leave entitlement for employees?" |
| Compliance | 4 | "How should an employee report a compliance violation?" |
| Travel | 4 | "Do I need pre-approval for international travel?" |
| Healthcare | 4 | "What health insurance plans are offered to employees?" |

Each entry (`app/evaluation/test_set.py::TestCase`) has: `id`, `category`,
`question`, `ground_truth_answer`, and `expected_sources` (a list of
`{doc_name, page_number}` the answer is expected to come from).

**Important caveat:** the `ground_truth_answer` / `expected_sources` values
were written to match the *style* of documents used in this project's smoke
tests (e.g. `leave_policy.pdf`, `whistleblower_policy.pdf`,
`travel_policy.pdf`, `healthcare_policy.pdf`) — plausible policy content, not
verified against a specific real corpus. Before trusting a real run's
`context_recall`/`context_precision` numbers, either ingest documents that
actually match these `expected_sources`, or edit the fixture to match
whatever corpus you're really evaluating against.

## Report format

`build_markdown_report(results, flag_threshold)` produces:

1. **Header** — generated timestamp, question count, flag threshold, count flagged.
2. **Overall Averages** — one row per metric, averaged across all questions.
3. **Flagged for Manual Review** — a table of every question scoring below
   `flag_threshold` on at least one metric, with its per-metric scores, so a
   reviewer can jump straight to the worst cases instead of reading all 16.
4. **Per-Question Detail** — every question with its category and all four
   scores, for full traceability.

## Optional: logging eval runs to Langfuse

`app/observability/tracing.py::log_eval_run_to_langfuse` will additionally
log each question as a Langfuse trace with its scores attached (via
`client.score(...)`), and best-effort link it into a named dataset run, if
the installed Langfuse SDK exposes those APIs (`create_dataset`,
`create_dataset_item`, `score`). This is deliberately optional and
best-effort — wrapped in broad exception handling — since the markdown report
is the source of truth regardless of whether Langfuse is configured or its
SDK version supports dataset runs. `scripts/run_eval.py` calls this
automatically after writing the report and prints whether it succeeded.
