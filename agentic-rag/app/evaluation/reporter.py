from datetime import datetime, timezone

from app.core.config import settings
from app.evaluation.evaluator import RAGAS_METRIC_NAMES, EvalResult


def _average(results: list[EvalResult], metric: str) -> float:
    values = [r.scores[metric] for r in results if metric in r.scores]
    return sum(values) / len(values) if values else 0.0


def _is_flagged(result: EvalResult, threshold: float) -> bool:
    return any(result.scores.get(metric, 0.0) < threshold for metric in RAGAS_METRIC_NAMES)


def build_markdown_report(results: list[EvalResult], flag_threshold: float | None = None) -> str:
    threshold = flag_threshold if flag_threshold is not None else settings.eval_flag_threshold
    generated_at = datetime.now(timezone.utc).isoformat()
    flagged = [r for r in results if _is_flagged(r, threshold)]

    metric_header = " | ".join(RAGAS_METRIC_NAMES)
    metric_sep = " | ".join(["---"] * len(RAGAS_METRIC_NAMES))

    lines = [
        "# RAGAS Evaluation Report",
        "",
        f"- Generated: {generated_at}",
        f"- Questions evaluated: {len(results)}",
        f"- Flag threshold: {threshold}",
        f"- Flagged for review: {len(flagged)}",
        "",
        "## Overall Averages",
        "",
        f"| Metric | Average |",
        f"| --- | --- |",
    ]
    for metric in RAGAS_METRIC_NAMES:
        lines.append(f"| {metric} | {_average(results, metric):.3f} |")

    lines += ["", f"## Flagged for Manual Review ({len(flagged)})", ""]
    if flagged:
        lines.append(f"| Question | Category | {metric_header} |")
        lines.append(f"| --- | --- | {metric_sep} |")
        for r in flagged:
            score_cells = " | ".join(f"{r.scores.get(m, 0.0):.3f}" for m in RAGAS_METRIC_NAMES)
            lines.append(f"| {r.question} | {r.category} | {score_cells} |")
    else:
        lines.append("None — all questions scored at or above the threshold.")

    lines += [
        "",
        "## Per-Question Detail",
        "",
        f"| # | Category | Question | {metric_header} |",
        f"| --- | --- | --- | {metric_sep} |",
    ]
    for index, r in enumerate(results, start=1):
        score_cells = " | ".join(f"{r.scores.get(m, 0.0):.3f}" for m in RAGAS_METRIC_NAMES)
        question = r.question.replace("|", "\\|")
        lines.append(f"| {index} | {r.category} | {question} | {score_cells} |")

    return "\n".join(lines) + "\n"
