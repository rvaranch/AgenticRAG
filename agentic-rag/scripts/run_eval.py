#!/usr/bin/env python
"""Run the RAGAS evaluation suite against the full agentic RAG pipeline and write a report."""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.evaluator import run_evaluation
from app.evaluation.reporter import build_markdown_report
from app.observability.tracing import log_eval_run_to_langfuse


def main() -> None:
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    results = run_evaluation()
    report = build_markdown_report(results)

    output_dir = Path("data/eval_reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{run_name}.md"
    output_path.write_text(report, encoding="utf-8")
    print(f"Wrote evaluation report to {output_path}")

    if log_eval_run_to_langfuse(results, run_name=run_name):
        print("Logged evaluation run to Langfuse.")


if __name__ == "__main__":
    main()
