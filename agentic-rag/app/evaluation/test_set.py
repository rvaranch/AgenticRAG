import json
from pathlib import Path

from pydantic import BaseModel

_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "qa_test_set.json"


class ExpectedSource(BaseModel):
    doc_name: str
    page_number: int | None = None


class TestCase(BaseModel):
    id: str
    category: str
    question: str
    ground_truth_answer: str
    expected_sources: list[ExpectedSource]


def load_test_set(path: Path | None = None) -> list[TestCase]:
    target = path or _FIXTURE_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    return [TestCase(**item) for item in data]
