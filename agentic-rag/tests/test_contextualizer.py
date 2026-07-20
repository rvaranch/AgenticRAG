from pydantic import BaseModel

from app.ingestion.contextualizer import contextualize_chunk, contextualize_chunks
from app.ingestion.models import Chunk


class FakeLLMClient:
    def __init__(self, sentence: str | None = None, raise_error: bool = False) -> None:
        self.sentence = sentence
        self.raise_error = raise_error
        self.calls: list[tuple[str, str]] = []

    def generate_structured(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]):
        self.calls.append((system_prompt, user_prompt))
        if self.raise_error:
            raise RuntimeError("boom")
        return response_model(context_sentence=self.sentence)


def test_contextualize_chunk_prepends_sentence() -> None:
    llm = FakeLLMClient(sentence="This chunk is from the Leave Policy, section on annual leave.")

    result = contextualize_chunk(llm, "Employees get 20 days.", "Annual Leave", "leave_policy.pdf", "full doc text")

    assert result.startswith("This chunk is from the Leave Policy, section on annual leave.")
    assert result.endswith("Employees get 20 days.")
    assert len(llm.calls) == 1


def test_contextualize_chunk_falls_back_to_raw_text_on_error() -> None:
    llm = FakeLLMClient(raise_error=True)

    result = contextualize_chunk(llm, "raw chunk text", None, "policy.pdf", "full doc text")

    assert result == "raw chunk text"


def test_contextualize_chunk_falls_back_when_sentence_is_blank() -> None:
    llm = FakeLLMClient(sentence="   ")

    result = contextualize_chunk(llm, "raw chunk text", None, "policy.pdf", "full doc text")

    assert result == "raw chunk text"


def test_contextualize_chunks_populates_field_and_preserves_original() -> None:
    llm = FakeLLMClient(sentence="Context sentence.")
    chunk = Chunk(chunk_id="c1", doc_name="policy.pdf", chunk_index=0, chunk_text="raw text")

    result = contextualize_chunks([chunk], "full document text", llm_client=llm)

    assert len(result) == 1
    assert result[0].chunk_text == "raw text"
    assert result[0].contextualized_text == "Context sentence.\n\nraw text"
    assert chunk.contextualized_text is None  # original untouched


def test_contextualize_chunks_empty_list() -> None:
    assert contextualize_chunks([], "doc text") == []
