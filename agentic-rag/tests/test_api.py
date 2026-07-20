import fitz
import pytest
from fastapi.testclient import TestClient

from app.agents.schemas import Citation
from app.api.dependencies import CurrentUser, get_current_user
from app.core.users import ALL_DOC_CATEGORIES
from app.main import app
from app.memory.feedback_store import get_default_feedback_store
from app.memory.session_store import InMemorySessionStore, get_default_session_store

client = TestClient(app)

ADMIN_USER = CurrentUser(user_id="hbob", roles=["hr_admin"], allowed_categories=list(ALL_DOC_CATEGORIES))
EMPLOYEE_USER = CurrentUser(user_id="alice", roles=["employee"], allowed_categories=["HR", "Travel"])


class FakeBM25:
    def __init__(self) -> None:
        self.chunks: list = []
        self.saved = False

    def build(self, chunks: list) -> None:
        self.chunks = list(chunks)

    def save(self) -> None:
        self.saved = True

    def remove_document(self, doc_name: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.doc_name != doc_name]
        return before - len(self.chunks)


class FakeGraph:
    def __init__(self, result: dict) -> None:
        self._result = result
        self.last_state: dict | None = None

    def invoke(self, state: dict) -> dict:
        self.last_state = state
        return self._result


def _make_pdf_bytes(heading: str, body: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), heading)
    page.insert_textbox(fitz.Rect(72, 100, 523, 770), body, fontsize=9)
    data = doc.write()
    doc.close()
    return data


@pytest.fixture(autouse=True)
def _authenticated_as_admin_by_default():
    # Every endpoint now requires auth; default to a full-access user so
    # existing tests (which predate RBAC) keep testing what they were built to
    # test. Tests that care about restricted access override this themselves.
    app.dependency_overrides[get_current_user] = lambda: ADMIN_USER
    yield
    app.dependency_overrides.pop(get_current_user, None)


@pytest.fixture
def fresh_session_store():
    store = InMemorySessionStore()
    app.dependency_overrides[get_default_session_store] = lambda: store
    yield store
    app.dependency_overrides.pop(get_default_session_store, None)


@pytest.fixture
def fresh_feedback_store():
    from app.memory.feedback_store import InMemoryFeedbackStore

    store = InMemoryFeedbackStore()
    app.dependency_overrides[get_default_feedback_store] = lambda: store
    yield store
    app.dependency_overrides.pop(get_default_feedback_store, None)


# ---- documents ----


def test_ingest_rejects_non_pdf_file() -> None:
    response = client.post(
        "/documents/ingest",
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
        data={"doc_category": "HR"},
    )
    assert response.status_code == 400


def test_ingest_rejects_empty_file() -> None:
    response = client.post(
        "/documents/ingest",
        files=[("files", ("empty.pdf", b"", "application/pdf"))],
        data={"doc_category": "HR"},
    )
    assert response.status_code == 400


def test_ingest_rejects_corrupt_pdf() -> None:
    response = client.post(
        "/documents/ingest",
        files=[("files", ("bad.pdf", b"not a real pdf", "application/pdf"))],
        data={"doc_category": "HR"},
    )
    assert response.status_code == 400


def test_ingest_success(monkeypatch) -> None:
    added_chunks: list = []
    fake_bm25 = FakeBM25()

    monkeypatch.setattr("app.api.documents.add_chunks", lambda chunks: added_chunks.extend(chunks))
    monkeypatch.setattr("app.api.documents.get_bm25_index", lambda: fake_bm25)
    monkeypatch.setattr("app.api.documents.contextualize_chunks", lambda chunks, full_text: chunks)

    pdf_bytes = _make_pdf_bytes("1. Annual Leave", "Employees get 20 days of annual leave. " * 20)

    response = client.post(
        "/documents/ingest",
        files=[("files", ("leave_policy.pdf", pdf_bytes, "application/pdf"))],
        data={"doc_category": "HR", "effective_date": "2026-01-01"},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["num_documents"] == 1
    assert body["num_chunks"] > 0
    assert body["documents"][0]["doc_name"] == "leave_policy.pdf"
    assert len(added_chunks) == body["num_chunks"]
    assert fake_bm25.saved is True


def test_ingest_forbidden_for_non_hr_admin() -> None:
    app.dependency_overrides[get_current_user] = lambda: EMPLOYEE_USER
    try:
        response = client.post(
            "/documents/ingest",
            files=[("files", ("leave_policy.pdf", b"%PDF-1.4 fake", "application/pdf"))],
            data={"doc_category": "HR"},
        )
        assert response.status_code == 403
    finally:
        app.dependency_overrides[get_current_user] = lambda: ADMIN_USER


def test_list_documents(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.api.documents.list_documents",
        lambda: [
            {
                "doc_name": "leave_policy.pdf",
                "doc_category": "HR",
                "chunk_count": 4,
                "ingestion_timestamp": "2026-01-01T00:00:00+00:00",
            }
        ],
    )

    response = client.get("/documents")

    assert response.status_code == 200
    body = response.json()
    assert body[0]["doc_name"] == "leave_policy.pdf"
    assert body[0]["chunk_count"] == 4


def test_delete_document_not_found(monkeypatch) -> None:
    monkeypatch.setattr("app.api.documents.delete_document", lambda doc_name: 0)
    monkeypatch.setattr("app.api.documents.get_bm25_index", lambda: FakeBM25())

    response = client.delete("/documents/nonexistent.pdf")

    assert response.status_code == 404


def test_delete_document_success(monkeypatch) -> None:
    monkeypatch.setattr("app.api.documents.delete_document", lambda doc_name: 3)
    monkeypatch.setattr("app.api.documents.get_bm25_index", lambda: FakeBM25())

    response = client.delete("/documents/leave_policy.pdf")

    assert response.status_code == 200
    assert response.json()["chunks_removed"] == 3


def test_delete_document_forbidden_for_non_hr_admin() -> None:
    app.dependency_overrides[get_current_user] = lambda: EMPLOYEE_USER
    try:
        response = client.delete("/documents/leave_policy.pdf")
        assert response.status_code == 403
    finally:
        app.dependency_overrides[get_current_user] = lambda: ADMIN_USER


# ---- chat ----


def test_chat_rejects_empty_query(fresh_session_store) -> None:
    response = client.post("/chat", json={"session_id": "s1", "query": "   "})
    assert response.status_code == 422


def test_chat_success(monkeypatch, fresh_session_store) -> None:
    fake_result = {
        "generated_answer": "You get 20 days of annual leave per year.",
        "citations": [Citation(doc_name="leave_policy.pdf", page_number=1)],
    }
    monkeypatch.setattr("app.api.chat.get_default_graph", lambda: FakeGraph(fake_result))

    response = client.post("/chat", json={"session_id": "s1", "query": "How many leave days?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "You get 20 days of annual leave per year."
    assert body["citations"][0]["doc_name"] == "leave_policy.pdf"
    assert body["session_id"] == "s1"
    assert body["turn_id"]

    stored_turns = fresh_session_store.get_turns("s1")
    assert len(stored_turns) == 1
    assert stored_turns[0].answer == "You get 20 days of annual leave per year."


def test_chat_seeds_allowed_categories_from_current_user(monkeypatch, fresh_session_store) -> None:
    fake_graph = FakeGraph({"generated_answer": "answer", "citations": []})
    monkeypatch.setattr("app.api.chat.get_default_graph", lambda: fake_graph)
    app.dependency_overrides[get_current_user] = lambda: EMPLOYEE_USER

    try:
        client.post("/chat", json={"session_id": "s1", "query": "q"})
    finally:
        app.dependency_overrides[get_current_user] = lambda: ADMIN_USER

    assert fake_graph.last_state["allowed_categories"] == ["HR", "Travel"]


async def _fake_stream_graph(initial_state):
    yield {"type": "token", "text": "Hello"}
    yield {"type": "token", "text": " world"}
    yield {
        "type": "done",
        "answer": "Hello world",
        "citations": [Citation(doc_name="doc.pdf", page_number=1)],
        "validation_result": None,
    }


def test_chat_stream_emits_sse_events(monkeypatch, fresh_session_store) -> None:
    monkeypatch.setattr("app.api.chat.stream_graph", _fake_stream_graph)

    with client.stream(
        "POST", "/chat", json={"session_id": "s1", "query": "How many leave days?", "stream": True}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())

    assert "event: token" in body
    assert '"text": "Hello"' in body
    assert '"text": " world"' in body
    assert "event: done" in body
    assert '"answer": "Hello world"' in body
    assert '"session_id": "s1"' in body

    stored_turns = fresh_session_store.get_turns("s1")
    assert len(stored_turns) == 1
    assert stored_turns[0].answer == "Hello world"


def test_chat_non_streaming_unaffected_by_stream_field_default(monkeypatch, fresh_session_store) -> None:
    # stream defaults to False: omitting it must behave exactly like before.
    fake_result = {"generated_answer": "answer", "citations": []}
    monkeypatch.setattr("app.api.chat.get_default_graph", lambda: FakeGraph(fake_result))

    response = client.post("/chat", json={"session_id": "s9", "query": "q"})

    assert response.status_code == 200
    assert response.json()["answer"] == "answer"


def test_chat_generates_session_id_when_absent(monkeypatch, fresh_session_store) -> None:
    fake_result = {"generated_answer": "answer", "citations": []}
    monkeypatch.setattr("app.api.chat.get_default_graph", lambda: FakeGraph(fake_result))

    response = client.post("/chat", json={"query": "How many leave days?"})

    assert response.status_code == 200
    assert response.json()["session_id"]


def test_chat_history_not_found(fresh_session_store) -> None:
    response = client.get("/chat/unknown-session/history")
    assert response.status_code == 404


def test_chat_history_success(monkeypatch, fresh_session_store) -> None:
    fake_result = {
        "generated_answer": "answer text",
        "citations": [Citation(doc_name="doc.pdf", page_number=2)],
    }
    monkeypatch.setattr("app.api.chat.get_default_graph", lambda: FakeGraph(fake_result))
    client.post("/chat", json={"session_id": "s2", "query": "some question"})

    response = client.get("/chat/s2/history")

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "s2"
    assert len(body["turns"]) == 1
    assert body["turns"][0]["answer"] == "answer text"


# ---- feedback ----


def test_feedback_session_not_found(fresh_session_store, fresh_feedback_store) -> None:
    response = client.post(
        "/feedback", json={"session_id": "unknown", "turn_id": "t1", "rating": 5}
    )
    assert response.status_code == 404


def test_feedback_success(monkeypatch, fresh_session_store, fresh_feedback_store) -> None:
    fake_result = {"generated_answer": "answer", "citations": []}
    monkeypatch.setattr("app.api.chat.get_default_graph", lambda: FakeGraph(fake_result))
    chat_response = client.post("/chat", json={"session_id": "s3", "query": "q"})
    turn_id = chat_response.json()["turn_id"]

    response = client.post(
        "/feedback",
        json={"session_id": "s3", "turn_id": turn_id, "rating": 4, "comment": "mostly helpful"},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["session_id"] == "s3"
    assert body["turn_id"] == turn_id
    assert fresh_feedback_store.list_feedback("s3")[0].rating == 4


def test_feedback_rejects_out_of_range_rating(fresh_session_store, fresh_feedback_store) -> None:
    response = client.post(
        "/feedback", json={"session_id": "s1", "turn_id": "t1", "rating": 9}
    )
    assert response.status_code == 422


# ---- auth ----


def test_unauthenticated_request_is_rejected() -> None:
    app.dependency_overrides.pop(get_current_user, None)
    try:
        response = client.get("/chat/some-session/history")
        assert response.status_code == 401
    finally:
        app.dependency_overrides[get_current_user] = lambda: ADMIN_USER


def test_login_success_and_use_of_real_token(fresh_session_store) -> None:
    app.dependency_overrides.pop(get_current_user, None)
    try:
        login_response = client.post(
            "/auth/login", data={"username": "hbob", "password": "hradmin-pass"}
        )
        assert login_response.status_code == 200
        tokens = login_response.json()
        assert tokens["token_type"] == "bearer"
        assert tokens["access_token"]
        assert tokens["refresh_token"]

        response = client.get(
            "/chat/unknown-session/history",
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
        )
        assert response.status_code == 404  # authenticated, just no such session
    finally:
        app.dependency_overrides[get_current_user] = lambda: ADMIN_USER


def test_login_rejects_wrong_password() -> None:
    response = client.post("/auth/login", data={"username": "hbob", "password": "wrong"})
    assert response.status_code == 401


def test_login_rejects_unknown_user() -> None:
    response = client.post("/auth/login", data={"username": "nobody", "password": "x"})
    assert response.status_code == 401


def test_refresh_issues_new_access_token() -> None:
    login_response = client.post("/auth/login", data={"username": "alice", "password": "employee-pass"})
    refresh_token = login_response.json()["refresh_token"]

    response = client.post("/auth/refresh", json={"refresh_token": refresh_token})

    assert response.status_code == 200
    body = response.json()
    assert body["access_token"]
    assert body["refresh_token"]


def test_refresh_rejects_an_access_token() -> None:
    login_response = client.post("/auth/login", data={"username": "alice", "password": "employee-pass"})
    access_token = login_response.json()["access_token"]

    response = client.post("/auth/refresh", json={"refresh_token": access_token})

    assert response.status_code == 401
