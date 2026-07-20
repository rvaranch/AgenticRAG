# Agentic RAG Document Search Platform

An agentic RAG system over internal policy documents (HR, Compliance, Travel, Healthcare):
PDF ingestion (with contextual chunk embedding), hybrid (dense + BM25) retrieval with
cross-encoder reranking + MMR diversity selection, a LangGraph agent pipeline (route →
retrieve → grade → generate → validate, with retry loops and streaming support), session
memory, versioned prompts, Langfuse tracing, a RAGAS evaluation harness, and JWT-based
auth with role-based access control on retrieval — fronted by a FastAPI service.

Full docs (architecture, design decisions, deployment, API reference, evaluation
report) are in [`docs/`](docs/README.md).

## Layout

- `app/api/` — FastAPI routers (auth, documents, chat, feedback), auth dependencies
- `app/agents/` — LangGraph agent nodes and graph wiring (including the streaming graph)
- `app/ingestion/` — PDF parsing, chunking, contextualization, metadata enrichment
- `app/retrieval/` — hybrid search (Chroma + BM25), reranking, MMR, LLM-judge re-rank
- `app/memory/` — session/conversation state, feedback storage
- `app/prompts/` — versioned YAML prompt templates
- `app/evaluation/` — RAGAS harness, labeled test set, report generation
- `app/observability/` — Langfuse tracing
- `app/core/` — config, settings, logging, LLM client, JWT auth, demo user directory
- `app/main.py` — FastAPI app entrypoint

## Quick Start (Docker)

Brings up the API, Redis (session store), and a self-hosted Langfuse (Postgres + server).

```bash
cp .env.example .env
# then set ANTHROPIC_API_KEY in .env — required for /chat to work.
# LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are optional; tracing just
# stays disabled until you create a Langfuse project and set them.
# JWT_SECRET_KEY also has a dev-only placeholder default — override it
# with a real random secret for anything beyond local use.

docker compose up --build
```

Once it's up:
- API: http://localhost:8000 (docs at http://localhost:8000/docs)
- Langfuse UI: http://localhost:3000 (create an account on first visit, then a project, to get the keys above)

Every endpoint requires a bearer token (see **Auth & RBAC** below). Log in as the seeded
`hr_admin` demo user and capture the token:

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -d "username=hbob&password=hradmin-pass" | jq -r .access_token)
```

Ingest a document (`/documents/ingest` requires the `hr_admin` role):

```bash
curl -X POST http://localhost:8000/documents/ingest \
  -H "Authorization: Bearer $TOKEN" \
  -F "files=@./data/raw_pdfs/leave_policy.pdf" \
  -F "doc_category=HR" \
  -F "effective_date=2026-01-01"
```

Ask a question:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "How many days of annual leave am I entitled to?"}'
```

The response includes a `session_id` — pass it back on the next call for follow-up
questions (`"what about contractors?"`), and see the full exchange at
`GET /chat/{session_id}/history`.

For a token-by-token streamed answer instead, add `"stream": true` to the request body;
the response is Server-Sent Events (`event: token` per chunk, then one final `event: done`
with the complete answer, citations, and session/turn IDs). See `scripts/test_streaming.py`
for a client that consumes this and confirms it's actually streaming.

## Auth & RBAC

Auth is local JWT (access + refresh tokens) with a fixed set of seeded demo users —
see `app/core/users.py`. There's no real user database or IdP integration here; the code
comments in `app/core/security.py` note where an actual IdP (Okta, Azure AD via OIDC)
would plug in for a real deployment.

| Username | Password | Role | Allowed `doc_category` values |
| --- | --- | --- | --- |
| `alice` | `employee-pass` | `employee` | HR, Travel |
| `hbob` | `hradmin-pass` | `hr_admin` | HR, Compliance, Travel, Healthcare |
| `carla` | `compliance-pass` | `compliance_officer` | HR, Compliance, Travel, Healthcare |

- `POST /auth/login` (form-encoded `username`/`password`) → `{access_token, refresh_token}`
- `POST /auth/refresh` (JSON `{refresh_token}`) → a new token pair
- Every other endpoint requires `Authorization: Bearer <access_token>`
- `POST /documents/ingest` and `DELETE /documents/{doc_name}` additionally require the
  `hr_admin` role (403 otherwise)

RBAC is enforced in the retrieval layer itself, not just hidden in the UI: a user's
`allowed_categories` is threaded from their token into `retrieve()` as a mandatory
`doc_category` filter, so an `employee` querying about a Compliance-only policy gets no
Compliance chunks back — not "the right chunks that the client chooses not to show."
Run `python scripts/test_rbac.py` against a running server (with at least one
Compliance-category document ingested) to see this confirmed end-to-end for all three
demo roles.

## Local Dev (without Docker)

```bash
python3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

```bash
uvicorn app.main:app --reload
```

```bash
curl http://127.0.0.1:8000/health
```

Chroma runs embedded (writes to `CHROMA_PATH`, default `./data/vector_store`) — no
separate server needed. `USE_REDIS_SESSION_STORE` defaults to `false` so session memory
works in-process without Redis running; the Docker Compose stack turns it on.

## Test

```bash
pytest
```

## Scripts

- `scripts/ingest_cli.py` / `scripts/index_chunks.py` — ingest PDFs from the CLI (no server needed)
- `scripts/test_retrieval.py` — eyeball hybrid search + reranking stage-by-stage for sample queries
- `scripts/test_streaming.py` — hit the streaming `/chat` endpoint and confirm tokens arrive incrementally
- `scripts/test_rbac.py` — log in as each demo role and confirm category-based access is actually enforced
- `scripts/run_eval.py` — see **Evaluation** below

## Evaluation

```bash
python scripts/run_eval.py
```

Runs the labeled test set in `app/evaluation/fixtures/qa_test_set.json` through the full
pipeline, scores it with RAGAS (faithfulness, answer relevancy, context precision/recall),
and writes a markdown report to `data/eval_reports/{timestamp}.md`.

## Services

`docker-compose.yml` runs the app, Redis, and a self-hosted Langfuse (Postgres + server).
See the file for details — replace the placeholder Langfuse secrets before using this
outside local development.
