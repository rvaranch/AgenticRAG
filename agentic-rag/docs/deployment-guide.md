# Deployment Guide

## Prerequisites

- An Anthropic API key (`ANTHROPIC_API_KEY`) — required for `/chat` and ingestion
  contextualization to work at all.
- Docker + Docker Compose, for the containerized path (recommended).
- Python 3.11, for the non-Docker local dev path.

## Option A: Docker Compose (recommended)

This brings up four containers: the FastAPI app, Redis (session store),
Postgres (Langfuse's database), and Langfuse's server.

```bash
cp .env.example .env
```

Edit `.env` and set at minimum:

| Variable | Why it matters |
| --- | --- |
| `ANTHROPIC_API_KEY` | Required — every LLM call (routing, grading, generation, contextualization) goes through this |
| `JWT_SECRET_KEY` | Ships with a dev placeholder (`dev-secret-change-me`); **must** be a real random secret before this is reachable by anyone but you |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Optional — tracing silently stays disabled without them (see below to obtain them) |

Then:

```bash
docker compose up --build
```

- API: `http://localhost:8000` (interactive docs at `/docs`)
- Langfuse UI: `http://localhost:3000`

First-run note on Langfuse keys: they don't exist yet on a fresh stack. Visit
the Langfuse UI, create an account (self-hosted — nothing leaves your
machine), create a project, copy its public/secret keys into `.env`, and
restart the `app` service (`docker compose restart app`) to pick them up.
Until then, `/chat` and ingestion work fine — tracing is a no-op when the
keys are unset (`app/observability/tracing.py::get_langfuse_client`).

### What the compose file does and doesn't run

- **No standalone Chroma container.** `app/retrieval/vector_store.py` uses
  Chroma's embedded `PersistentClient`, which writes directly to
  `./data/vector_store` (bind-mounted into the app container) — there's no
  Chroma server process to run separately.
- **Redis is used for session memory only** once `USE_REDIS_SESSION_STORE=true`
  (the compose file sets this for the `app` service; local dev without Docker
  defaults to an in-process store instead, see below).
- **Langfuse is self-hosted**, specifically so this doesn't require a cloud
  account of any kind — see `docker-compose.yml`'s `langfuse` + `langfuse-db`
  services. Its `NEXTAUTH_SECRET` / `SALT` placeholders in the compose file
  must also be replaced with real random values outside local dev.

### Verifying it's up

```bash
curl http://localhost:8000/health
```

Then log in as a seeded demo user and exercise the API (see
[API Documentation](api-documentation.md) for the full request/response
shapes, and the README's Quick Start for copy-pasteable `curl` examples
including auth).

## Option B: Local dev without Docker

```bash
python3.11 -m venv .venv
.venv\Scripts\activate   # or `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
copy .env.example .env   # or `cp` on macOS/Linux
```

Set `ANTHROPIC_API_KEY` in `.env` at minimum, then:

```bash
uvicorn app.main:app --reload
```

Chroma runs embedded (no server needed); `USE_REDIS_SESSION_STORE` defaults
to `false`, so session memory works in-process without Redis running at all.
Langfuse tracing stays disabled unless you also stand up a Langfuse instance
and set its keys.

## Populating the index

Neither deployment path ships with any documents pre-ingested. Either:

- Use the API: `POST /documents/ingest` (multipart form: one or more PDF
  files, `doc_category`, optional `effective_date`) — requires the `hr_admin`
  role (see [API Documentation](api-documentation.md#post-documentsingest)).
- Use the CLI directly against local files, bypassing the API/auth entirely:
  `python scripts/index_chunks.py <folder> <Category>` (see
  `scripts/ingest_cli.py` / `scripts/index_chunks.py`).

## Configuration reference

All configuration is env-driven via `app/core/config.py` (`pydantic-settings`,
reads `.env`). `.env.example` documents every variable with its default.
Grouped by concern:

| Group | Key variables |
| --- | --- |
| App | `APP_NAME`, `ENVIRONMENT`, `LOG_LEVEL` |
| LLM | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, `ANTHROPIC_MAX_TOKENS` |
| Contextualization | `CONTEXTUALIZE_CHUNKS_ENABLED`, `CONTEXTUALIZER_MODEL`, `CONTEXTUALIZER_MAX_TOKENS` |
| Chunking | `CHUNK_SIZE`, `CHUNK_OVERLAP` |
| Vector store | `CHROMA_PATH`, `CHROMA_COLLECTION_NAME`, `BM25_INDEX_PATH` |
| Retrieval | `RETRIEVAL_TOP_K_DENSE`, `RETRIEVAL_TOP_K_SPARSE`, `RETRIEVAL_TOP_N`, `RETRIEVAL_DEFAULT_ALPHA`, `HYBRID_ALPHA_SPARSE_LEANING`, `HYBRID_ALPHA_DENSE_LEANING` |
| Reranking | `RERANKER_MODEL_NAME`, `DIVERSITY_LAMBDA`, `MMR_CANDIDATE_POOL_SIZE`, `ENABLE_LLM_RERANK`, `LLM_RERANK_AMBIGUITY_MARGIN` |
| Agent graph | `RELEVANCE_THRESHOLD`, `MAX_GRADER_RETRIES`, `MAX_VALIDATION_RETRIES` |
| Session memory | `REDIS_URL`, `USE_REDIS_SESSION_STORE`, `SESSION_MAX_TURNS`, `HISTORY_SUMMARY_TURN_LIMIT`, `HISTORY_RECENT_TURNS_KEPT` |
| Auth | `JWT_SECRET_KEY`, `JWT_ALGORITHM`, `JWT_ACCESS_TOKEN_EXPIRE_MINUTES`, `JWT_REFRESH_TOKEN_EXPIRE_DAYS` |
| Observability | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` |
| Evaluation | `EVAL_FLAG_THRESHOLD` |

## Production hardening checklist

This project is a case-study-scope deliverable, not a hardened production
service. Before running it anywhere beyond local/demo use:

- [ ] Replace `JWT_SECRET_KEY` with a real random secret (32+ bytes — the
      dev default is short enough that PyJWT itself warns about it).
- [ ] Replace the demo user directory (`app/core/users.py`) with a real user
      store or an actual IdP integration (Okta/Azure AD via OIDC) — see the
      module docstring in `app/core/security.py` for exactly what would
      change.
- [ ] Replace Langfuse's `NEXTAUTH_SECRET` / `SALT` placeholders in
      `docker-compose.yml`.
- [ ] Put the app behind TLS (it speaks plain HTTP itself).
- [ ] Reconsider `Settings.jwt_access_token_expire_minutes` (30 min default)
      and add refresh-token revocation if long-lived sessions matter — there
      is currently no token revocation/blocklist.
- [ ] Chroma's embedded `PersistentClient` and the BM25 pickle are
      single-process, single-writer stores — concurrent ingestion or
      horizontal scaling of the app would need a real Chroma server (or
      another vector store) and a shared BM25 backend instead.
- [ ] The in-process session/feedback store fallbacks are per-process — set
      `USE_REDIS_SESSION_STORE=true` (and run more than one app replica only
      once Redis, not the in-process default, is the session backend).
