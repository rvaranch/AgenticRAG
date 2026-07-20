# API Documentation

Interactive docs (Swagger UI) are also served at `/docs` on a running instance.
This file is the same contract, plus the auth/RBAC and error-handling notes
that aren't obvious from the schema alone.

Base URL: `http://localhost:8000` (local/Docker default).

## Authentication

Every endpoint except `/health`, `/auth/login`, and `/auth/refresh` requires:

```
Authorization: Bearer <access_token>
```

Get a token from `POST /auth/login`. Access tokens expire after
`JWT_ACCESS_TOKEN_EXPIRE_MINUTES` (default 30); use `POST /auth/refresh` with
the refresh token (default 7-day expiry) to get a new pair without logging in
again.

### `POST /auth/login`

Form-encoded (`application/x-www-form-urlencoded`), not JSON — this follows
FastAPI's standard `OAuth2PasswordRequestForm` shape so the Swagger UI's
"Authorize" button works out of the box.

Request fields: `username`, `password`.

```bash
curl -X POST http://localhost:8000/auth/login \
  -d "username=hbob&password=hradmin-pass"
```

Response `200`:
```json
{"access_token": "...", "refresh_token": "...", "token_type": "bearer"}
```

`401` if the username/password don't match a seeded demo user (see
[Demo users & roles](#demo-users--roles) below).

### `POST /auth/refresh`

Request (JSON): `{"refresh_token": "..."}`

Response `200`: same `TokenResponse` shape as login (new access + refresh pair).

`401` if the token is invalid, expired, or is an access token instead of a
refresh token (tokens are typed — `verify_token(..., expected_type="refresh")`
rejects the wrong kind even if otherwise valid).

## Demo users & roles

| Username | Password | Role | `doc_category` access |
| --- | --- | --- | --- |
| `alice` | `employee-pass` | `employee` | `HR`, `Travel` |
| `hbob` | `hradmin-pass` | `hr_admin` | `HR`, `Compliance`, `Travel`, `Healthcare` |
| `carla` | `compliance-pass` | `compliance_officer` | `HR`, `Compliance`, `Travel`, `Healthcare` |

A role not in this table (or an unrecognized one) gets **zero** categories —
deny by default, not allow by default (`app/core/users.py::get_allowed_categories`).

This access list is enforced as a mandatory filter inside `retrieve()`, not
just checked before returning a response — see
[Design Decisions](design-decisions.md#rbac-enforced-at-the-retrieval-layer-not-the-api-layer).

## Documents

### `POST /documents/ingest`

**Requires the `hr_admin` role** (`403` for any other role).

`multipart/form-data`:
- `files`: one or more PDF files
- `doc_category`: string (e.g. `"HR"`, `"Compliance"`, `"Travel"`, `"Healthcare"`)
- `effective_date`: optional string (e.g. `"2026-01-01"`)

```bash
curl -X POST http://localhost:8000/documents/ingest \
  -H "Authorization: Bearer $TOKEN" \
  -F "files=@leave_policy.pdf" \
  -F "doc_category=HR" \
  -F "effective_date=2026-01-01"
```

Response `201`:
```json
{
  "num_documents": 1,
  "num_chunks": 4,
  "avg_chunk_size": 812.5,
  "documents": [{"doc_name": "leave_policy.pdf", "num_pages": 2, "num_chunks": 4}]
}
```

Runs load → chunk → contextualize (unless `CONTEXTUALIZE_CHUNKS_ENABLED=false`)
→ embed into Chroma → index into BM25, synchronously in the request.

`400` if: no files given, a file isn't named `*.pdf`, a file is empty, or a
file fails to parse as a PDF (message includes the filename and parser
error). `403` if the caller isn't `hr_admin`.

### `GET /documents`

Any authenticated user. Lists ingested documents grouped by name (not
filtered by the caller's `allowed_categories` — see note below).

Response `200`:
```json
[{"doc_name": "leave_policy.pdf", "doc_category": "HR", "chunk_count": 4, "ingestion_timestamp": "2026-01-01T00:00:00+00:00"}]
```

> Note: this listing is intentionally **not** RBAC-filtered — the task scope
> for role restrictions was specifically the retrieval/chat path and the
> ingest/delete management endpoints, not the document registry. An
> `employee` can see that a Compliance document exists here even though they
> can't retrieve its contents through `/chat`.

### `DELETE /documents/{doc_name}`

**Requires the `hr_admin` role** (`403` for any other role).

Removes all chunks for `doc_name` from both Chroma and the BM25 index.

Response `200`: `{"doc_name": "...", "chunks_removed": 4}`

`404` if no chunks matching `doc_name` exist in either index.

## Chat

### `POST /chat`

Any authenticated user. Runs the full agent pipeline
(route → retrieve → grade → generate → validate).

Request (JSON):
```json
{
  "session_id": "optional-existing-session-id",
  "query": "How many days of annual leave am I entitled to?",
  "doc_category": "optional trace-tagging hint, does not filter retrieval",
  "stream": false
}
```

`query` must not be blank/whitespace-only (`422` otherwise). `session_id` is
generated if omitted — capture it from the response to continue the
conversation (follow-ups like "what about contractors?" are resolved against
session history).

**Non-streaming** response `200`:
```json
{
  "answer": "You get 20 days of annual leave per year.",
  "citations": [{"doc_name": "leave_policy.pdf", "page_number": 1}],
  "session_id": "...",
  "turn_id": "..."
}
```

**Streaming** (`"stream": true`): response is `text/event-stream` (SSE).
Router/retriever/grader still run to completion first (they need full
outputs to make routing/retry decisions); the generator's answer streams
token-by-token, then exactly one `done` event carries the complete answer,
citations, and IDs (citations depend on the full text, so they can't be
known mid-stream). See
[Design Decisions](design-decisions.md#streaming-drops-the-validator-retry-loop)
for the one behavioral difference from non-streaming: no regenerate-on-failed-validation loop.

```
event: token
data: {"text": "You get "}

event: token
data: {"text": "20 days per year."}

event: done
data: {"answer": "You get 20 days per year.", "citations": [...], "session_id": "...", "turn_id": "..."}
```

An `event: error` with `{"detail": "..."}` replaces `done` if the pipeline
raises mid-stream.

`502` (non-streaming only) if the agent pipeline itself raises. RBAC denial
does not surface as an HTTP error — a category-restricted user simply gets
back whatever the generator says given zero retrieved chunks for that topic
(typically an "I don't have information on that" style answer), same as any
other no-results case. See `scripts/test_rbac.py` for what this looks like
end-to-end.

### `GET /chat/{session_id}/history`

Any authenticated user (not restricted to the session's original caller —
there is no per-session ownership check in this scope).

Response `200`:
```json
{
  "session_id": "...",
  "summary": "condensed summary of older turns, or null",
  "turns": [{"turn_id": "...", "query": "...", "answer": "...", "citations": [...], "timestamp": "..."}]
}
```

`404` if the session has no turns and no summary (i.e., doesn't exist / has expired from the store).

## Feedback

### `POST /feedback`

Any authenticated user.

Request (JSON):
```json
{"session_id": "...", "turn_id": "...", "rating": 4, "comment": "optional text"}
```

`rating` must be an integer 1–5 (`422` otherwise).

Response `201`: `{"feedback_id": "...", "session_id": "...", "turn_id": "..."}`

`404` if `session_id` isn't known to the session store. Note: only the
*session's* existence is checked, not that `turn_id` specifically still
exists — turns older than the rolling window may have already been
summarized away (see `history_summarizer.py`), so a valid `turn_id` from
earlier in a long conversation can legitimately no longer be individually
retrievable.

## Health

### `GET /health`

No auth required. `{"status": "ok", "environment": "development"}`.

## Error format

All error responses are JSON: `{"detail": "human-readable message"}`
(FastAPI/Starlette's standard shape). Status codes used across the API:

| Code | Meaning here |
| --- | --- |
| 400 | Malformed request body/file (bad PDF, empty file, wrong file type) |
| 401 | Missing/invalid/expired bearer token, or bad login credentials |
| 403 | Valid token, but the role doesn't permit this action (`require_role`) |
| 404 | Referenced resource (document, session) doesn't exist |
| 422 | Request body fails pydantic validation (blank query, out-of-range rating) |
| 502 | The agent pipeline itself raised (non-streaming `/chat` only) |
| 500 | Anything unhandled — caught by a global exception handler in `app/main.py` that always returns `{"detail": "Internal server error"}` rather than leaking a traceback |
