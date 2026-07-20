# Design Decisions

This is a running log of the non-obvious choices made while building this
platform and why, in roughly the order they came up. Where a choice was a
deliberate trade-off (not just "the obvious thing"), that's called out
explicitly — these are the places a reviewer is most likely to disagree, so
they're worth being able to defend or revisit.

## LLM client: custom Protocol, not a LangChain chat model

`app/core/llm_client.py` defines a small `LLMClient` Protocol
(`generate_structured`, `stream_text`) instead of using LangChain's
`ChatAnthropic`. Structured output goes through Anthropic's forced tool-use
(`tool_choice={"type": "tool", ...}`) rather than LangChain's output parsers.

**Why:** every agent node needs a *validated pydantic model* back, not free
text — tool-use forcing gets that directly from the API instead of
parse-and-retry. The Protocol (not a concrete class) is also what makes every
node trivially testable with a `FakeLLMClient` that just returns queued
canned responses — no LangChain test harness needed, no network calls in the
unit test suite at all.

**Trade-off:** the compiled LangGraph graph isn't a "real" LangChain runnable
in the sense of getting automatic per-node tracing from a `CallbackHandler`.
That's why `app/observability/tracing.py::instrument_node` exists as a manual
wrapper — see the Observability section below.

## LangGraph for orchestration, not a hand-rolled state machine

The agent pipeline (`app/agents/graph.py`) is a `langgraph.graph.StateGraph`
with conditional edges for the grader's rewrite-retry loop and the
validator's regenerate loop, both hard-capped via `Settings.max_grader_retries`
/ `max_validation_retries` to prevent infinite loops.

**Why:** the retry loops are the whole reason this isn't a linear pipeline.
LangGraph's conditional edges express "grade, and if bad, rewrite-and-retry
up to N times" far more legibly than nested while-loops inside one big
function, and it's the standard tool for this shape of problem.

## Prompt versioning: YAML templates + a registry, not inline strings

`app/prompts/templates/*.yaml` hold `system_prompt`, `user_prompt_template`
(Jinja2), `version`, and few-shot `examples`; `PromptRegistry` loads them
once and serves them by name. Every node logs which prompt version fired
(`log_prompt_used`), and that gets attached to the Langfuse span for the node.

**Why:** prompts change far more often than code during iteration, and a
non-engineer (or a quick diff review) should be able to see what changed in a
prompt without reading Python. Versioning them means a regression in answer
quality can be correlated to *which* prompt version was live for a given
trace.

## Hybrid retrieval: adaptive alpha, not fixed RRF

Originally dense + sparse were merged with reciprocal rank fusion at a fixed
weight. That was replaced with min-max score normalization + a linear blend
(`score = alpha * dense + (1-alpha) * sparse`), where `alpha` is picked per
query by a cheap heuristic (`classify_query_alpha`) — acronyms and short
keyword-y queries lean sparse/BM25, natural-language questions lean dense.

**Why:** RRF ignores how *confident* each ranker was, just the rank order. A
query like "FMLA eligibility" is exactly what BM25 is good at (exact term
match on an acronym that embeddings tend to blur); "what happens if I need
extended leave" is exactly what dense retrieval is good at (paraphrase
matching). A fixed blend under-serves one side or the other depending on
query style.

**Trade-off:** the classifier is a heuristic (regex + stopword ratio), not a
learned or LLM-based classifier — deliberately, since it runs on every query
and needs to stay near-zero latency. It's logged with its reasoning
(`hybrid_search: alpha=... reason=...`) specifically so a wrong call is easy
to spot and tune.

## Contextual retrieval (Anthropic's technique), applied to both indexes

`app/ingestion/contextualizer.py` prepends an LLM-generated situating
sentence to each chunk before embedding (`contextualized_text`), using a
**separate, cheaper model** (`contextualizer_model`, defaults to Haiku) from
the main agents. `BM25Index.build()` also tokenizes `contextualized_text`
when present, not just the embedding path.

**Why:** a chunk read in isolation ("Employees must submit within 14 days...")
loses which policy/section it's from, which both hurts embedding quality and
starves BM25 of terms (like an acronym or document title) that only appear
elsewhere in the source document. Contextualizing both indexes — not just
embeddings — is what Anthropic's technique actually specifies; doing only the
embedding side would have been an easier but incomplete implementation.

**Trade-off:** one extra LLM call per chunk at ingestion time. Mitigated by
using a small/cheap model, gated behind `contextualize_chunks_enabled` for
fast local iteration, and by failing open (falls back to raw `chunk_text` on
any error, never blocks ingestion).

## MMR as a second selection stage, not folded into the cross-encoder score

The cross-encoder scores a wider candidate pool (`mmr_candidate_pool_size`)
than `top_n`; MMR then picks the final `top_n` from that pool, trading
relevance against redundancy with chunks already selected
(`diversity_lambda`, default 0.3).

**Why:** a cross-encoder alone tends to return several near-duplicate chunks
from the same section when the top match is very strong, crowding out
coverage of a multi-part answer. MMR is a deliberately separate stage (not a
single combined score) so each concern — "is this relevant" vs. "have I
already got something like this" — stays independently tunable and testable.

## LLM-judge re-rank: gated, not always-on

`llm_rerank()` exists but only runs when `enable_llm_rerank` is true **and**
the cross-encoder+MMR scores for the selected pool are ambiguous
(`_is_ambiguous`, scores within `llm_rerank_ambiguity_margin`).

**Why:** an LLM call per query for re-ranking is real latency and cost for a
step that, most of the time, the cross-encoder already gets right. Gating on
ambiguity spends that cost only where it can plausibly change the outcome.

## RBAC enforced at the retrieval layer, not the API layer

A user's `allowed_categories` (derived from their JWT roles via
`app/core/users.py::get_allowed_categories`) is threaded through
`GraphState` into `retrieve()` as a **mandatory** `doc_category_in` filter —
applied on both the Chroma `where` clause (dense) and a BM25 post-filter
(sparse), and it's `AND`-ed with any explicit category filter a caller
passes, so a request can't widen access by asking for a category outside the
user's grant.

**Why:** filtering the *answer* (or the UI) after an unrestricted retrieval
would mean compliance-only content still gets embedded in a prompt sent to
the LLM and potentially cited or paraphrased around the filter. Enforcing it
at retrieval means an `employee` role's query literally never gets
Compliance-category chunks back from Chroma or BM25 — there's nothing to
leak downstream. An empty `allowed_categories` list is a deliberate "zero
categories granted" (deny-by-default for unrecognized roles), not treated as
"no filter" — see the `is not None` check in `_build_where`, which is easy to
get backwards with a truthiness check on an empty list.

## Streaming drops the validator retry loop

`stream_graph()` runs router → retriever → grader (with its full rewrite
loop) synchronously, then streams the generator's tokens, then runs citation
extraction and the validator **once**, non-looping — unlike the non-streaming
graph, a failed faithfulness check does not regenerate.

**Why:** tokens already sent over SSE can't be un-sent. Looping the validator
in streaming mode would mean either buffering the whole answer before
sending anything (defeating the purpose of streaming) or occasionally
streaming an answer and then silently replacing it, which is worse UX than
just accepting the trade-off. `validation_result` is still included in the
final `done` event so a caller can choose to surface a warning.

This also required a **separate prompt template** (`generator_stream.yaml`)
asking for plain prose — reusing the tool-use-oriented `generator` template
would have leaked its JSON-shaped few-shot examples into a plain-text
completion and confused the model into imitating them.

## Session memory: rolling window + LLM-summarized overflow

`SessionStore` keeps a hard-capped rolling window of recent turns;
`history_summarizer.py` separately condenses older turns into a running
summary once the window exceeds `history_summary_turn_limit`, keeping only
`history_recent_turns_kept` verbatim after that.

**Why:** unbounded history either blows the prompt budget or silently drops
old context. Summarizing (vs. just dropping) preserves facts a later
follow-up might need ("what about the thing we discussed three turns ago")
without keeping every verbatim turn.

## Auth: local JWT + seeded demo users, not a live IdP integration

`app/core/security.py` issues and verifies its own HS256 JWTs against a
fixed set of seeded users (`app/core/users.py`) rather than delegating to
Okta/Azure AD.

**Why:** the case study asks for a small set of demo users mapped to
specific `doc_category` roles — that's inherently a local-seed setup; a real
IdP wouldn't have per-app user records to seed in the first place. The
IdP path is documented (not implemented) directly in `security.py`'s module
docstring: swap `verify_token`'s local decode for JWKS-based verification
against the IdP's public keys, and map IdP group/role claims onto the same
`ROLE_ALLOWED_CATEGORIES` table — `/auth/login` and `/refresh` would stop
existing as local endpoints entirely, since the client would talk to the IdP
directly.

## Evaluation: RAGAS judged by Claude + local embeddings, not OpenAI

`app/evaluation/evaluator.py` wires RAGAS's `faithfulness` /
`answer_relevancy` / `context_precision` / `context_recall` metrics to run
against **our own** Anthropic model (via `langchain_anthropic.ChatAnthropic`)
and the same `sentence-transformers` embedding model already used for
retrieval, instead of RAGAS's OpenAI-based default judge.

**Why:** RAGAS assumes OpenAI unless told otherwise; defaulting to it would
mean silently requiring a second LLM provider's API key that nothing else in
this project uses. The scoring function itself is injectable
(`score_results(results, scorer=...)`) specifically so tests never need a
real judge-LLM call at all.
