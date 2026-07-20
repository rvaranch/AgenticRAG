# Architecture

## System overview

```mermaid
flowchart TB
    Client[Client]

    subgraph API["FastAPI (app/api/)"]
        Auth["/auth/login, /auth/refresh"]
        Docs["/documents/ingest, /documents, /documents/{name}"]
        Chat["/chat, /chat/{session_id}/history"]
        Feedback["/feedback"]
    end

    subgraph Core["app/core/"]
        Security["security.py — JWT issue/verify"]
        Users["users.py — demo users, role→category map"]
        LLMClient["llm_client.py — AnthropicLLMClient"]
        Config["config.py — Settings (env-driven)"]
    end

    subgraph Ingestion["app/ingestion/"]
        Loader["loader.py — PyMuPDF parsing"]
        Chunker["chunker.py — RecursiveCharacterTextSplitter"]
        Contextualizer["contextualizer.py — LLM situating sentence"]
        Metadata["metadata.py — category/date/timestamp enrichment"]
    end

    subgraph Retrieval["app/retrieval/"]
        VectorStore["vector_store.py — Chroma (embedded)"]
        BM25["bm25_index.py — rank_bm25"]
        Retriever["retriever.py — hybrid_search → rerank → MMR → (LLM-judge)"]
    end

    subgraph Agents["app/agents/ — LangGraph"]
        Router["router_agent"]
        RetrieverNode["retriever_agent"]
        Grader["grader_agent"]
        Generator["generator_agent"]
        Validator["validator_agent"]
    end

    subgraph Memory["app/memory/"]
        SessionStore["session_store.py — Redis or in-memory"]
        Summarizer["history_summarizer.py"]
        FeedbackStore["feedback_store.py"]
    end

    subgraph Cross["app/prompts/, app/observability/"]
        Prompts["PromptRegistry — versioned YAML templates"]
        Tracing["tracing.py — Langfuse spans"]
    end

    Client -->|Bearer token| API
    Auth --> Security
    Docs --> Ingestion
    Ingestion --> Retrieval
    Chat --> Agents
    Agents --> Retrieval
    Agents --> Memory
    Agents --> Prompts
    Agents --> Tracing
    Agents --> LLMClient
    Feedback --> FeedbackStore
    Docs -.->|require_role hr_admin| Security
    Chat -.->|allowed_categories| Retriever
```

## Request flow: `POST /chat`

```mermaid
sequenceDiagram
    participant C as Client
    participant API as chat.py
    participant G as LangGraph
    participant R as router_agent
    participant Re as retriever_agent
    participant Gr as grader_agent
    participant Ge as generator_agent
    participant V as validator_agent
    participant LF as Langfuse

    C->>API: POST /chat {query, session_id?}
    API->>API: get_current_user (JWT) → allowed_categories
    API->>LF: start_trace(session_id, doc_category)
    API->>G: graph.invoke(state incl. allowed_categories, trace)
    G->>R: resolve follow-up, decide in/out of scope, decompose
    alt out of scope
        R-->>G: sub_queries=[] + refusal answer
    else in scope
        R->>Re: sub_queries
        Re->>Re: retrieve() per sub_query (RBAC-filtered)
        Re->>Gr: retrieved_chunks
        Gr->>Gr: grade relevance
        alt relevance below threshold and retries left
            Gr->>R: rewrite query, loop back to retriever
        end
        Gr->>Ge: graded_chunks
        Ge->>Ge: generate answer + citations
        Ge->>V: generated_answer
        V->>V: faithfulness check
        alt fails and retries left
            V->>Ge: corrective note, regenerate
        end
    end
    G-->>API: final state
    API->>Memory: session_store.append_turn()
    API->>LF: end_trace(answer, turn_id)
    API-->>C: {answer, citations, session_id, turn_id}
```

`stream_graph()` (used when the client sends `"stream": true`) runs the same
router → retriever → grader loop synchronously, then streams the generator's
tokens over SSE and runs citation extraction + a single (non-looping)
validation pass after the stream ends — see [Design Decisions](design-decisions.md#streaming-drops-the-validator-retry-loop).

## Retrieval pipeline (`app/retrieval/retriever.py::retrieve`)

```mermaid
flowchart LR
    Q[query] --> Classify["classify_query_alpha()\nheuristic: acronym/keyword-density → alpha"]
    Classify --> Dense["query_dense()\nChroma, RBAC + category filter"]
    Classify --> Sparse["BM25Index.query()\nRBAC + category post-filter"]
    Dense --> Fuse["_weighted_fusion()\nmin-max normalize, alpha*dense + (1-alpha)*sparse"]
    Sparse --> Fuse
    Fuse --> CrossEncoder["rerank()\ncross-encoder scores full pool"]
    CrossEncoder --> MMR["mmr_select()\ndiversity_lambda trades relevance vs redundancy"]
    MMR --> Ambiguous{"_is_ambiguous()?\n(enable_llm_rerank AND scores close)"}
    Ambiguous -->|yes| Judge["llm_rerank()\nLLM judges order"]
    Ambiguous -->|no| Final[final top_n]
    Judge --> Final
```

Every stage is timed and logged — to a Langfuse span if a trace is passed in,
otherwise to the standard logger (`app/retrieval/retriever.py::_run_stage`).

## Data stores

| Store | Backing | Purpose |
| --- | --- | --- |
| Chroma (embedded `PersistentClient`) | `./data/vector_store` | Chunk embeddings + metadata (dense retrieval, document registry) |
| BM25 index | pickle file at `BM25_INDEX_PATH` | Sparse/lexical retrieval |
| Session store | Redis (compose) or in-process dict (default) | Conversation turns, rolling summary |
| Feedback store | in-process dict | User ratings on turns (eval input) |
| Langfuse | Postgres (self-hosted, compose) | Traces, spans, prompt versions, token usage |

No relational database backs the app itself — Chroma and the BM25 pickle are
the only persisted retrieval state; session/feedback stores are swappable via
their `Store` ABCs (`app/memory/session_store.py`, `app/memory/feedback_store.py`).

## Auth & RBAC

```mermaid
flowchart LR
    Login["POST /auth/login\n(username/password)"] --> JWT["JWT access + refresh token\n(HS256, app/core/security.py)"]
    JWT --> CurrentUser["get_current_user()\napp/api/dependencies.py"]
    CurrentUser --> Categories["allowed_categories\n(app/core/users.py role map)"]
    Categories --> State["GraphState.allowed_categories"]
    State --> RetrieverAgent["retriever_agent.py"]
    RetrieverAgent --> Retrieve["retrieve(allowed_categories=...)"]
    Retrieve --> Filter["mandatory doc_category_in filter\n(dense: Chroma $in, sparse: post-filter)"]
```

See [Design Decisions](design-decisions.md#rbac-enforced-at-the-retrieval-layer-not-the-api-layer)
for why this is enforced in `retrieve()` rather than by filtering the final answer.
