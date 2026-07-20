from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Agentic RAG Document Search Platform"
    environment: str = "development"
    log_level: str = "INFO"

    # Embeddings
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Vector store
    chroma_path: str = "./data/vector_store"
    chroma_collection_name: str = "documents"
    bm25_index_path: str = "./data/vector_store/bm25_index.pkl"

    # Retrieval
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    retrieval_top_k_dense: int = 20
    retrieval_top_k_sparse: int = 20
    retrieval_top_n: int = 5

    # Hybrid search alpha (dense weight; 1-alpha is sparse/BM25 weight). The
    # "default" is used when the query-type heuristic finds no strong signal;
    # sparse/dense-leaning values are what it picks for keyword-heavy vs.
    # natural-language queries respectively.
    retrieval_default_alpha: float = 0.5
    hybrid_alpha_sparse_leaning: float = 0.25
    hybrid_alpha_dense_leaning: float = 0.75

    # Second-stage MMR selection after cross-encoder scoring: 0 = pure
    # relevance, 1 = pure diversity. Candidate pool size is how many
    # cross-encoder-scored chunks MMR gets to choose top_n from.
    diversity_lambda: float = 0.3
    mmr_candidate_pool_size: int = 15

    # Optional LLM-judge re-rank, gated on both this flag and the cross-encoder
    # ranking being ambiguous (top scores within llm_rerank_ambiguity_margin of
    # each other) — it's not meant to run on every query.
    enable_llm_rerank: bool = False
    llm_rerank_ambiguity_margin: float = 0.05

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    use_redis_session_store: bool = False

    # Session memory
    session_max_turns: int = 50
    history_summary_turn_limit: int = 6
    history_recent_turns_kept: int = 3

    # Langfuse (self-hosted via docker-compose; see langfuse service)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "http://localhost:3000"

    # Chunking defaults
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # LLM (Anthropic)
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5"
    anthropic_max_tokens: int = 1024

    # Chunk contextualization (Anthropic "contextual retrieval"): runs once per
    # chunk at ingestion time, so a cheap/small model is fine here.
    contextualize_chunks_enabled: bool = True
    contextualizer_model: str = "claude-haiku-4-5-20251001"
    contextualizer_max_tokens: int = 150

    # Agent graph
    relevance_threshold: float = 0.5
    max_grader_retries: int = 2
    max_validation_retries: int = 1

    # Auth (JWT). jwt_secret_key MUST be overridden via env in real deployments —
    # the default here is only for local/dev scaffold use.
    jwt_secret_key: str = "dev-secret-change-me"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 30
    jwt_refresh_token_expire_days: int = 7

    # Evaluation
    eval_flag_threshold: float = 0.7


settings = Settings()
