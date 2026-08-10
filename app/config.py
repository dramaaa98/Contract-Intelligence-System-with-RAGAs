from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── Mistral ───────────────────────────────────────────────────────────────
    # mistral-large-latest was capped at 0.07 requests/second on this
    # account (confirmed directly via admin.mistral.ai/plateforme/limits --
    # one request every ~14 seconds). Every rate limiter setting tried
    # throughout earlier debugging (0.2-0.5 RPS) was 3-7x faster than the
    # account was actually allowed to go on this model, which is the real
    # root cause of every multi-hour eval run and sustained 429/timeout
    # storm seen previously -- not a client-side pacing bug.
    # Switched to mistral-small-2603, confirmed at 0.83 RPS on the same
    # account (~12x higher throughput than large). Pinned to the exact
    # dated version rather than "mistral-small-latest" -- the account's
    # Limits page lists dated versions individually with their own rate
    # limits, and a "-latest" alias can silently repoint to a future model
    # with a different (possibly lower) limit with no code change on our
    # end. If Mistral ships a new small model later, re-verify its RPS on
    # the Limits page before switching the pin.
    mistral_api_key: str = Field(default="", alias="MISTRAL_API_KEY")
    mistral_model: str = Field(default="mistral-small-2603", alias="MISTRAL_MODEL")

    # ── Pinecone ──────────────────────────────────────────────────────────────
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")

    # ── Embeddings ────────────────────────────────────────────────────────────
    # paraphrase-multilingual-mpnet-base-v2 is tuned for cross-lingual
    # paraphrase similarity, not the short-query/long-passage asymmetric
    # retrieval this app actually does -- and CUAD is English-only, so the
    # multilingual capacity was wasted overhead too. Switched to an English,
    # retrieval-tuned model. Same 768 dimensions as before (see
    # vector_store.py's DIMENSION), so the Pinecone index schema itself
    # doesn't need to change -- but the actual vector *values* are
    # completely different, so this still requires a full re-embed/re-index
    # like the chunk-size change did, not just a restart.
    embedding_model_name: str = Field(
        default="BAAI/bge-base-en-v1.5",
        alias="EMBEDDING_MODEL_NAME",
    )

    # ── Retrieval ─────────────────────────────────────────────────────────────
    # rag_chunk_size was 320 chars (~50-60 words) with 60 overlap -- shorter
    # than many CUAD clause spans (governing-law, indemnification, and
    # termination clauses routinely run 100-400+ chars as a single dense
    # legal sentence). Any clause longer than the chunk size can never fit
    # inside one chunk, so it can never be positively tagged by
    # splitter.py's per-chunk clause typing, and the retrieval boost has
    # nothing to promote -- this was the likely reason context recall/
    # precision didn't move despite the metadata fix. Raised to 1200/200
    # (~17% overlap) as a middle ground: large enough that most single
    # clauses fit in one chunk, still granular enough for retrieval
    # precision. Requires a full Pinecone re-index after changing (delete
    # the index vectors + reset indexing_progress in Supabase) since the
    # chunk boundaries and embeddings both change.
    # rag_top_k/rag_candidate_top_k: 8/20 was tested twice -- once before
    # and once after the BM25 tokenization fix -- and both times cost
    # significant precision (0.34->0.25, then 0.26->0.16) with recall
    # flat or worse (0.116->0.114, then 0.140->0.125). Breadth is
    # conclusively not the lever for this retrieval setup; reverted to
    # 4/12 for good. The likely remaining bottleneck is dense embedding
    # quality: paraphrase-multilingual-mpnet-base-v2 is tuned for
    # cross-lingual paraphrase similarity, not the short-query/long-passage
    # asymmetric retrieval this app actually does, and CUAD is English-only
    # so the multilingual capacity is wasted overhead. An English,
    # retrieval-tuned model (e.g. BAAI/bge-base-en-v1.5 or
    # intfloat/e5-base-v2) is the next experiment worth running -- but it
    # requires a full re-embed + re-index to test, unlike everything else
    # changed so far.
    rag_top_k: int = Field(default=4, alias="RAG_TOP_K")
    rag_chunk_size: int = Field(default=1200, alias="RAG_CHUNK_SIZE")
    rag_chunk_overlap: int = Field(default=200, alias="RAG_CHUNK_OVERLAP")
    rag_candidate_top_k: int = Field(default=12, alias="RAG_CANDIDATE_TOP_K")

    # ── Reranker ──────────────────────────────────────────────────────────────
    enable_reranking: bool = Field(default=True, alias="ENABLE_RERANKING")
    reranker_model_name: str = Field(
        default="BAAI/bge-reranker-base", alias="RERANKER_MODEL_NAME"
    )
    rerank_batch_size: int = Field(default=16, alias="RERANK_BATCH_SIZE")

    # ── LLM cache ─────────────────────────────────────────────────────────────
    enable_llm_cache: bool = Field(default=True, alias="ENABLE_LLM_CACHE")

    # ── Supabase (conversation memory + progress tracking) ────────────────────
    supabase_url: str = Field(default="", alias="SUPABASE_URL")
    supabase_key: str = Field(default="", alias="SUPABASE_SERVICE_KEY")
    supabase_table: str = Field(default="conversation_history", alias="SUPABASE_TABLE")

    # ── Server ────────────────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    # ── RAGAS ─────────────────────────────────────────────────────────────────
    # Same reasoning as mistral_model above -- this is the heaviest
    # sustained traffic source during evaluate(), so getting it off the
    # 0.07 RPS large-model ceiling matters most here. Pinned to the same
    # verified dated version (0.83 RPS confirmed).
    ragas_llm_model: str = Field(default="mistral-small-2603", alias="RAGAS_LLM_MODEL")


@lru_cache
def get_settings() -> Settings:
    return Settings()
