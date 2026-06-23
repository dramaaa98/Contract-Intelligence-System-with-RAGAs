from __future__ import annotations

import os
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── Mistral ──────────────────────────────────────────────────────────────
    mistral_api_key: str = Field(default="", alias="MISTRAL_API_KEY")
    mistral_model: str = Field(default="mistral-large-latest", alias="MISTRAL_MODEL")

    # ── Embeddings (sentence-transformers, local) ────────────────────────────
    embedding_model_name: str = Field(
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        alias="EMBEDDING_MODEL_NAME",
    )

    # ── Retrieval ────────────────────────────────────────────────────────────
    rag_top_k: int = Field(default=4, alias="RAG_TOP_K")
    rag_chunk_size: int = Field(default=320, alias="RAG_CHUNK_SIZE")
    rag_chunk_overlap: int = Field(default=60, alias="RAG_CHUNK_OVERLAP")
    rag_candidate_top_k: int = Field(default=12, alias="RAG_CANDIDATE_TOP_K")

    # ── Reranker ─────────────────────────────────────────────────────────────
    enable_reranking: bool = Field(default=True, alias="ENABLE_RERANKING")
    reranker_model_name: str = Field(
        default="BAAI/bge-reranker-base", alias="RERANKER_MODEL_NAME"
    )
    rerank_batch_size: int = Field(default=16, alias="RERANK_BATCH_SIZE")

    # ── LLM cache ────────────────────────────────────────────────────────────
    enable_llm_cache: bool = Field(default=True, alias="ENABLE_LLM_CACHE")

    # ── Supabase (conversation memory) ───────────────────────────────────────
    supabase_url: str = Field(default="", alias="SUPABASE_URL")
    supabase_key: str = Field(default="", alias="SUPABASE_SERVICE_KEY")
    supabase_table: str = Field(
        default="conversation_history", alias="SUPABASE_TABLE"
    )

    # ── Server ───────────────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    # ── RAGAS evaluator model (defaults to Mistral as well) ──────────────────
    ragas_llm_model: str = Field(
        default="mistral-large-latest", alias="RAGAS_LLM_MODEL"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
