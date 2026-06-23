"""
Vector store backed by Supabase pgvector.

Uses LangChain's SupabaseVectorStore which talks to the `documents` table
and `match_documents` RPC function defined in supabase_setup.sql.

On first run (empty table) it embeds all documents and inserts them.
On subsequent runs it detects the existing rows and skips re-embedding,
so restarts and redeployments are fast.
"""

from __future__ import annotations

import logging

from langchain_community.vectorstores import SupabaseVectorStore
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

from .config import Settings

logger = logging.getLogger(__name__)

# Batch size for inserts — Supabase has a default 6 MB request limit,
# so we keep batches small to stay comfortably under it.
_INSERT_BATCH = 200


def build_vector_store(
    docs: list[Document],
    embeddings: HuggingFaceEmbeddings,
    settings: Settings,
    table_name: str = "documents",
    query_name: str = "match_documents",
) -> SupabaseVectorStore:
    """
    Build or load the Supabase pgvector store.

    If the `documents` table already has rows, we skip re-embedding and
    return immediately — startup takes seconds instead of hours.

    To force a full re-index (e.g. after changing chunk size or embedding
    model), truncate the table first:
        truncate table documents restart identity;
    """
    if not docs:
        raise ValueError("No documents to index.")

    from supabase import create_client  # type: ignore

    client = create_client(settings.supabase_url, settings.supabase_key)

    # Check how many vectors are already stored
    try:
        result = client.table(table_name).select("id", count="exact").limit(1).execute()
        existing = result.count or 0
    except Exception:
        existing = 0

    if existing >= len(docs):
        logger.info(
            "Supabase vector store already has %d rows (expected %d) — "
            "skipping re-embedding. Truncate the '%s' table to force a full re-index.",
            existing, len(docs), table_name,
        )
        return SupabaseVectorStore(
            client=client,
            embedding=embeddings,
            table_name=table_name,
            query_name=query_name,
        )

    # Partial index — resume from where we left off
    start_from = (existing // _INSERT_BATCH) * _INSERT_BATCH
    if existing > 0:
        logger.info(
            "Supabase vector store has %d / %d rows — resuming from chunk %d ...",
            existing, len(docs), start_from,
        )
    else:
        logger.info(
            "Supabase vector store is empty — embedding %d chunks in batches of %d ...",
            len(docs), _INSERT_BATCH,
        )

    total = len(docs)
    store: SupabaseVectorStore | None = None

    # If resuming, create the store object first without inserting
    if existing > 0:
        store = SupabaseVectorStore(
            client=client,
            embedding=embeddings,
            table_name=table_name,
            query_name=query_name,
        )

    for start in range(start_from, total, _INSERT_BATCH):
        batch = docs[start: start + _INSERT_BATCH]
        if store is None:
            store = SupabaseVectorStore.from_documents(
                documents=batch,
                embedding=embeddings,
                client=client,
                table_name=table_name,
                query_name=query_name,
                chunk_size=_INSERT_BATCH,
            )
        else:
            store.add_documents(batch)
        done = min(start + _INSERT_BATCH, total)
        logger.info(
            "  → inserted %d / %d chunks (%.1f%%)", done, total, 100 * done / total
        )

    logger.info("Vector store build complete: %d chunks indexed in Supabase.", total)
    return store  # type: ignore[return-value]


def get_retriever(store: SupabaseVectorStore, k: int):
    return store.as_retriever(search_kwargs={"k": k})