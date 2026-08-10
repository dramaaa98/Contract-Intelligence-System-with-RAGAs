"""
Vector store backed by Pinecone with reliable resume support.

Progress is tracked in Supabase's `indexing_progress` table so that
if the process is interrupted, the next restart resumes from the last
completed batch — no duplicate inserts, no starting over.

Two safety nets, added after a near-miss where a transient DNS failure
to Supabase caused a full accidental re-embed of an already-complete
index:

1. Before trusting Supabase's progress number, we ask Pinecone directly
   (index.describe_index_stats()) whether the index is already fully
   populated. Supabase failures (network blips, DNS issues) used to be
   silently swallowed into "start from 0" with no real check against
   what's actually in Pinecone.
2. Every chunk gets a deterministic ID (a content hash), so even if
   progress tracking is ever wrong and we do re-insert already-indexed
   chunks, Pinecone upserts (overwrites) the existing vector by ID
   instead of adding a duplicate alongside it.

Pinecone free tier:
  - 2GB storage, ~500k vectors at 768 dims
  - No statement timeouts
  - Serverless (us-east-1 on AWS)

Index spec:
  name:      cuad-legal-rag
  dimension: 768   (paraphrase-multilingual-mpnet-base-v2)
  metric:    cosine
"""

from __future__ import annotations

import hashlib
import logging
import time

from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

from .config import Settings

logger = logging.getLogger(__name__)

_INSERT_BATCH  = 100     # Pinecone handles larger batches fine — no timeout risk
_MAX_RETRIES   = 5
_PROGRESS_KEY  = "cuad_index"
INDEX_NAME     = "cuad-legal-rag"
DIMENSION      = 768     # paraphrase-multilingual-mpnet-base-v2
METRIC         = "cosine"


# ── Pinecone index setup ──────────────────────────────────────────────────────

def _get_or_create_index(pc):
    """Create the Pinecone index if it doesn't exist, then return it."""
    from pinecone import ServerlessSpec

    existing = [idx["name"] for idx in pc.list_indexes()]
    if INDEX_NAME not in existing:
        logger.info("Creating Pinecone index '%s' (dim=%d, metric=%s) ...",
                    INDEX_NAME, DIMENSION, METRIC)
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Wait until ready
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            logger.info("  waiting for index to become ready ...")
            time.sleep(2)
        logger.info("Pinecone index '%s' is ready.", INDEX_NAME)
    else:
        logger.info("Pinecone index '%s' already exists.", INDEX_NAME)

    return pc.Index(INDEX_NAME)


def _get_actual_vector_count(index) -> int | None:
    """Ask Pinecone directly how many vectors are actually in the index.

    Returns None if the check itself fails (e.g. Pinecone unreachable) --
    callers should treat that as "unknown, proceed with caution" rather
    than assuming either 0 or fully-populated.
    """
    try:
        stats = index.describe_index_stats()
        return stats.total_vector_count
    except Exception as exc:
        logger.warning("Could not fetch Pinecone index stats: %s", exc)
        return None


def _chunk_id(doc: Document) -> str:
    """Deterministic ID for a chunk, based on its content and contract.

    Using a content hash (rather than e.g. a running counter) means
    re-inserting the same chunk always maps to the same Pinecone vector
    ID, so a re-run -- whether intentional or caused by a progress-
    tracking bug -- upserts (overwrites) instead of duplicating.
    """
    title = doc.metadata.get("contract_title", "")
    key = f"{title}::{doc.page_content}".encode("utf-8", errors="ignore")
    return hashlib.sha256(key).hexdigest()


# ── Progress tracking (stored in Supabase) ───────────────────────────────────

def _get_progress(supabase_client, total: int) -> int:
    try:
        result = (
            supabase_client.table("indexing_progress")
            .select("next_chunk")
            .eq("key", _PROGRESS_KEY)
            .limit(1)
            .execute()
        )
        if result.data:
            return min(result.data[0]["next_chunk"], total)
    except Exception as exc:
        # Previously silent (bare `except: pass`) -- a Supabase-side
        # failure (e.g. a DNS blip) would silently read as "no progress
        # yet, start from 0" with nothing in the logs to explain why a
        # supposedly-complete index started re-embedding from scratch.
        # Still returns 0 (caller falls back to the real Pinecone-count
        # check below as the actual safety net), but now it's loud.
        logger.warning(
            "Could not read indexing progress from Supabase (%s) -- "
            "treating as unknown. Relying on Pinecone's actual vector "
            "count instead of assuming progress is 0.", exc,
        )
    return 0


def _save_progress(supabase_client, next_chunk: int) -> None:
    try:
        supabase_client.table("indexing_progress").upsert(
            {"key": _PROGRESS_KEY, "next_chunk": next_chunk}
        ).execute()
    except Exception as exc:
        logger.warning("Could not save indexing progress: %s", exc)


# ── Batch insert with retry ───────────────────────────────────────────────────

def _insert_batch_with_retry(
    store: PineconeVectorStore,
    batch: list[Document],
    batch_ids: list[str],
    batch_num: int,
) -> None:
    delay = 5
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            store.add_documents(batch, ids=batch_ids)
            return
        except Exception as exc:
            if attempt == _MAX_RETRIES:
                raise
            logger.warning(
                "Batch %d failed (attempt %d/%d): %s — retrying in %ds ...",
                batch_num, attempt, _MAX_RETRIES, exc, delay,
            )
            time.sleep(delay)
            delay = min(delay * 2, 60)


# ── Main entry point ──────────────────────────────────────────────────────────

def build_vector_store(
    docs: list[Document],
    embeddings: HuggingFaceEmbeddings,
    settings: Settings,
) -> PineconeVectorStore:
    if not docs:
        raise ValueError("No documents to index.")

    from pinecone import Pinecone
    from supabase import create_client

    pc = Pinecone(api_key=settings.pinecone_api_key)
    index = _get_or_create_index(pc)

    supabase = create_client(settings.supabase_url, settings.supabase_key)

    store = PineconeVectorStore(index=index, embedding=embeddings)

    total = len(docs)

    # Primary check: ask Pinecone directly. This is the real source of
    # truth and doesn't depend on Supabase being reachable at all.
    actual_count = _get_actual_vector_count(index)
    if actual_count is not None and actual_count >= total:
        logger.info(
            "Pinecone index fully populated (%d vectors, confirmed directly "
            "against the index) — skipping re-embedding. To re-index: "
            "delete all vectors in the '%s' index and reset "
            "indexing_progress in Supabase.",
            actual_count, INDEX_NAME,
        )
        return store

    # Secondary optimization: Supabase's recorded progress, used only to
    # decide where to resume from -- not whether to skip entirely. Even
    # if this is wrong (stale, or defaulted to 0 after a Supabase-side
    # failure), deterministic chunk IDs mean re-inserting already-indexed
    # chunks upserts rather than duplicates, so the worst case is wasted
    # re-embedding work, not a corrupted index.
    start_from = _get_progress(supabase, total)

    if actual_count is not None and actual_count > 0 and start_from == 0:
        logger.warning(
            "Pinecone reports %d existing vectors but Supabase progress "
            "says 0 -- these disagree. Proceeding from chunk 0 with "
            "deterministic IDs, so existing vectors will be safely "
            "upserted rather than duplicated, but this will re-embed "
            "%d chunks unnecessarily. Check indexing_progress in Supabase "
            "if this keeps happening.",
            actual_count, total,
        )

    if start_from > 0:
        logger.info(
            "Resuming Pinecone indexing from chunk %d / %d (%.1f%% done) ...",
            start_from, total, 100 * start_from / total,
        )
    else:
        logger.info(
            "Starting Pinecone indexing: %d chunks, batch size %d ...",
            total, _INSERT_BATCH,
        )

    batch_num = start_from // _INSERT_BATCH
    for start in range(start_from, total, _INSERT_BATCH):
        batch = docs[start: start + _INSERT_BATCH]
        batch_ids = [_chunk_id(d) for d in batch]
        batch_num += 1
        _insert_batch_with_retry(store, batch, batch_ids, batch_num)
        done = min(start + _INSERT_BATCH, total)
        _save_progress(supabase, done)
        if done % 5000 == 0 or done == total:
            logger.info(
                "  → %d / %d chunks indexed (%.1f%%)",
                done, total, 100 * done / total,
            )

    logger.info(
        "Pinecone indexing complete: %d chunks in index '%s'.", total, INDEX_NAME
    )
    return store


def get_retriever(store: PineconeVectorStore, k: int):
    return store.as_retriever(search_kwargs={"k": k})