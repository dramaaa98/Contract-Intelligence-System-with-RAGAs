"""
Application startup: loads CUAD, chunks, embeds, and builds the
HybridKnowledgeBase once at process start.

All API routes share the same AppState singleton via FastAPI dependency
injection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .cache import LLMCacheService
from .config import Settings, get_settings
from .cuad_loader import CUADQAPair, load_cuad
from .embeddings import build_embeddings
from .knowledge_base import HybridKnowledgeBase
from .session_manager import SessionManager
from .splitter import split_documents
from .vector_store import build_vector_store

logger = logging.getLogger(__name__)


@dataclass
class AppState:
    settings: Settings
    knowledge_base: HybridKnowledgeBase
    session_manager: SessionManager
    cache_service: LLMCacheService
    # CUAD Q&A pairs kept for RAGAS evaluation
    cuad_qa_pairs: list[CUADQAPair] = field(default_factory=list)
    # Full, unchunked contract text keyed by contract_title -- used for
    # structured-field extraction (Document Name, Agreement Date) that
    # needs the document's opening section, not fragmented chunks. See
    # structured_fields.py.
    contract_full_text: dict[str, str] = field(default_factory=dict)


_state: AppState | None = None


def get_app_state() -> AppState:
    if _state is None:
        raise RuntimeError("App state not initialised — call build_app_state() first.")
    return _state


def build_app_state(
    max_contracts: int | None = None,
    cuad_split: str = "train",
    cuad_source: str = "zenodo",
) -> AppState:
    """
    Load CUAD, build indexes, wire dependencies.

    Parameters
    ----------
    max_contracts   Cap contracts (None = all).  Set to e.g. 50 for quick
                    local testing.
    cuad_split      'train' or 'test'. Ignored when cuad_source='zenodo'.
    cuad_source     'zenodo' (full 510 contracts/41 categories, default) |
                    'hf_parquet' (385/12, fast, no script issues) |
                    'hf_script' (legacy, requires datasets<4.0)
    """
    global _state

    settings = get_settings()

    # ── LLM cache ─────────────────────────────────────────────────────────
    cache_service = LLMCacheService(settings)

    # ── CUAD ──────────────────────────────────────────────────────────────
    logger.info(
        "Loading CUAD dataset (source=%s, split=%s, max_contracts=%s) …",
        cuad_source, cuad_split, max_contracts,
    )
    raw_docs, qa_pairs = load_cuad(
        split=cuad_split,
        max_contracts=max_contracts,
        min_answered_clauses=1,
        source=cuad_source,
    )

    # ── Chunking ──────────────────────────────────────────────────────────
    # Preserve full text per contract before it gets fragmented -- needed
    # for structured-field extraction (Document Name, Agreement Date),
    # since that content lives in the preamble and chunk boundaries only
    # get in the way of finding it reliably.
    contract_full_text = {
        doc.metadata["contract_title"]: doc.page_content for doc in raw_docs
    }

    logger.info("Splitting %d CUAD documents …", len(raw_docs))
    chunks = split_documents(raw_docs, settings, qa_pairs=qa_pairs)
    logger.info("  → %d chunks", len(chunks))

    # ── Embeddings + vector store ──────────────────────────────────────────
    logger.info("Building embeddings and vector store …")
    embeddings = build_embeddings(settings)
    store = build_vector_store(chunks, embeddings, settings)

    # ── Knowledge base (hybrid retrieval + reranking) ─────────────────────
    knowledge_base = HybridKnowledgeBase(
        docs=chunks,
        store=store,
        embeddings=embeddings,
        settings=settings,
    )

    # ── Session manager (Supabase or in-process) ───────────────────────────
    session_manager = SessionManager(settings)

    _state = AppState(
        settings=settings,
        knowledge_base=knowledge_base,
        session_manager=session_manager,
        cache_service=cache_service,
        cuad_qa_pairs=qa_pairs,
        contract_full_text=contract_full_text,
    )
    logger.info("AppState ready. %d CUAD Q&A pairs available for RAGAS.", len(qa_pairs))
    return _state