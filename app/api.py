"""
FastAPI routes.

POST /chat            – conversational Q&A over CUAD contracts
POST /ingest/path     – add extra documents at runtime (optional)
POST /session/{id}/reset  – clear a session's history
GET  /sessions        – list active sessions
GET  /cache           – cache stats
POST /cache/reset     – clear the LLM cache
POST /evaluate        – run RAGAS over CUAD annotations
GET  /cuad/stats      – dataset summary
GET  /health
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from .cuad_loader import load_cuad
from .document_loader import load_from_path
from .evaluation import run_evaluation
from .models import (
    CacheStats,
    ChatRequest,
    EvaluationResult,
    PathIngestRequest,
    RAGResponse,
)
from .rag_chain import RAGService
from .splitter import split_documents
from .startup import AppState, get_app_state
from .vector_store import build_vector_store

logger = logging.getLogger(__name__)
router = APIRouter()


def _rag(state: AppState = Depends(get_app_state)) -> RAGService:
    return RAGService(
        knowledge_base=state.knowledge_base,
        session_manager=state.session_manager,
        settings=state.settings,
        contract_full_text=state.contract_full_text,
    )


# ── Chat ─────────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=RAGResponse)
def chat(req: ChatRequest, rag: RAGService = Depends(_rag)) -> RAGResponse:
    return rag.chat(req.session_id, req.question)


# ── Session management ────────────────────────────────────────────────────────

@router.post("/session/{session_id}/reset")
def reset_session(
    session_id: str, state: AppState = Depends(get_app_state)
) -> dict:
    state.session_manager.reset(session_id)
    return {"status": "ok", "session_id": session_id}


@router.get("/sessions")
def list_sessions(state: AppState = Depends(get_app_state)) -> dict:
    return {"sessions": state.session_manager.list_sessions()}


# ── Runtime document ingestion ────────────────────────────────────────────────

@router.post("/ingest/path")
def ingest_path(
    req: PathIngestRequest, state: AppState = Depends(get_app_state)
) -> dict:
    try:
        raw_docs = load_from_path(req.path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    chunks = split_documents(raw_docs, state.settings)

    from .embeddings import build_embeddings
    embeddings = build_embeddings(state.settings)
    new_store = build_vector_store(
        chunks, embeddings, collection_name=f"extra_{req.session_id}"
    )
    # Merge extra chunks into the existing knowledge base
    state.knowledge_base._docs.extend(chunks)
    # Rebuild BM25 index on extended corpus
    from rank_bm25 import BM25Okapi
    tokenized = [d.page_content.lower().split() for d in state.knowledge_base._docs]
    state.knowledge_base._bm25 = BM25Okapi(tokenized)

    return {"status": "ok", "chunks_added": len(chunks)}


# ── Cache ────────────────────────────────────────────────────────────────────

@router.get("/cache", response_model=CacheStats)
def cache_stats(state: AppState = Depends(get_app_state)) -> CacheStats:
    return state.cache_service.snapshot()


@router.post("/cache/reset", response_model=CacheStats)
def cache_reset(state: AppState = Depends(get_app_state)) -> CacheStats:
    return state.cache_service.reset()


# ── RAGAS evaluation ──────────────────────────────────────────────────────────

class EvaluationRequest:
    """Query params for /evaluate."""
    n_samples: int = 20
    clause_types: list[str] | None = None


from pydantic import BaseModel

class EvaluationRequestBody(BaseModel):
    n_samples: int = 20
    clause_types: list[str] | None = None

    def model_post_init(self, __context) -> None:
        # Treat an explicitly passed empty list as None so it doesn't
        # silently filter out everything in _sample_qa_pairs.
        if self.clause_types is not None and len(self.clause_types) == 0:
            self.clause_types = None


@router.post("/evaluate", response_model=EvaluationResult)
def evaluate_endpoint(
    body: EvaluationRequestBody,
    state: AppState = Depends(get_app_state),
) -> EvaluationResult:
    if not state.cuad_qa_pairs:
        raise HTTPException(status_code=400, detail="No CUAD Q&A pairs loaded.")
    return run_evaluation(
        knowledge_base=state.knowledge_base,
        settings=state.settings,
        qa_pairs=state.cuad_qa_pairs,
        n_samples=body.n_samples,
        clause_types=body.clause_types,
        contract_full_text=state.contract_full_text,
    )


# ── CUAD dataset info ─────────────────────────────────────────────────────────

@router.get("/cuad/stats")
def cuad_stats(state: AppState = Depends(get_app_state)) -> dict:
    qa = state.cuad_qa_pairs
    clause_counts: dict[str, int] = {}
    for pair in qa:
        clause_counts[pair.clause_type] = clause_counts.get(pair.clause_type, 0) + 1

    return {
        "total_qa_pairs": len(qa),
        "unique_contracts": len({p.contract_title for p in qa}),
        "unique_clause_types": len(clause_counts),
        "top_clause_types": sorted(
            clause_counts.items(), key=lambda x: x[1], reverse=True
        )[:10],
    }


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health")
def health() -> dict:
    return {"status": "ok"}