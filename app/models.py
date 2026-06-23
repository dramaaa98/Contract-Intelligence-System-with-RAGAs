from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RAGResponse(BaseModel):
    answer: str
    grounded: bool = Field(
        description="True if the answer is grounded in retrieved documents"
    )
    citations: list[str] = Field(default_factory=list)
    source_documents: list[dict[str, Any]] = Field(default_factory=list)


class CacheStats(BaseModel):
    enabled: bool
    backend: str = "disabled"
    entries: int = 0
    hits: int = 0
    misses: int = 0
    writes: int = 0


class EvaluationResult(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_recall: float | None = None
    context_precision: float | None = None
    answer_correctness: float | None = None
    error: str | None = None


class ChatRequest(BaseModel):
    session_id: str
    question: str


class PathIngestRequest(BaseModel):
    session_id: str
    path: str
