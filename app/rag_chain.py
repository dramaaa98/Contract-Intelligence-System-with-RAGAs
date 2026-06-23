"""
RAG chain using Mistral as the LLM.

Pipeline:
  1. Rewrite follow-up question into standalone query (Mistral)
  2. Hybrid retrieval (dense Chroma + BM25) → cross-encoder reranking
  3. Strict grounded answer generation (Mistral, JSON output)
  4. Parse structured response → RAGResponse
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_mistralai import ChatMistralAI

from .config import Settings
from .knowledge_base import HybridKnowledgeBase
from .models import RAGResponse
from .prompts import ANSWER_PROMPT, REWRITE_PROMPT
from .session_manager import SessionManager

logger = logging.getLogger(__name__)

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _build_llm(settings: Settings) -> ChatMistralAI:
    return ChatMistralAI(
        api_key=settings.mistral_api_key,
        model=settings.mistral_model,
        temperature=0.0,
    )


def _parse_answer(raw: str, docs: list[Document]) -> RAGResponse:
    """Extract JSON from LLM output; fall back gracefully on parse errors."""
    m = _JSON_RE.search(raw)
    if m:
        try:
            data: dict[str, Any] = json.loads(m.group())
            return RAGResponse(
                answer=data.get("answer", raw),
                grounded=bool(data.get("grounded", True)),
                citations=data.get("citations", []),
                source_documents=[
                    {"content": d.page_content, "metadata": d.metadata}
                    for d in docs
                ],
            )
        except json.JSONDecodeError:
            pass

    return RAGResponse(
        answer=raw,
        grounded=True,
        citations=[],
        source_documents=[
            {"content": d.page_content, "metadata": d.metadata} for d in docs
        ],
    )


class RAGService:
    def __init__(
        self,
        knowledge_base: HybridKnowledgeBase,
        session_manager: SessionManager,
        settings: Settings,
    ) -> None:
        self._kb = knowledge_base
        self._sessions = session_manager
        self._settings = settings
        self._llm = _build_llm(settings)
        self._rewrite_chain = REWRITE_PROMPT | self._llm | StrOutputParser()
        self._answer_chain = ANSWER_PROMPT | self._llm | StrOutputParser()

    def chat(self, session_id: str, question: str) -> RAGResponse:
        # 1. Rewrite question into standalone query
        history_str = self._sessions.format_history_str(session_id)
        if history_str:
            standalone = self._rewrite_chain.invoke(
                {"history": history_str, "question": question}
            )
        else:
            standalone = question

        # 2. Retrieve relevant documents
        docs = self._kb.retrieve(standalone)
        context = "\n\n".join(doc.page_content for doc in docs)

        # 3. Generate answer
        raw = self._answer_chain.invoke(
            {"context": context, "question": standalone}
        )

        # 4. Parse and store
        response = _parse_answer(raw, docs)
        self._sessions.add_user_message(session_id, question)
        self._sessions.add_ai_message(session_id, response.answer)
        return response
