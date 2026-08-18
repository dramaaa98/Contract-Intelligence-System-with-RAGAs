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

import time

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_mistralai import ChatMistralAI
import httpx

from .config import Settings
from .knowledge_base import HybridKnowledgeBase
from .structured_fields import STRUCTURED_CLAUSE_TYPES, extract_structured_field
from .models import RAGResponse
from .prompts import ANSWER_PROMPT, REWRITE_PROMPT
from .session_manager import SessionManager

logger = logging.getLogger(__name__)

# CUAD-style questions name the target clause verbatim in quotes. Matches
# the same convention used in cuad_loader.py / knowledge_base.py.
_CLAUSE_TYPE_RE = re.compile(r'"([^"]+)"')

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

# Keys we accept as "the answer text" when Mistral doesn't return our
# expected flat schema. Checked in order.
_ANSWER_KEY_CANDIDATES = ("answer", "response", "result", "text", "summary")

# Shared across every Mistral client in this process -- RAGService's
# rewrite/answer chains here AND evaluation.py's RAGAS metric-judge LLM
# both use this same instance, so the whole process respects one combined
# request budget instead of each client firing independently and only
# reacting to 429s after the fact. This blocks each call until a token is
# free rather than firing-then-backing-off, which is both gentler on the
# API and far more time-efficient than stacked retry/backoff cycles.
#
# Confirmed directly via admin.mistral.ai/plateforme/limits:
# mistral-small-2603 (the model config.py now pins to) is capped at 0.83
# requests/second on this account -- mistral-large-latest, used
# previously, was capped at just 0.07 RPS, which is why every eval run
# before this fix took hours and drowned in 429s regardless of how this
# limiter was tuned (0.2-0.5 RPS all exceeded large's real ceiling).
# Set to 0.7 -- comfortably under the confirmed 0.83 ceiling rather than
# right at the edge, since RAGAS's concurrent workers (max_workers=4 in
# evaluation.py's RunConfig) all draw from this same limiter and could
# otherwise clip the exact boundary under load. If Mistral changes this
# model's limit, re-check the Limits page and adjust this number to
# match -- don't guess.
MISTRAL_RATE_LIMITER = InMemoryRateLimiter(
    requests_per_second=0.7,
    check_every_n_seconds=0.05,
    max_bucket_size=1,
)


class RateLimitedChatMistralAI(ChatMistralAI):
    """ChatMistralAI that enforces MISTRAL_RATE_LIMITER directly in the
    request-dispatching methods, rather than relying on the base class's
    `rate_limiter=` constructor kwarg.

    We saw requests fire in tight, sub-second clusters even after passing
    `rate_limiter=MISTRAL_RATE_LIMITER` to a plain ChatMistralAI -- the
    kind of pattern you get when a rate limiter isn't actually being
    consulted at all, not just "set too high". Some LangChain base-model
    versions accept unknown constructor kwargs without erroring (pydantic
    extra="allow"/"ignore"), so `rate_limiter=` can be silently stored and
    never checked before a request goes out if the installed langchain-core
    predates rate-limiter support. Overriding `_generate`/`_agenerate`
    directly removes that dependency entirely: this blocks on the token
    bucket immediately before the actual API call, regardless of framework
    version or internal wiring.
    """

    def _generate(self, *args, **kwargs):
        MISTRAL_RATE_LIMITER.acquire(blocking=True)
        return super()._generate(*args, **kwargs)

    async def _agenerate(self, *args, **kwargs):
        await MISTRAL_RATE_LIMITER.aacquire(blocking=True)
        return await super()._agenerate(*args, **kwargs)


def _build_llm(settings: Settings) -> ChatMistralAI:
    return RateLimitedChatMistralAI(
        api_key=settings.mistral_api_key,
        model=settings.mistral_model,
        temperature=0.0,
    )


def _extract_answer_text(data: dict[str, Any], raw: str) -> tuple[str, bool]:
    """Pull an answer string out of a parsed JSON object.

    Mistral's JSON mode guarantees valid JSON, not any particular shape, so
    the model is free to return a differently-keyed or nested object (e.g.
    `{"governing_law_clauses": [...], "other_courts_mentioned": []}`)
    instead of our requested `{"answer": ...}` schema.

    Returns (answer_text, schema_matched).
    """
    for key in _ANSWER_KEY_CANDIDATES:
        if key in data:
            value = data[key]
            if isinstance(value, str):
                return value, key == "answer"
            # Value exists but isn't a plain string (nested dict/list) —
            # stringify it rather than let a dict leak into RAGResponse.answer.
            return json.dumps(value, ensure_ascii=False), False

    # No recognizable answer-bearing key at all: the model returned some
    # other schema entirely. Fall back to a compact rendering of the whole
    # object rather than silently passing a dict where a string is expected.
    logger.warning(
        "Mistral returned JSON without an 'answer'-like key; keys=%s",
        list(data.keys()),
    )
    return json.dumps(data, ensure_ascii=False), False


def _coerce_citations(value: Any) -> list:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    # Single citation returned as a bare string/dict instead of a list.
    return [value]


def _repair_json_parenthetical_annotations(text: str) -> str:
    """Strip a common Mistral JSON-mode quirk: appending an explanatory
    parenthetical directly after a quoted string inside an array/object,
    e.g.

        "any court" (implied by "ALL DISPUTES THAT MAY BE FILED IN ANY COURT")

    which is invalid JSON -- two adjacent tokens with no separating comma.
    This strips a "(...)" annotation that immediately follows a quoted
    string, leaving just the string. Only fixes this one specific pattern;
    other malformed JSON still falls through to the raw-text fallback.
    """
    return re.sub(r'("(?:[^"\\]|\\.)*")\s*\([^)]*\)', r"\1", text)


def _parse_answer(raw: str, docs: list[Document]) -> RAGResponse:
    """Extract JSON from LLM output; fall back gracefully on parse errors
    or on JSON that doesn't match our expected flat schema."""
    source_documents = [
        {"content": d.page_content, "metadata": d.metadata} for d in docs
    ]

    m = _JSON_RE.search(raw)
    if m:
        text = m.group()
        try:
            data: dict[str, Any] | None = json.loads(text)
        except json.JSONDecodeError:
            try:
                data = json.loads(_repair_json_parenthetical_annotations(text))
                logger.warning(
                    "Repaired malformed JSON from Mistral "
                    "(stripped inline parenthetical annotations)"
                )
            except json.JSONDecodeError:
                data = None

        if isinstance(data, dict):
            answer_text, schema_matched = _extract_answer_text(data, raw)
            grounded_raw = data.get("grounded", True)
            grounded = grounded_raw if isinstance(grounded_raw, bool) else True
            return RAGResponse(
                answer=answer_text,
                grounded=grounded,
                citations=_coerce_citations(data.get("citations", [])),
                source_documents=source_documents,
            )

    # No JSON found, or it didn't decode even after repair: treat the raw
    # text itself as the answer.
    return RAGResponse(
        answer=raw,
        grounded=True,
        citations=[],
        source_documents=source_documents,
    )


_MAX_RETRIES = 5
_BASE_BACKOFF_SECONDS = 2.0


def _invoke_with_retry(chain, inputs: dict[str, Any]) -> str:
    """Invoke a chain, retrying on Mistral 429s with exponential backoff.

    Batch RAGAS runs fire many `chat()` calls back-to-back with no
    throttling, which reliably trips Mistral's rate limit. langchain-mistralai
    already retries via tenacity internally, but its retry budget is small
    and it re-raises once exhausted — so we add an outer retry loop here to
    survive sustained bursts instead of failing the whole eval run.
    """
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            return chain.invoke(inputs)
        except httpx.HTTPStatusError as exc:
            if exc.response is not None and exc.response.status_code == 429:
                last_exc = exc
                wait = _BASE_BACKOFF_SECONDS * (2**attempt)
                retry_after = exc.response.headers.get("retry-after")
                if retry_after:
                    try:
                        wait = max(wait, float(retry_after))
                    except ValueError:
                        pass
                logger.warning(
                    "Mistral rate limit hit (attempt %d/%d); backing off %.1fs",
                    attempt + 1,
                    _MAX_RETRIES,
                    wait,
                )
                time.sleep(wait)
                continue
            raise
    raise last_exc


class RAGService:
    def __init__(
        self,
        knowledge_base: HybridKnowledgeBase,
        session_manager: SessionManager,
        settings: Settings,
        contract_full_text: dict[str, str] | None = None,
    ) -> None:
        self._kb = knowledge_base
        self._sessions = session_manager
        self._settings = settings
        self._contract_full_text = contract_full_text or {}
        self._llm = _build_llm(settings)
        self._rewrite_chain = REWRITE_PROMPT | self._llm | StrOutputParser()
        self._answer_chain = ANSWER_PROMPT | self._llm | StrOutputParser()

    def chat(
        self, session_id: str, question: str, contract_title: str | None = None
    ) -> RAGResponse:
        # 0. Structured-field shortcut: Document Name / Agreement Date are
        # bare facts with almost no semantic content for embedding search
        # to match against -- every retrieval-side experiment (chunk size,
        # embedding model, contract scoping) left these stuck at 0.0
        # recall, since the problem was never retrieval ranking. Extract
        # directly from the contract's own preamble instead, when we know
        # which contract this question is about and have its full text.
        # Falls through to normal RAG if extraction isn't confident.
        if contract_title and contract_title in self._contract_full_text:
            m = _CLAUSE_TYPE_RE.search(question)
            clause_type = m.group(1) if m else None
            if clause_type in STRUCTURED_CLAUSE_TYPES:
                extracted = extract_structured_field(
                    clause_type, self._contract_full_text[contract_title]
                )
                if extracted:
                    answer_sentence, context_snippet = extracted
                    logger.info(
                        "Structured extraction: clause_type=%s answer=%r context_len=%d",
                        clause_type, answer_sentence, len(context_snippet),
                    )
                    response = RAGResponse(
                        answer=answer_sentence,
                        grounded=True,
                        citations=[context_snippet],
                        source_documents=[
                            {
                                "content": context_snippet,
                                "metadata": {
                                    "contract_title": contract_title,
                                    "source": "structured_extraction",
                                    "clause_type": clause_type,
                                },
                            }
                        ],
                    )
                    self._sessions.add_user_message(session_id, question)
                    self._sessions.add_ai_message(session_id, response.answer)
                    return response

        # 1. Rewrite question into standalone query
        history_str = self._sessions.format_history_str(session_id)
        if history_str:
            standalone = _invoke_with_retry(
                self._rewrite_chain, {"history": history_str, "question": question}
            )
        else:
            standalone = question

        # 2. Retrieve relevant documents
        docs = self._kb.retrieve(standalone, contract_title=contract_title)
        context = "\n\n".join(doc.page_content for doc in docs)

        # 3. Generate answer
        raw = _invoke_with_retry(
            self._answer_chain, {"context": context, "question": standalone}
        )

        # 4. Parse and store
        response = _parse_answer(raw, docs)
        self._sessions.add_user_message(session_id, question)
        self._sessions.add_ai_message(session_id, response.answer)
        return response
    