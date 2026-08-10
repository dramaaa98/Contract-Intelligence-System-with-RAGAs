from __future__ import annotations

import re

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings

from .config import Settings
from .reranker import CrossEncoderReranker

# CUAD-style questions name the target clause verbatim in quotes, e.g.
# 'Highlight the parts ... related to "Governing Law" that should be
# reviewed by a lawyer.' Matches cuad_loader._extract_clause_type's
# convention.
_CLAUSE_RE = re.compile(r'"([^"]+)"')

# Word-boundary tokenizer for BM25. Legal prose is dense with punctuation
# directly attached to words -- "claims,", "Agreement.", "laws)" -- which
# `.split()` leaves glued together, so they never match the same term in
# a query as "claims", "Agreement", "laws". This strips punctuation by
# matching word characters only, which is a cheap, no-reindex-required fix
# (BM25's index is rebuilt fresh in memory on every process start anyway).
_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HybridKnowledgeBase:
    def __init__(
        self,
        docs: list[Document],
        store: VectorStore,
        embeddings: HuggingFaceEmbeddings,
        settings: Settings,
    ) -> None:
        self._docs = docs
        self._store = store
        self._settings = settings
        self._reranker = CrossEncoderReranker(settings) if settings.enable_reranking else None

        # Build BM25 index
        tokenized = [_tokenize(doc.page_content) for doc in docs]
        self._bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, contract_title: str | None = None) -> list[Document]:
        """Retrieve candidate chunks for a query.

        contract_title: if given, restricts results to chunks from that
        one contract. CUAD questions are inherently single-document
        ("highlight parts of *this contract* related to X..."), but
        without scoping, retrieval searches the pooled index of all
        contracts -- for clause types with similar boilerplate across
        many unrelated contracts (non-disparagement, indemnification,
        etc.), similarity search has no way to prefer the correct
        document over a topically-similar one from a different contract
        entirely. Left optional and unused by default so the live chat
        endpoint's current cross-portfolio behavior doesn't change.
        """
        k_candidates = self._settings.rag_candidate_top_k
        top_k = self._settings.rag_top_k

        # Dense recall -- Pinecone's native metadata filter, applied
        # server-side, so scoping doesn't cost an extra round trip.
        dense_kwargs: dict = {"k": k_candidates}
        if contract_title:
            dense_kwargs["filter"] = {"contract_title": contract_title}
        dense_docs = self._store.similarity_search(query, **dense_kwargs)

        # BM25 recall -- the index is built once over all chunks and
        # isn't cheap to rebuild per query, so instead rank the full
        # corpus by score and then filter down to the matching contract
        # before truncating to k_candidates.
        tokenized_query = _tokenize(query)
        bm25_scores = self._bm25.get_scores(tokenized_query)
        ranked_idx = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )
        if contract_title:
            ranked_idx = [
                i for i in ranked_idx
                if self._docs[i].metadata.get("contract_title") == contract_title
            ]
        top_bm25_idx = ranked_idx[:k_candidates]
        bm25_docs = [self._docs[i] for i in top_bm25_idx]

        # Merge and deduplicate by content
        seen: set[str] = set()
        merged: list[Document] = []
        for doc in dense_docs + bm25_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                merged.append(doc)

        # Clause-type boost: if the query names a clause type in quotes and
        # chunks are tagged with the specific clause type(s) they actually
        # contain (see splitter.py's per-chunk tagging), move matches to
        # the front before reranking/truncation, rather than relying
        # purely on embedding/BM25 similarity to surface them.
        m = _CLAUSE_RE.search(query)
        if m:
            clause_type = m.group(1)
            matching = [
                d for d in merged
                if clause_type in d.metadata.get("clause_types", [])
            ]
            if matching:
                match_ids = {id(d) for d in matching}
                rest = [d for d in merged if id(d) not in match_ids]
                merged = matching + rest

        if self._reranker:
            return self._reranker.rerank(query, merged, top_k)
        return merged[:top_k]