from __future__ import annotations

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings

from .config import Settings
from .reranker import CrossEncoderReranker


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
        tokenized = [doc.page_content.lower().split() for doc in docs]
        self._bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str) -> list[Document]:
        k_candidates = self._settings.rag_candidate_top_k
        top_k = self._settings.rag_top_k

        # Dense recall
        dense_docs = self._store.similarity_search(query, k=k_candidates)

        # BM25 recall
        tokenized_query = query.lower().split()
        bm25_scores = self._bm25.get_scores(tokenized_query)
        top_bm25_idx = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:k_candidates]
        bm25_docs = [self._docs[i] for i in top_bm25_idx]

        # Merge and deduplicate by content
        seen: set[str] = set()
        merged: list[Document] = []
        for doc in dense_docs + bm25_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                merged.append(doc)

        if self._reranker:
            return self._reranker.rerank(query, merged, top_k)
        return merged[:top_k]