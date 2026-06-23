from __future__ import annotations

from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

from .config import Settings


class CrossEncoderReranker:
    def __init__(self, settings: Settings) -> None:
        self._model = CrossEncoder(settings.reranker_model_name)
        self._batch_size = settings.rerank_batch_size

    def rerank(self, query: str, docs: list[Document], top_k: int) -> list[Document]:
        if not docs:
            return []
        pairs = [(query, doc.page_content) for doc in docs]
        scores = self._model.predict(pairs, batch_size=self._batch_size)
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[:top_k]]
