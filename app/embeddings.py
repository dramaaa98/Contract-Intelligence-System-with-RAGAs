from __future__ import annotations

from functools import lru_cache

from langchain_community.embeddings import HuggingFaceEmbeddings

from .config import Settings

# BAAI/bge-* models (except bge-m3) are trained asymmetrically: retrieval
# quality depends on prefixing queries with this instruction while leaving
# passages/documents unprefixed. See
# https://huggingface.co/BAAI/bge-base-en-v1.5 -- "for retrieval task that
# uses short queries to find long related documents... the documents/
# passages do not need to add the instruction." Plain HuggingFaceEmbeddings
# has no built-in instruction support (that's only on the separate
# HuggingFaceInstructEmbeddings wrapper), so without this the model would
# run but silently lose the retrieval quality it's actually tuned for.
_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _wants_bge_query_instruction(model_name: str) -> bool:
    name = model_name.lower()
    return "bge" in name and "m3" not in name


class _RetrievalHuggingFaceEmbeddings(HuggingFaceEmbeddings):
    """HuggingFaceEmbeddings that prefixes queries with the BGE retrieval
    instruction when the configured model wants it, leaving
    embed_documents (used when indexing chunks into Pinecone) untouched.
    Falls through to plain behavior for any other model name, so this is
    safe to use as the default embeddings class regardless of which model
    ends up configured.
    """

    def embed_query(self, text: str) -> list[float]:
        if _wants_bge_query_instruction(self.model_name):
            text = _BGE_QUERY_INSTRUCTION + text
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    return _RetrievalHuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    return get_embeddings(settings.embedding_model_name)