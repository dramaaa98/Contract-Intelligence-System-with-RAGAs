from __future__ import annotations

from collections import defaultdict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from .config import Settings
from .cuad_loader import CUADQAPair


def _tag_chunk_clause_types(chunk: Document, candidates: list[CUADQAPair]) -> list[str]:
    """Return the clause types whose annotated answer text actually falls
    inside this chunk.

    Previously every chunk inherited the *whole contract's* clause_types
    list verbatim (RecursiveCharacterTextSplitter.split_documents copies
    parent metadata onto every child unchanged), which meant nearly all
    ~41 CUAD categories on every single chunk regardless of content --
    since CUAD asks about every category per contract whether or not that
    contract actually contains the clause.

    Instead, check per chunk which specific answer spans (literal
    substrings of the contract text) actually landed inside it. If a span
    got split across a chunk boundary it won't match here -- that's the
    correct, conservative behavior: we only want to positively tag chunks
    that hold the clause's full text, not guess at partial matches.
    """
    matched: set[str] = set()
    content = chunk.page_content
    for qa in candidates:
        for answer in qa.answer_texts:
            if answer and answer in content:
                matched.add(qa.clause_type)
                break
    return sorted(matched)


def split_documents(
    docs: list[Document],
    settings: Settings,
    qa_pairs: list[CUADQAPair] | None = None,
) -> list[Document]:
    """
    Split contract documents into chunks.

    If `qa_pairs` is provided, each chunk's `clause_types` metadata is
    replaced with the precise clause type(s) that chunk's own text
    contains (derived from CUAD's annotated answer spans), and the
    original contract-wide list is preserved separately under
    `contract_clause_types` for reference. Without `qa_pairs`, chunks
    keep the inherited contract-level metadata as before.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
    )
    chunks = splitter.split_documents(docs)

    if not qa_pairs:
        return chunks

    qa_by_title: dict[str, list[CUADQAPair]] = defaultdict(list)
    for qa in qa_pairs:
        qa_by_title[qa.contract_title].append(qa)

    for chunk in chunks:
        title = chunk.metadata.get("contract_title")
        candidates = qa_by_title.get(title, [])
        chunk.metadata["contract_clause_types"] = chunk.metadata.get("clause_types", [])
        chunk.metadata["clause_types"] = _tag_chunk_clause_types(chunk, candidates)

    return chunks