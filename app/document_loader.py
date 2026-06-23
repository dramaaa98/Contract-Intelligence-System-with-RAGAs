from __future__ import annotations

import os
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    Docx2txtLoader,
)
from langchain_core.documents import Document


_LOADERS: dict[str, type] = {
    "**/*.txt": TextLoader,
    "**/*.md": UnstructuredMarkdownLoader,
    "**/*.pdf": PyPDFLoader,
    "**/*.docx": Docx2txtLoader,
}


def load_from_directory(directory: str) -> list[Document]:
    docs: list[Document] = []
    for glob_pattern, loader_cls in _LOADERS.items():
        try:
            loader = DirectoryLoader(
                directory,
                glob=glob_pattern,
                loader_cls=loader_cls,
                silent_errors=True,
            )
            docs.extend(loader.load())
        except Exception:
            pass
    return docs


def load_from_path(path: str) -> list[Document]:
    p = Path(path)
    if p.is_dir():
        return load_from_directory(str(p))
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(p)).load()
    if suffix == ".docx":
        return Docx2txtLoader(str(p)).load()
    if suffix in {".md"}:
        return UnstructuredMarkdownLoader(str(p)).load()
    return TextLoader(str(p), encoding="utf-8").load()
