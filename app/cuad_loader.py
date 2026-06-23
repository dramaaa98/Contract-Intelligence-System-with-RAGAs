"""
CUAD data layer.

Loading strategy (in priority order)
-------------------------------------
1. "zenodo"   – Download the official CUAD_v1.json (SQuAD-style) directly
                from the Atticus Project's permanent Zenodo archive
                (https://zenodo.org/records/4595826). This is the FULL
                dataset: 510 contracts, all 41 clause categories,
                13,000+ annotations. No HuggingFace `datasets` library
                version issues, since we just download + parse JSON.

2. "hf_parquet" – Load `alex-apostolo/filtered-cuad` from HuggingFace.
                This is a pre-converted Parquet mirror with the IDENTICAL
                schema, but filtered to 385 contracts / 12 clause
                categories (post-2002, B2B contracts only). Useful as a
                quick fallback if Zenodo is unreachable, or for fast
                local iteration.

3. "hf_script"  – Legacy path via `theatticusproject/cuad-qa`. Only works
                on `datasets<4.0` (script-based datasets were removed in
                4.0). Kept for completeness / older environments.

Common schema after parsing (SQuAD-style), regardless of source:
    id        – "{contract_filename}__{clause_type}_{idx}"
    title     – contract file stem
    context   – full contract text (long, repeated per Q&A pair)
    question  – "Highlight the parts … related to '{ClauseType}' …"
    answers   – {text: [str, ...], answer_start: [int, ...]}

We deduplicate by *contract* (field: title) so each contract's full text
becomes exactly ONE LangChain Document, preserving rich metadata. The
Q&A pairs are kept separately and used to build the RAGAS benchmark
automatically — no hand-crafted test set needed.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Official, permanent archive maintained by The Atticus Project.
# DOI: 10.5281/zenodo.4595826  (CUAD v1, all 510 contracts / 41 categories)
ZENODO_CUAD_ZIP_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "cuad"

# ── Clause type extraction ──────────────────────────────────────────────────
# CUAD questions look like:
#   'Highlight the parts (if any) of this contract related to "Governing Law"
#    that should be reviewed by a lawyer. ...'
_CLAUSE_RE = re.compile(r'"([^"]+)"')


def _extract_clause_type(question: str) -> str:
    m = _CLAUSE_RE.search(question)
    return m.group(1) if m else question[:60]


# ── Domain types ────────────────────────────────────────────────────────────

@dataclass
class CUADQAPair:
    question: str
    clause_type: str
    answer_texts: list[str]
    contract_title: str
    row_id: str


@dataclass
class CUADContract:
    title: str
    context: str
    clause_types: list[str] = field(default_factory=list)
    answered_clauses: int = 0
    total_clause_hits: int = 0
    qa_pairs: list[CUADQAPair] = field(default_factory=list)


# ── Shared aggregation logic ──────────────────────────────────────────────────

def _aggregate_rows(
    rows: list[dict],
    min_answered_clauses: int,
    max_contracts: int | None,
) -> tuple[list[Document], list[CUADQAPair]]:
    contracts: dict[str, CUADContract] = {}
    # Track which (title, context) pairs we've already concatenated, since a
    # contract may be split across multiple paragraphs/contexts in the
    # SQuAD-style source and we don't want to duplicate text.
    seen_contexts: dict[str, set[str]] = {}

    for row in rows:
        title: str = row["title"]
        context: str = row["context"]

        if title not in contracts:
            contracts[title] = CUADContract(title=title, context="")
            seen_contexts[title] = set()

        c = contracts[title]
        if context not in seen_contexts[title]:
            seen_contexts[title].add(context)
            c.context = f"{c.context}\n\n{context}" if c.context else context

        clause_type = _extract_clause_type(row["question"])
        if clause_type not in c.clause_types:
            c.clause_types.append(clause_type)

        answer_texts: list[str] = row["answers"]["text"]
        if answer_texts:
            c.answered_clauses += 1
            c.total_clause_hits += len(answer_texts)
            c.qa_pairs.append(
                CUADQAPair(
                    question=row["question"],
                    clause_type=clause_type,
                    answer_texts=answer_texts,
                    contract_title=title,
                    row_id=row["id"],
                )
            )

    logger.info("  -> %d unique contracts aggregated", len(contracts))

    filtered = [
        c for c in contracts.values() if c.answered_clauses >= min_answered_clauses
    ]
    logger.info(
        "  -> %d contracts kept (min_answered_clauses=%d)",
        len(filtered), min_answered_clauses,
    )

    if max_contracts is not None:
        filtered = filtered[:max_contracts]
        logger.info("  -> capped to %d contracts", len(filtered))

    docs: list[Document] = []
    all_qa: list[CUADQAPair] = []
    for c in filtered:
        docs.append(
            Document(
                page_content=c.context,
                metadata={
                    "source": "CUAD",
                    "contract_title": c.title,
                    "clause_types": sorted(c.clause_types),
                    "answered_clauses": c.answered_clauses,
                    "total_clause_hits": c.total_clause_hits,
                },
            )
        )
        all_qa.extend(c.qa_pairs)

    logger.info(
        "CUAD load complete: %d documents, %d Q&A pairs", len(docs), len(all_qa)
    )
    return docs, all_qa


# ── Loader 1: Zenodo (full 510 contracts / 41 categories) ────────────────────

def _flatten_squad_json(squad_data: dict) -> list[dict]:
    """Flatten the nested SQuAD-style structure into flat rows."""
    rows: list[dict] = []
    for article in squad_data["data"]:
        title = article["title"]
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                rows.append(
                    {
                        "id": qa["id"],
                        "title": title,
                        "context": context,
                        "question": qa["question"],
                        "answers": {
                            "text": [a["text"] for a in qa.get("answers", [])],
                            "answer_start": [
                                a["answer_start"] for a in qa.get("answers", [])
                            ],
                        },
                    }
                )
    return rows


def _download_with_requests(url: str, dest: Path) -> None:
    """Download a file using `requests`, following redirects and using a
    real User-Agent (Zenodo sometimes rejects bare urllib requests).
    Streams to disk and verifies content-type before keeping the file.
    """
    import requests

    headers = {"User-Agent": "Mozilla/5.0 (compatible; cuad-loader/1.0)"}
    with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "html" in content_type.lower():
            raise RuntimeError(
                f"Expected a zip file but got Content-Type='{content_type}' from {url}. "
                "Zenodo likely returned an error/redirect page instead of the file. "
                "Check that the URL is current, or download CUAD_v1.zip manually "
                "from https://zenodo.org/records/4595826 and place it at "
                f"{dest}"
            )
        tmp_path = dest.with_suffix(dest.suffix + ".part")
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
        if total and downloaded < total * 0.99:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Download incomplete: got {downloaded} of {total} expected bytes from {url}."
            )
        tmp_path.rename(dest)


def _load_from_zenodo(cache_dir: Path) -> list[dict]:
    import zipfile

    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "CUAD_v1.zip"
    json_path = cache_dir / "CUAD_v1.json"

    if not json_path.exists():
        if zip_path.exists() and not zipfile.is_zipfile(zip_path):
            logger.warning(
                "Found a corrupt/incomplete CUAD_v1.zip at %s — deleting and re-downloading.",
                zip_path,
            )
            zip_path.unlink()

        if not zip_path.exists():
            logger.info("Downloading CUAD_v1.zip from Zenodo (~190MB) ...")
            try:
                _download_with_requests(ZENODO_CUAD_ZIP_URL, zip_path)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to download CUAD_v1.zip from Zenodo: {exc}\n\n"
                    "Workaround: manually download the file from "
                    "https://zenodo.org/records/4595826 (look for 'CUAD_v1.zip' "
                    f"under Files), then place it at:\n  {zip_path}\n"
                    "and re-run the app — it will detect the existing file and skip "
                    "the download.\n\n"
                    "Alternatively, set CUAD_SOURCE=hf_parquet in your .env to use "
                    "the HuggingFace mirror instead (385 contracts / 12 categories, "
                    "no manual download needed)."
                ) from exc

        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError(
                f"Downloaded file at {zip_path} is not a valid zip archive. "
                "Delete it and retry, or download manually from "
                "https://zenodo.org/records/4595826"
            )

        logger.info("Extracting CUAD_v1.json ...")
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.endswith("CUAD_v1.json"):
                    with zf.open(name) as src, open(json_path, "wb") as dst:
                        dst.write(src.read())
                    break
        if not json_path.exists():
            raise FileNotFoundError(
                "CUAD_v1.json not found inside the downloaded zip archive."
            )

    logger.info("Parsing CUAD_v1.json ...")
    with open(json_path, encoding="utf-8") as f:
        squad_data = json.load(f)
    return _flatten_squad_json(squad_data)


# ── Loader 2: HuggingFace Parquet mirror (385 contracts / 12 categories) ─────

def _load_from_hf_parquet(split: str) -> list[dict]:
    from datasets import load_dataset  # type: ignore

    logger.info("Loading alex-apostolo/filtered-cuad (split=%s) from HuggingFace ...", split)
    raw = load_dataset("alex-apostolo/filtered-cuad", split=split)
    return list(raw)


# ── Loader 3: legacy HF script (datasets < 4.0 only) ──────────────────────────

def _load_from_hf_script(split: str) -> list[dict]:
    from datasets import load_dataset  # type: ignore

    logger.info("Loading theatticusproject/cuad-qa (split=%s) via legacy script ...", split)
    raw = load_dataset("theatticusproject/cuad-qa", split=split)
    return list(raw)


# ── Main entry point ──────────────────────────────────────────────────────────

def load_cuad(
    split: str = "train",
    max_contracts: int | None = None,
    min_answered_clauses: int = 1,
    source: str = "zenodo",
    cache_dir: Path | None = None,
) -> tuple[list[Document], list[CUADQAPair]]:
    """
    Load CUAD and return:
      - docs:     one LangChain Document per unique contract
      - qa_pairs: all answered Q&A pairs for RAGAS evaluation

    Parameters
    ----------
    split                 'train' or 'test'. Ignored for source='zenodo'
                           (the official JSON is not pre-split; we treat
                           it as one pool and 'split' has no effect).
    max_contracts         cap number of contracts (None = all)
    min_answered_clauses  only keep contracts with >=N answered labels
    source                'zenodo' (full 510/41, default) |
                           'hf_parquet' (385/12, fast & no script issues) |
                           'hf_script' (legacy, requires datasets<4.0)
    cache_dir             where to cache the Zenodo download
                           (default: ~/.cache/cuad)
    """
    cache_dir = cache_dir or DEFAULT_CACHE_DIR

    if source == "zenodo":
        rows = _load_from_zenodo(cache_dir)
    elif source == "hf_parquet":
        rows = _load_from_hf_parquet(split)
    elif source == "hf_script":
        rows = _load_from_hf_script(split)
    else:
        raise ValueError(
            f"Unknown source '{source}'. Use 'zenodo', 'hf_parquet', or 'hf_script'."
        )

    logger.info("  -> %d Q&A rows loaded (source=%s)", len(rows), source)
    return _aggregate_rows(rows, min_answered_clauses, max_contracts)