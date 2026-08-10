"""
Heuristic extraction for CUAD clause types that are a poor fit for semantic
retrieval: administrative facts (a document's title, its date) that appear
once, near the top of a contract, with almost no distinguishing semantic
content for an embedding model to match against a natural-language question.

Every retrieval-side experiment in this pipeline (chunk size, embedding
model, contract-scoping, tokenization) left these clause types stuck at
0.0 recall -- scoping fixed cross-contract confusion for substantive
clauses, but these were never a retrieval-ranking problem to begin with.
This operates on the FULL, unchunked contract text instead, since the
answer is almost always in the first page or two, and chunk boundaries
only get in the way here.

Best-effort regex heuristics, not a robust parser -- returns None (falls
back to normal RAG retrieval) rather than guessing when nothing confident
is found.
"""

from __future__ import annotations

import re

# Clause types handled by this module instead of semantic retrieval.
STRUCTURED_CLAUSE_TYPES = frozenset({"Document Name", "Agreement Date", "Effective Date"})

# How much of the contract's start to search. The title/date almost always
# appears in the preamble; searching the whole document risks matching an
# unrelated date deep in a termination or renewal clause instead.
_SEARCH_WINDOW = 3000

_TITLE_SEARCH_WINDOW = 500

_TITLE_RE = re.compile(
    r"(?:Exhibit\s+[\w.]+\s+)?"
    r"([A-Z][A-Z0-9 ,\.&\-/']{4,80}?"
    r"(?:AGREEMENT|CONTRACT|LICENSE|LEASE|ARRANGEMENT))"
    r"\s+(?=This\b|THIS\b|\(|dated\b|made\b|is\s+entered)",
)

_DATE_TRIGGER_RE = re.compile(
    r"(?:dated|entered into|made)(?:\s+and\s+(?:entered into|made))?"
    r"\s+(?:as of|on)?\s*(?:this\s+)?"
    r"("
    r"(?:the\s+)?\d{1,2}\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)?\s+day\s+of\s+[A-Z][a-z]+,?\s+\d{4}"
    r"|[A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r")",
    re.IGNORECASE,
)


_CONTEXT_WINDOW_RADIUS = 150


def _surrounding_context(full_text: str, matched_value: str) -> str:
    """Return a window of real contract text surrounding a matched value,
    instead of just the bare extracted fact. Faithfulness scoring needs an
    actual passage to check a claim against -- a context that's just the
    same short string as the answer gives it nothing to work with."""
    window = full_text[:_SEARCH_WINDOW]
    idx = window.find(matched_value)
    if idx == -1:
        return matched_value
    start = max(0, idx - _CONTEXT_WINDOW_RADIUS)
    end = min(len(window), idx + len(matched_value) + _CONTEXT_WINDOW_RADIUS)
    return window[start:end].strip()


def extract_document_title(full_text: str) -> str | None:
    """Best-effort extraction of a contract's title from its own text.

    Looks for an all-caps (or mostly-caps) run of words ending in a
    common agreement-type word, near the start of the document, followed
    by a natural transition into the recital sentence ("This Agreement
    is...", an opening parenthetical, etc). Does not require the title to
    be on its own line -- CUAD's context text is frequently one
    continuous run with no real line breaks preserved from the source
    PDF. Returns the first match, or None if nothing confident is found.
    """
    window = full_text[:_TITLE_SEARCH_WINDOW]
    m = _TITLE_RE.search(window)
    if not m:
        return None
    title = m.group(1).strip()
    # Guard against matching a mid-sentence fragment that happens to be
    # capitalized (e.g. a defined term) -- require it to look like a
    # standalone heading (allow trailing punctuation only).
    if len(title.split()) > 12:
        return None
    return title


_SPLIT_ORDINAL_RE = re.compile(r"(\d)\s?(s\s?t|n\s?d|r\s?d|t\s?h)\b", re.IGNORECASE)


def _fix_split_ordinal(text: str) -> str:
    """Repair a PDF-extraction artifact where a space gets inserted inside
    an ordinal suffix's two letters -- '17t h' -> '17th', '1s t' -> '1st'.
    Without this, a correctly-matched date would still display the
    artifact verbatim in the final answer."""
    def _repl(m: re.Match) -> str:
        return m.group(1) + re.sub(r"\s+", "", m.group(2))
    return _SPLIT_ORDINAL_RE.sub(_repl, text)


def extract_agreement_date(full_text: str) -> str | None:
    """Best-effort extraction of a contract's execution/effective date.

    Looks for common preamble phrasing ("entered into as of...", "dated
    this...", etc.) followed by a date in one of a few common formats,
    within the document's opening section. Returns the matched date
    string as written, or None if nothing confident is found.
    """
    window = full_text[:_SEARCH_WINDOW]
    m = _DATE_TRIGGER_RE.search(window)
    if not m:
        return None
    return _fix_split_ordinal(m.group(1).strip())


_EFFECTIVE_DATE_RE = re.compile(
    r"effective\s*(?:date)?\s*(?:as of|on|is|:)?\s*(?:this\s+)?"
    r"("
    r"(?:the\s+)?\d{1,2}\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)?\s+day\s+of\s+[A-Z][a-z]+,?\s+\d{4}"
    r"|[A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r")",
    re.IGNORECASE,
)


def extract_effective_date(full_text: str) -> str | None:
    """Best-effort extraction of a contract's effective date.

    Tries phrasing that explicitly says "effective" first (some contracts
    distinguish a separate effective date from the signing date). Falls
    back to the general agreement-date pattern if no explicit "effective"
    phrasing is found, since many contracts use the same date for both
    and CUAD's own annotations sometimes conflate the two clause types.
    """
    window = full_text[:_SEARCH_WINDOW]
    m = _EFFECTIVE_DATE_RE.search(window)
    if m:
        return _fix_split_ordinal(m.group(1).strip())
    return extract_agreement_date(full_text)


ANSWER_TEMPLATES = {
    "Document Name": "The name of this contract is {value}.",
    "Agreement Date": "This contract's agreement date is {value}.",
    "Effective Date": "This contract's effective date is {value}.",
}


def extract_structured_field(
    clause_type: str, full_text: str
) -> tuple[str, str] | None:
    """Dispatch to the right extractor for a given clause_type.

    Returns (answer_sentence, context_snippet) or None if this
    clause_type isn't handled by this module, or nothing confident was
    found. answer_sentence is a full sentence (not a bare fact) since
    RAGAS's faithfulness and answer_relevancy metrics both work by
    decomposing the answer / generating reverse questions from it --
    techniques that need subject-predicate sentence structure to work
    correctly, and score poorly on a bare noun phrase or date even when
    it's factually correct. context_snippet is real surrounding contract
    text, not just the bare value repeated, so faithfulness has an actual
    passage to check the claim against.
    """
    value = None
    if clause_type == "Document Name":
        value = extract_document_title(full_text)
    elif clause_type == "Agreement Date":
        value = extract_agreement_date(full_text)
    elif clause_type == "Effective Date":
        value = extract_effective_date(full_text)

    if not value:
        return None

    answer_sentence = ANSWER_TEMPLATES[clause_type].format(value=value)
    context_snippet = _surrounding_context(full_text, value)
    return answer_sentence, context_snippet