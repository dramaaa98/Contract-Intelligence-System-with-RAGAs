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
STRUCTURED_CLAUSE_TYPES = frozenset({
    "Document Name", "Agreement Date", "Effective Date",
    "Governing Law", "Expiration Date",
})

# How much of the contract's start to search. The title/date almost always
# appears in the preamble; searching the whole document risks matching an
# unrelated date deep in a termination or renewal clause instead.
_SEARCH_WINDOW = 3000

_TITLE_SEARCH_WINDOW = 500

_TITLE_RE = re.compile(
    r"(?:Exhibit\s+[\w.]+\s+)?"
    r"([A-Za-z][A-Za-z0-9 ,\.&\-/']{4,80}?"
    r"(?:AGREEMENT|Agreement|CONTRACT|Contract|LICENSE|License"
    r"|LEASE|Lease|ARRANGEMENT|Arrangement))"
    r"\s+(?=This\b|THIS\b|\(|dated\b|made\b|is\s+entered)",
)

_DATE_TRIGGER_RE = re.compile(
    r"(?:dated|entered into|made)(?:\s+effective)?"
    r"(?:\s+and\s+(?:entered into|made))?"
    r"\s+(?:as of|on)?\s*(?:this\s+)?"
    r"("
    r"(?:the\s+)?\d{1,2}\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)?\s+day\s+of\s+[A-Z][a-z]+,?\s+\d{4}"
    r"|[A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r")",
    re.IGNORECASE,
)


_CONTEXT_WINDOW_RADIUS = 150

_ORDINAL_TOKEN_RE = re.compile(r"(\d+)(st|nd|rd|th)\b", re.IGNORECASE)


def _fuzzy_ordinal_pattern(value: str) -> str:
    """Build a regex pattern matching `value` as-is, plus variants where
    PDF text-extraction inserted a stray space around an ordinal suffix
    -- "17th", "17 th", and "17t h" should all match. Non-ordinal
    substrings are matched literally (re.escape'd), so values with no
    ordinal in them (jurisdictions, titles) just become a plain literal
    search with no behavior change.
    """
    parts = []
    last = 0
    for m in _ORDINAL_TOKEN_RE.finditer(value):
        parts.append(re.escape(value[last:m.start()]))
        digit, suffix = m.group(1), m.group(2)
        # Tolerate a space before the suffix AND a space inside the
        # suffix's two letters -- these are independent artifacts and
        # either, both, or neither may be present in the source text.
        parts.append(
            re.escape(digit) + r"\s?"
            + re.escape(suffix[0]) + r"\s?" + re.escape(suffix[1])
        )
        last = m.end()
    parts.append(re.escape(value[last:]))
    return "".join(parts)


def _surrounding_context_at(full_text: str, match_start: int, match_len: int) -> str:
    """Return a window of real contract text surrounding a KNOWN match
    position, rather than re-searching for the value. Re-searching is
    unsafe: a jurisdiction name, date, or title fragment can legitimately
    appear elsewhere in the document (an address, an unrelated date
    reference), and a second independent search has no way to prefer
    the original clause's occurrence over that unrelated one."""
    start = max(0, match_start - _CONTEXT_WINDOW_RADIUS)
    end = min(len(full_text), match_start + match_len + _CONTEXT_WINDOW_RADIUS)
    return full_text[start:end].strip()

def extract_document_title(full_text: str) -> tuple[str, int, int] | None:
    
    window = full_text[:_TITLE_SEARCH_WINDOW]
    m = _TITLE_RE.search(window)
    if not m:
        return None
    title = m.group(1).strip()
    if len(title.split()) > 12:
        return None
    return title, m.start(1), len(m.group(1))

_SPLIT_ORDINAL_RE = re.compile(r"(\d)\s?(s\s?t|n\s?d|r\s?d|t\s?h)\b", re.IGNORECASE)


def _fix_split_ordinal(text: str) -> str:
    """Repair a PDF-extraction artifact where a space gets inserted inside
    an ordinal suffix's two letters -- '17t h' -> '17th', '1s t' -> '1st'.
    Without this, a correctly-matched date would still display the
    artifact verbatim in the final answer."""
    def _repl(m: re.Match) -> str:
        return m.group(1) + re.sub(r"\s+", "", m.group(2))
    return _SPLIT_ORDINAL_RE.sub(_repl, text)


def extract_agreement_date(full_text: str) -> tuple[str, int, int] | None:
    
    m = _DATE_TRIGGER_RE.search(full_text)
    if not m:
        return None
    raw = m.group(1)
    return _fix_split_ordinal(raw.strip()), m.start(1), len(raw)


_EFFECTIVE_DATE_RE = re.compile(
    r"effective\s*(?:date)?\s*(?:as of|on|is|:)?\s*(?:this\s+)?"
    r"("
    r"(?:the\s+)?\d{1,2}\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)?\s+day\s+of\s+[A-Z][a-z]+,?\s+\d{4}"
    r"|[A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r")",
    re.IGNORECASE,
)


def extract_effective_date(full_text: str) -> tuple[str, int, int] | None:
    
    window = full_text[:_SEARCH_WINDOW]
    m = _EFFECTIVE_DATE_RE.search(window)
    if m:
        raw = m.group(1)
        return _fix_split_ordinal(raw.strip()), m.start(1), len(raw)
    return extract_agreement_date(full_text)

_GOVERNING_LAW_RE = re.compile(
    r"(?i:govern(?:ed|ing)\s+by(?:\s+and\s+construed\s+in\s+accordance\s+with)?"
    r"\s+the\s+laws?\s+of\s+(?:the\s+)?(?:State\s+of\s+)?)"
    r"([A-Z][a-zA-Z]+(?:\s+(?:of\s+)?[A-Z][a-zA-Z]+)*)"
    r"(?=[,\.;\n]|\s+(?:without|excluding|applicable|and\b)|$)",
)


def extract_governing_law(full_text: str) -> tuple[str, int, int] | None:
    
    m = _GOVERNING_LAW_RE.search(full_text)
    if not m:
        return None
    return m.group(1).strip(), m.start(1), len(m.group(1))


_EXPIRATION_DATE_RE = re.compile(
    r"(?:shall\s+)?(?:expire|terminat\w*)\s+(?:on|as\s+of)\s+"
    r"("
    r"(?:the\s+)?\d{1,2}\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)?\s+day\s+of\s+[A-Z][a-z]+,?\s+\d{4}"
    r"|[A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r")",
    re.IGNORECASE,
)


def extract_expiration_date(full_text: str) -> tuple[str, int, int] | None:
    
    m = _EXPIRATION_DATE_RE.search(full_text)
    if not m:
        return None
    raw = m.group(1)
    return _fix_split_ordinal(raw.strip()), m.start(1), len(raw)

ANSWER_TEMPLATES = {
    "Document Name": "The name of this contract is {value}.",
    "Agreement Date": "This contract's agreement date is {value}.",
    "Effective Date": "This contract's effective date is {value}.",
    "Governing Law": "This contract is governed by the laws of {value}.",
    "Expiration Date": "This contract's expiration date is {value}.",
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
    text located at the extractor's own match position, not just the
    bare value repeated, so faithfulness has an actual passage to check
    the claim against -- and not a coincidental unrelated occurrence of
    the same value elsewhere in the document.
    """
    result = None
    if clause_type == "Document Name":
        result = extract_document_title(full_text)
    elif clause_type == "Agreement Date":
        result = extract_agreement_date(full_text)
    elif clause_type == "Effective Date":
        result = extract_effective_date(full_text)
    elif clause_type == "Governing Law":
        result = extract_governing_law(full_text)
    elif clause_type == "Expiration Date":
        result = extract_expiration_date(full_text)

    if not result:
        return None

    value, match_start, match_len = result
    answer_sentence = ANSWER_TEMPLATES[clause_type].format(value=value)
    context_snippet = _surrounding_context_at(full_text, match_start, match_len)
    return answer_sentence, context_snippet