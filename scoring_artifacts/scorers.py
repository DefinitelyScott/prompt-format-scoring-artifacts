"""Answer-matching strategies used to score model outputs against gold answers.

Each scorer takes a candidate string and a list of acceptable gold strings and
returns True/False. They are pure functions with no shared state, which makes
them trivial to unit-test and reason about.

The point of the project is that these four scorers disagree with each other on
the SAME outputs, and that disagreement -- not the model -- explains most of the
apparent gap between prompt formats.
"""
from __future__ import annotations

import re
from typing import Sequence

_ARTICLES = {"a", "an", "the"}
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def normalize(text: str) -> str:
    """Lowercase, strip punctuation to spaces, drop articles, collapse spaces.

    This is the standard "normalized exact match" preprocessing used by many QA
    benchmarks (e.g. SQuAD-style). Digits are preserved so numeric answers such
    as "100" survive unchanged.
    """
    lowered = text.lower()
    spaced = _NON_ALNUM.sub(" ", lowered)
    tokens = [t for t in spaced.split() if t not in _ARTICLES]
    return " ".join(tokens)


def exact_match(candidate: str, gold: Sequence[str]) -> bool:
    """Strict, case-sensitive string equality after trimming outer whitespace.

    This is the most conservative scorer. It fails on any surface-form
    difference: a trailing period, a stray article, or a wrapping sentence.
    """
    cand = candidate.strip()
    return any(cand == g.strip() for g in gold)


def normalized_match(candidate: str, gold: Sequence[str]) -> bool:
    """Equality after :func:`normalize` is applied to both sides."""
    cand = normalize(candidate)
    return any(cand == normalize(g) for g in gold)


def contains_match(candidate: str, gold: Sequence[str]) -> bool:
    """True if any normalized gold answer appears as a substring of the output.

    This is a deliberately permissive scorer. It rescues answers buried inside a
    sentence, but it also rewards outputs that merely *mention* the right token
    while concluding something wrong -- the classic false-positive failure mode.
    """
    cand = normalize(candidate)
    for g in gold:
        g_norm = normalize(g)
        if g_norm and g_norm in cand:
            return True
    return False


# --- answer-span extraction ------------------------------------------------
# Ordered list of independent patterns. Each is searched across the WHOLE string;
# we then keep the match that starts LATEST, since a final answer is usually near
# the end of a chain-of-thought response.
_SPAN_PATTERNS = [
    re.compile(r"final\s+answer\s*(?:is|:)\s*(.+?)\s*(?:[.\n]|$)", re.IGNORECASE),
    re.compile(r"(?:the\s+)?answer\s*(?:is|:)\s*(.+?)\s*(?:[.\n]|$)", re.IGNORECASE),
    re.compile(r"(?:therefore|thus|hence)[,:]?\s+(.+?)\s*(?:[.\n]|$)", re.IGNORECASE),
    re.compile(r"\bso[,:]\s+(.+?)\s*(?:[.\n]|$)", re.IGNORECASE),
    re.compile(r"=\s*([^=\n]+?)\s*(?:[.\n]|$)"),
]


def extract_answer_span(text: str) -> str:
    """Pull the final answer out of a (possibly wordy) response.

    Falls back to the last non-empty line when no answer marker is found, which
    is why this scorer is strong but not perfect: outputs that embed the answer
    mid-sentence with no marker slip through.
    """
    matches: list[tuple[int, str]] = []
    for pattern in _SPAN_PATTERNS:
        for m in pattern.finditer(text):
            span = m.group(1).strip()
            if span:
                matches.append((m.start(), span))
    if matches:
        matches.sort(key=lambda pair: pair[0])
        return matches[-1][1]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else text.strip()


def answer_span_match(candidate: str, gold: Sequence[str]) -> bool:
    """Extract the final answer span, then compare with normalized equality."""
    span = extract_answer_span(candidate)
    return normalized_match(span, gold)


# Public registry consumed by the analysis layer. Order is the reporting order.
SCORERS = {
    "exact": exact_match,
    "normalized": normalized_match,
    "contains": contains_match,
    "answer_span": answer_span_match,
}
