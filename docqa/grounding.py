"""Numeric grounding: every number in an answer sentence must appear in a passage that sentence cites.

Wrong figures are the most damaging RAG error, and checking them needs no LLM:
- The answer is split into sentences (on . ! ? followed by a space and not a lowercase letter, and
  on line breaks). Numbered or bulleted list markers ("1.", "2)", "-") are not figures and are
  removed first. A sentence made only of citation markers ("[2]") belongs to the sentence before it.
- Numbers are compared by value, not by format: "$1,200", "1200" and "1,200.00" are all 1200;
  "4%" and "4 percent" are both 4. Units are not compared.
- A sentence's numbers are looked up only in the passages it validly cites. A number in a
  sentence that cites nothing valid is unsupported (the prompt requires a citation per fact).
- Citation markers themselves ("[1]") are not numbers to check. Refusals have no numbers.
Not handled: numbers written as words ("thirty days") and scaled forms ("$1.2 million").
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

# "[3]" (unchanged), or a group of positive integers "[1, 2]"; "[1,000]" is a number, not a group
_CITE_RE = re.compile(r"\[(\d+|[1-9]\d*(?:[ \t]*,[ \t]*[1-9]\d*)+)\]")


def cited_numbers(text: str) -> list[int]:
    """Every number in the citation markers of `text`, in order: "[1, 2] ... [4]" gives [1, 2, 4].

    A marker is a bracket holding only integers separated by commas (spaces allowed around them);
    "[2026 edition]", "[1.5]", "[]", "[1,]" and "[1,000]" are not markers.
    """
    return [int(n) for group in _CITE_RE.findall(text) for n in group.split(",")]


_NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?![a-z])|\n+")  # "e.g. the 5th" stays one sentence
_LIST_MARKER_RE = re.compile(r"^[ \t]*(?:\d+[.)]|[-*\u2022])[ \t]+", re.MULTILINE)


def normalize_number(token: str) -> str:
    """Canonical value of a numeric token: "1,200.00" -> "1200", "0.50" -> "0.5"."""
    try:
        value = Decimal(token.replace(",", ""))
    except InvalidOperation:
        return token
    text = format(value.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def find_numbers(text: str) -> list[str]:
    """Numeric tokens as written in the text, excluding citation markers like [3]."""
    return _NUM_RE.findall(_CITE_RE.sub(" ", text))


def number_values(text: str) -> set[str]:
    return {normalize_number(t) for t in find_numbers(text)}


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for part in (p.strip() for p in _SENT_SPLIT_RE.split(_LIST_MARKER_RE.sub("", text))):
        if not part:
            continue
        if sentences and not _CITE_RE.sub("", part).strip(" .!?"):
            sentences[-1] = f"{sentences[-1]} {part}"  # trailing "[2]" after the period
        else:
            sentences.append(part)
    return sentences


def unsupported_numbers(text: str, passages: dict[int, str]) -> list[str]:
    """Numbers (as written) in sentences of `text` that none of the sentence's cited passages contain.

    `passages` maps a valid citation number to its passage text; other citation numbers are ignored.
    """
    missing: list[str] = []
    for sentence in split_sentences(text):
        cited = set(cited_numbers(sentence)) & passages.keys()
        found: set[str] = set().union(*(number_values(passages[n]) for n in cited)) if cited else set()
        for token in find_numbers(sentence):
            if normalize_number(token) not in found and token not in missing:
                missing.append(token)
    return missing
