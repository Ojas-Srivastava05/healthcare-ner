"""BIO tagging helpers and a deterministic offset-preserving tokenizer."""
from __future__ import annotations

import re
from typing import Iterable

# Words, numbers with decimals/commas, and single punctuation characters.
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[A-Za-z\u00C0-\u024F\u0370-\u03FF]+(?:'[A-Za-z]+)?|\S")


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """Split text into ``(token, start_char, end_char)`` triples."""
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def spans_from_tags(tags: list[str]) -> list[tuple[int, int, str]]:
    """Convert BIO tags into ``(start, end_exclusive, type)`` spans.

    An ``I-X`` that does not continue an ``X`` span starts a new span (the lenient
    convention used by seqeval's default mode).
    """
    spans: list[tuple[int, int, str]] = []
    start, etype = None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        if tag == "O" or tag.startswith("B-") or (tag.startswith("I-") and tag[2:] != etype):
            if start is not None:
                spans.append((start, i, etype))
                start, etype = None, None
            if tag != "O":
                start, etype = i, tag[2:]
    return spans


def tags_from_spans(n_tokens: int, spans: Iterable[tuple[int, int, str]]) -> list[str]:
    tags = ["O"] * n_tokens
    for start, end, etype in spans:
        if start >= end:
            continue
        tags[start] = f"B-{etype}"
        for i in range(start + 1, end):
            tags[i] = f"I-{etype}"
    return tags


def char_spans_to_token_spans(
    tokens: list[tuple[str, int, int]], char_spans: Iterable[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    """Map character spans onto token spans; overlapping spans keep the longest one."""
    out: list[tuple[int, int, str]] = []
    taken = [False] * len(tokens)
    for cs, ce, etype in sorted(char_spans, key=lambda s: -(s[1] - s[0])):
        idx = [i for i, (_, ts, te) in enumerate(tokens) if ts < ce and te > cs]
        if not idx:
            continue
        s, e = idx[0], idx[-1] + 1
        if any(taken[s:e]):
            continue
        for i in range(s, e):
            taken[i] = True
        out.append((s, e, etype))
    return sorted(out)


def restrict_tags(tags: list[str], allowed: Iterable[str]) -> list[str]:
    allowed = set(allowed)
    return [t if t == "O" or t[2:] in allowed else "O" for t in tags]


def repair_bio(tags: list[str]) -> list[str]:
    """Turn orphan ``I-X`` tags into ``B-X`` so every output is valid BIO."""
    return tags_from_spans(len(tags), spans_from_tags(tags))
