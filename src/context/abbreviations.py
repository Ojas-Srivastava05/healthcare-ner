"""Clinical abbreviation handling.

Two sources, used together:

* **In-text definitions** - the Schwartz & Hearst (2003) algorithm (via scispaCy's
  ``AbbreviationDetector``) finds "long form (SF)" pairs such as "chronic kidney disease (CKD)",
  so every later "CKD" in the note can be expanded with certainty.
* **A curated dictionary** (``lexicons.ABBREVIATIONS``) for the common short forms clinicians use
  without defining them (HTN, SOB, APAP, ...). Dictionary expansions are flagged as such because
  short forms are ambiguous ("PE" = pulmonary embolism or physical exam).
"""
from __future__ import annotations

from functools import lru_cache

from ..data.lexicons import ABBREVIATIONS

_UPPER = {k.upper(): v for k, v in ABBREVIATIONS.items()}


@lru_cache(maxsize=1)
def _nlp():
    import spacy
    from scispacy.abbreviation import AbbreviationDetector  # noqa: F401  (registers the factory)

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    nlp.add_pipe("abbreviation_detector")
    return nlp


def defined_abbreviations(text: str) -> dict[str, str]:
    """Short form -> long form for abbreviations defined in the text itself."""
    doc = _nlp()(text)
    return {abrv.text: abrv._.long_form.text for abrv in doc._.abbreviations}


def expand(mention: str, defined: dict[str, str] | None = None) -> tuple[str, str] | None:
    """Return ``(expansion, source)`` where source is ``"text"`` or ``"dictionary"``."""
    key = mention.strip()
    if defined and key in defined:
        return defined[key], "text"
    if key.upper() in _UPPER and (key.isupper() or len(key) <= 4):
        return _UPPER[key.upper()], "dictionary"
    return None


def find_abbreviations(text: str) -> list[dict]:
    """Every abbreviation token in the text with its expansion (used by the app's sidebar)."""
    import re

    defined = defined_abbreviations(text)
    out = []
    for m in re.finditer(r"\b[A-Za-z][A-Za-z0-9/]{1,6}\b", text):
        tok = m.group(0)
        if not (tok.isupper() or tok in defined):
            continue
        hit = expand(tok, defined)
        if hit:
            out.append({"text": tok, "start": m.start(), "end": m.end(), "expansion": hit[0], "source": hit[1]})
    return out


if __name__ == "__main__":
    t = "Patient with chronic kidney disease (CKD) and HTN. CKD stage 3. Complains of SOB; started APAP 500 mg."
    print(defined_abbreviations(t))
    print(find_abbreviations(t))
