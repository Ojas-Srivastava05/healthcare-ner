"""Level 1 - rules and dictionaries with a spaCy ``EntityRuler``.

Two variants:

* ``rules-lexicon``: curated word lists (``src/data/lexicons.py``) + dosage patterns + a
  patient-name heuristic. No training data is used.
* ``rules-traindict``: additionally adds every entity mention seen at least twice in the
  training set, i.e. the classic "dictionary lookup" baseline.
"""
from __future__ import annotations

from collections import Counter

import spacy
from spacy.tokens import Doc

from ..data.lexicons import ABBREVIATIONS, DISEASES, DRUGS, SYMPTOMS
from ..tagging import spans_from_tags, tags_from_spans

UNITS = ["mg", "g", "mcg", "μg", "ug", "ml", "l", "units", "unit", "iu", "meq", "mmol", "ng", "mg/kg", "%"]
PER_UNITS = ["kg", "m2", "min", "day", "d", "h", "hr", "hour", "dose", "week"]
TITLES = {"mr", "mrs", "ms", "miss", "dr", "patient", "pt"}
NAME_FOLLOWERS = {
    "was", "is", "has", "had", "presented", "presents", "reports", "reported", "complained", "complains",
    "denies", "took", "returned", "tolerated", "experienced", "developed", "came", ",", "'s", "'", ":",
}


def _dosage_patterns() -> list[dict]:
    num = {"LIKE_NUM": True}
    unit = {"LOWER": {"IN": UNITS}}
    return [
        {"label": "DOSAGE", "pattern": [num, unit, {"ORTH": "/"}, {"LOWER": {"IN": PER_UNITS}}, {"ORTH": "/"}, {"LOWER": {"IN": PER_UNITS}}]},
        {"label": "DOSAGE", "pattern": [num, unit, {"ORTH": "/"}, {"LOWER": {"IN": PER_UNITS}}]},
        {"label": "DOSAGE", "pattern": [num, unit]},
        {"label": "DOSAGE", "pattern": [num, {"ORTH": "."}, {"IS_DIGIT": True}, unit]},
    ]


def _phrase_patterns(terms: dict[str, str]) -> list[dict]:
    from ..tagging import tokenize

    pats = []
    for term, label in terms.items():
        toks = [t for t, _, _ in tokenize(term)]
        pats.append({"label": label, "pattern": [{"LOWER": t.lower()} for t in toks]})
    return pats


class RuleNER:
    def __init__(self, use_train_dict: bool = False, train_records: list[dict] | None = None, min_count: int = 2):
        self.nlp = spacy.blank("en")
        ruler = self.nlp.add_pipe("entity_ruler", config={"phrase_matcher_attr": "LOWER", "overwrite_ents": True})
        terms: dict[str, str] = {}
        terms.update({d: "MEDICATION" for d in DRUGS})
        terms.update({d: "DISEASE" for d in DISEASES})
        terms.update({s: "SYMPTOM" for s in SYMPTOMS})
        for abbr, full in ABBREVIATIONS.items():
            label = terms.get(full)
            if label:
                terms[abbr] = label
        if use_train_dict and train_records:
            counts: Counter = Counter()
            for r in train_records:
                for s, e, t in spans_from_tags(r["tags"]):
                    if t in ("PATIENT", "DOSAGE"):
                        continue
                    text = " ".join(r["tokens"][s:e])
                    if len(text) >= 3:
                        counts[(text.lower(), t)] += 1
            best: dict[str, tuple[str, int]] = {}
            for (text, t), c in counts.items():
                if c >= min_count and (text not in best or c > best[text][1]):
                    best[text] = (t, c)
            for text, (t, _) in best.items():
                terms.setdefault(text, t)
        ruler.add_patterns(_dosage_patterns() + _phrase_patterns(terms))
        self.known_terms = {t.lower() for t in terms}

    def _names(self, tokens: list[str], taken: list[bool]) -> list[tuple[int, int, str]]:
        spans = []
        i, n = 0, len(tokens)
        while i < n:
            starts_after_title = i > 0 and tokens[i - 1].lower().rstrip(".") in TITLES or (
                i > 1 and tokens[i - 1] == "." and tokens[i - 2].lower() in TITLES)
            j = i
            while j < n and j - i < 3 and tokens[j].isalpha() and tokens[j][:1].isupper() and tokens[j][1:].islower() \
                    and tokens[j].lower() not in self.known_terms and tokens[j].lower() not in TITLES and not taken[j]:
                j += 1
            length = j - i
            follows = j < n and tokens[j].lower() in NAME_FOLLOWERS
            if length >= 1 and (starts_after_title or (length >= 2 and follows)):
                spans.append((i, j, "PATIENT"))
                i = j
            else:
                i += 1
        return spans

    def predict_one(self, tokens: list[str]) -> list[str]:
        doc = self.nlp(Doc(self.nlp.vocab, words=tokens))
        spans = [(e.start, e.end, e.label_) for e in doc.ents]
        taken = [False] * len(tokens)
        for s, e, _ in spans:
            for k in range(s, e):
                taken[k] = True
        spans += self._names(tokens, taken)
        return tags_from_spans(len(tokens), spans)

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        return [self.predict_one(t) for t in batch]


if __name__ == "__main__":
    from ..evaluate import evaluate_model
    from ..io_utils import load_split

    evaluate_model("L1-rules-lexicon", RuleNER().predict, extra={"level": 1, "family": "rules"})
    evaluate_model(
        "L1-rules-traindict",
        RuleNER(use_train_dict=True, train_records=load_split("train")).predict,
        extra={"level": 1, "family": "rules"},
    )
