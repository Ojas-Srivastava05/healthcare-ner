"""Medication-dosage relation extraction: which DOSAGE belongs to which MEDICATION?

* ``rule_link``     - each dosage attaches to the nearest medication (a following medication wins when
                      the pattern is "<dose> of <drug>"), within 12 tokens.
* ``LearnedLinker`` - a pairwise classifier over every (dosage, medication) pair in a sentence, with
                      distance/order/intervening-token features; each dosage keeps its best-scoring
                      medication if the probability is above 0.5 (a simple global constraint).

Evaluation uses gold entity spans, so it measures linking only (end-to-end numbers come from the
pipeline in ``structured_output.py``).
"""
from __future__ import annotations

import json

from ..config import MODELS_DIR, RESULTS_DIR
from ..io_utils import load_split
from ..tagging import spans_from_tags

Pair = tuple[tuple[int, int], tuple[int, int]]


def _ents(spans, typ):
    return [(s, e) for s, e, t in spans if t == typ]


def rule_link(tokens: list[str], spans: list[tuple[int, int, str]], max_dist: int = 12) -> list[Pair]:
    meds, out = _ents(spans, "MEDICATION"), []
    for ds, de in _ents(spans, "DOSAGE"):
        if de < len(tokens) and tokens[de].lower() == "of":
            nxt = [m for m in meds if m[0] in (de + 1, de + 2)]
            if nxt:
                out.append(((ds, de), nxt[0]))
                continue
        best, best_d = None, max_dist + 1
        for ms, me in meds:
            d = ds - me if me <= ds else ms - de + 0.5   # prefer the preceding drug on ties
            if 0 <= d < best_d:
                best, best_d = (ms, me), d
        if best:
            out.append(((ds, de), best))
    return out


def pair_features(tokens, spans, dose, med) -> dict:
    (ds, de), (ms, me) = dose, med
    before = me <= ds
    lo, hi = (me, ds) if before else (de, ms)
    between = [t.lower() for t in tokens[lo:hi]]
    meds, doses = _ents(spans, "MEDICATION"), _ents(spans, "DOSAGE")
    dist = max(0, hi - lo)
    rank = sorted(meds, key=lambda m: abs((m[0] + m[1]) / 2 - (ds + de) / 2)).index(med)
    return {
        "dist": dist, "dist_le1": float(dist <= 1), "dist_le3": float(dist <= 3), "before": float(before),
        "meds_between": sum(lo <= m[0] < hi for m in meds), "doses_between": sum(lo <= d[0] < hi for d in doses),
        "of_between": float("of" in between), "comma_between": float("," in between),
        "and_between": float("and" in between), "semi_between": float(";" in between or "." in between),
        "paren_between": float("(" in between or ")" in between), "rank": rank, "is_nearest": float(rank == 0),
        "n_meds": len(meds), "n_doses": len(doses),
    }


class LearnedLinker:
    def _pairs(self, r):
        spans = spans_from_tags(r["tags"])
        gold = {(tuple(d), tuple(m)) for d, m in r.get("relations", [])}
        for d in _ents(spans, "DOSAGE"):
            for m in _ents(spans, "MEDICATION"):
                yield spans, d, m, (d, m) in gold

    def fit(self, records):
        from sklearn.ensemble import HistGradientBoostingClassifier

        X, y = [], []
        for r in records:
            for spans, d, m, lab in self._pairs(r):
                X.append(list(pair_features(r["tokens"], spans, d, m).values()))
                y.append(int(lab))
        self.clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(X, y)
        return self

    def __call__(self, tokens, spans) -> list[Pair]:
        out = []
        meds = _ents(spans, "MEDICATION")
        for d in _ents(spans, "DOSAGE"):
            if not meds:
                break
            X = [list(pair_features(tokens, spans, d, m).values()) for m in meds]
            p = self.clf.predict_proba(X)[:, 1]
            i = int(p.argmax())
            if p[i] > 0.5:
                out.append((d, meds[i]))
        return out

    def save(self, path=None):
        import pickle

        (path or MODELS_DIR / "relation_gbm.pkl").write_bytes(pickle.dumps(self.clf))

    @classmethod
    def load(cls, path=None):
        import pickle

        obj = cls()
        obj.clf = pickle.loads((path or MODELS_DIR / "relation_gbm.pkl").read_bytes())
        return obj


def score(records, linker) -> dict:
    tp = fp = fn = 0
    for r in records:
        spans = spans_from_tags(r["tags"])
        gold = {(tuple(d), tuple(m)) for d, m in r.get("relations", [])}
        pred = set(linker(r["tokens"], spans))
        tp, fp, fn = tp + len(pred & gold), fp + len(pred - gold), fn + len(gold - pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(rc, 3), "f1": round(2 * p * rc / (p + rc), 3) if p + rc else 0.0,
            "n_gold": tp + fn}


def evaluate() -> dict:
    train = [r for r in load_split("train") if r["source"] in ("maccrobat", "synthetic")]
    learned = LearnedLinker().fit(train)
    learned.save()
    report = {}
    for split in ("test_maccrobat", "test_synthetic", "test_gold"):
        recs = [r for r in load_split(split) if "DOSAGE" in {t for _, _, t in spans_from_tags(r["tags"])}]
        report[split] = {"rule": score(recs, rule_link), "learned_gbm": score(recs, learned)}
    (RESULTS_DIR / "relation_eval.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    for split, r in evaluate().items():
        print(split, r)
