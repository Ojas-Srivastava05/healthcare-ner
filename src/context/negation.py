"""Assertion status of each entity: negated / family / hypothetical / none.

Three implementations, basic to expert:

* ``negex_window``  - NegEx-style: a trigger word within 5 tokens before the entity (Chapman et al., 2001).
* ``context``       - medspaCy ConText with its default rule set (Harkema et al., 2009): triggers have a
                      direction and a scope that ends at termination terms ("but", "however", ...).
* ``context+``      - ConText plus our extra rules (family members, "rule out", "concern for", ...).

``evaluate()`` scores all three against the gold and synthetic context labels, using gold entity spans so
the score isolates the assertion step from NER errors. MACCROBAT (human POLARITY labels, all splits -
these are rules, so no training data is used) is the independent check; it has no family labels.
"""
from __future__ import annotations

import json
from collections import Counter

from ..config import MODELS_DIR, RESULTS_DIR
from ..io_utils import load_split
from ..tagging import spans_from_tags

LABELS = ["negated", "family", "hypothetical"]
CONTEXT_TYPES = {"DISEASE", "SYMPTOM", "MEDICATION"}

NEG_TRIGGERS = {"no", "not", "denies", "denied", "deny", "without", "negative", "absent", "free", "never", "none"}
FAM_TRIGGERS = {"mother", "father", "sister", "brother", "sibling", "aunt", "uncle", "grandmother", "grandfather",
                "family", "mom", "dad", "son", "daughter", "parents", "cousin"}
HYP_TRIGGERS = {"if", "suspected", "possible", "possibly", "probable", "rule", "r/o", "concern", "risk", "monitor",
                "should", "watch", "suspect", "query", "?", "consider", "unless"}

EXTRA_RULES = [
    ("sibling", "FAMILY", "BIDIRECTIONAL"), ("grandmother", "FAMILY", "BIDIRECTIONAL"),
    ("grandfather", "FAMILY", "BIDIRECTIONAL"), ("aunt", "FAMILY", "BIDIRECTIONAL"), ("uncle", "FAMILY", "BIDIRECTIONAL"),
    ("cousin", "FAMILY", "BIDIRECTIONAL"), ("runs in the family", "FAMILY", "BACKWARD"),
    ("family history of", "FAMILY", "FORWARD"), ("fh of", "FAMILY", "FORWARD"),
    ("rule out", "POSSIBLE_EXISTENCE", "FORWARD"), ("r/o", "POSSIBLE_EXISTENCE", "FORWARD"),
    ("concern for", "POSSIBLE_EXISTENCE", "FORWARD"), ("suspected", "POSSIBLE_EXISTENCE", "FORWARD"),
    ("query", "POSSIBLE_EXISTENCE", "FORWARD"), ("at risk of", "HYPOTHETICAL", "FORWARD"),
    ("return if", "HYPOTHETICAL", "FORWARD"), ("watch for", "HYPOTHETICAL", "FORWARD"),
    ("monitor for", "HYPOTHETICAL", "FORWARD"), ("in case of", "HYPOTHETICAL", "FORWARD"),
    ("denies", "NEGATED_EXISTENCE", "FORWARD"), ("negative for", "NEGATED_EXISTENCE", "FORWARD"),
    ("no evidence of", "NEGATED_EXISTENCE", "FORWARD"), ("no signs of", "NEGATED_EXISTENCE", "FORWARD"),
    ("free of", "NEGATED_EXISTENCE", "FORWARD"), ("was ruled out", "NEGATED_EXISTENCE", "BACKWARD"),
]


def negex_window(tokens: list[str], spans: list[tuple[int, int, str]], window: int = 5) -> list[str | None]:
    out = []
    for s, e, _ in spans:
        before = {t.lower() for t in tokens[max(0, s - window):s]}
        after = {t.lower() for t in tokens[e:e + 3]}
        if before & FAM_TRIGGERS or after & FAM_TRIGGERS:
            out.append("family")
        elif before & NEG_TRIGGERS:
            out.append("negated")
        elif before & HYP_TRIGGERS:
            out.append("hypothetical")
        else:
            out.append(None)
    return out


class ConTextAnnotator:
    def __init__(self, extended: bool = True):
        import medspacy  # noqa: F401  (registers the factory)
        import spacy
        from medspacy.context import ConTextRule

        self.nlp = spacy.blank("en")
        self.sentencizer = self.nlp.add_pipe("sentencizer")
        self.context = self.nlp.add_pipe("medspacy_context")
        if extended:
            self.context.add([ConTextRule(lit, cat, direction=d) for lit, cat, d in EXTRA_RULES])

    def __call__(self, tokens: list[str], spans: list[tuple[int, int, str]]) -> list[str | None]:
        from spacy.tokens import Doc, Span

        if not tokens:
            return []
        doc = self.sentencizer(Doc(self.nlp.vocab, words=tokens))
        doc.ents = [Span(doc, s, e, label=t) for s, e, t in spans]
        doc = self.context(doc)
        by_span = {(ent.start, ent.end): ent for ent in doc.ents}
        out = []
        for s, e, _ in spans:
            ent = by_span[(s, e)]
            if ent._.is_family:
                out.append("family")
            elif ent._.is_negated:
                out.append("negated")
            elif ent._.is_hypothetical or ent._.is_uncertain:
                out.append("hypothetical")
            else:
                out.append(None)
        return out


class LearnedAssertion:
    """Logistic regression over position-tagged context words and ConText trigger flags."""

    def __init__(self):
        self.ctx = ConTextAnnotator(extended=True)

    def _features(self, tokens, spans):
        ctx = self.ctx(tokens, spans)
        feats = []
        for (s, e, t), c in zip(spans, ctx):
            f = {f"type={t}": 1, f"context={c}": 1, f"negex={negex_window(tokens, [(s, e, t)])[0]}": 1}
            for i in range(max(0, s - 8), s):
                w = tokens[i].lower()
                f[f"L:{w}"] = 1
                f[f"L{min(s - i, 4)}:{w}"] = 1
            for i in range(e, min(len(tokens), e + 4)):
                f[f"R:{tokens[i].lower()}"] = 1
            for i in range(s, e):
                f[f"in:{tokens[i].lower()}"] = 1
            feats.append(f)
        return feats

    def _collect(self, records):
        X, y = [], []
        for r in records:
            spans = [sp for sp in spans_from_tags(r["tags"]) if sp[2] in CONTEXT_TYPES]
            if not spans:
                continue
            gold = {(s, e): lab for s, e, lab in r.get("context", [])}
            X += self._features(r["tokens"], spans)
            y += [gold.get((s, e)) or "none" for s, e, _ in spans]
        return X, y

    def fit(self, records):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression

        X, y = self._collect(records)
        self.vec = DictVectorizer()
        self.clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(self.vec.fit_transform(X), y)
        return self

    def save(self, path=None):
        import pickle

        path = path or MODELS_DIR / "assertion_lr.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"vec": self.vec, "clf": self.clf}))

    @classmethod
    def load(cls, path=None):
        import pickle

        obj = cls()
        state = pickle.loads((path or MODELS_DIR / "assertion_lr.pkl").read_bytes())
        obj.vec, obj.clf = state["vec"], state["clf"]
        return obj

    def __call__(self, tokens, spans):
        if not spans:
            return []
        pred = self.clf.predict(self.vec.transform(self._features(tokens, spans)))
        return [None if p == "none" else p for p in pred]


def _prf(gold: list, pred: list) -> dict:
    res = {}
    for lab in LABELS:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        res[lab] = {"precision": round(pr, 3), "recall": round(rc, 3),
                    "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0, "support": tp + fn}
    res["accuracy"] = round(sum(g == p for g, p in zip(gold, pred)) / max(1, len(gold)), 3)
    present = [lab for lab in LABELS if res[lab]["support"]] or LABELS
    res["macro_f1"] = round(sum(res[lab]["f1"] for lab in present) / len(present), 3)
    return res


def evaluate() -> dict:
    systems = {"negex_window": negex_window, "context": ConTextAnnotator(extended=False),
               "context+": ConTextAnnotator(extended=True)}
    train = [r for r in load_split("train") if r["source"] in ("maccrobat", "synthetic")]
    learned = LearnedAssertion().fit(train)
    learned.save()
    report = {}
    maccrobat_all = [r for s in ("train", "dev", "test_maccrobat") for r in load_split(s) if r["source"] == "maccrobat"]
    eval_sets = {"test_gold": load_split("test_gold"), "test_synthetic": load_split("test_synthetic"),
                 "maccrobat_all": maccrobat_all}
    for split, records in eval_sets.items():
        gold_labels, preds = [], {k: [] for k in systems}
        for r in records:
            spans = [sp for sp in spans_from_tags(r["tags"]) if sp[2] in CONTEXT_TYPES]
            if not spans:
                continue
            ctx = {(s, e): lab for s, e, lab in r.get("context", [])}
            gold_labels += [ctx.get((s, e)) for s, e, _ in spans]
            for name, fn in systems.items():
                preds[name] += fn(r["tokens"], spans)
        report[split] = {"n_entities": len(gold_labels), "gold_distribution": dict(Counter(gold_labels)),
                         **{name: _prf(gold_labels, p) for name, p in preds.items()}}
    # Learned model: only held-out sets (MACCROBAT test documents, gold, synthetic test).
    for split in ("test_maccrobat", "test_gold", "test_synthetic"):
        records = load_split(split)
        systems_eval = {"context+": systems["context+"], "learned_lr": learned}
        gold_labels, preds = [], {k: [] for k in systems_eval}
        for r in records:
            spans = [sp for sp in spans_from_tags(r["tags"]) if sp[2] in CONTEXT_TYPES]
            if not spans:
                continue
            ctx = {(s, e): lab for s, e, lab in r.get("context", [])}
            gold_labels += [ctx.get((s, e)) for s, e, _ in spans]
            for name, fn in systems_eval.items():
                preds[name] += fn(r["tokens"], spans)
        report.setdefault("learned_vs_rules", {})[split] = {name: _prf(gold_labels, p) for name, p in preds.items()}
    out = RESULTS_DIR / "context_eval.json"
    out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    rep = evaluate()
    for split, r in rep.items():
        if split == "learned_vs_rules":
            continue
        print(split, r["n_entities"], r["gold_distribution"])
        for name in ("negex_window", "context", "context+"):
            print(f"  {name:13s} macroF1={r[name]['macro_f1']:.3f} acc={r[name]['accuracy']:.3f} "
                  + " ".join(f"{lab}={r[name][lab]['f1']:.2f}" for lab in LABELS)) if name in r else None
    for split, r in rep["learned_vs_rules"].items():
        print("learned vs rules", split, {k: v["macro_f1"] for k, v in r.items()},
              {k: v["negated"]["f1"] for k, v in r.items()})
