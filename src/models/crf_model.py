"""Level 2 - linear-chain CRF with handcrafted features (sklearn-crfsuite).

A CRF scores a whole tag sequence: ``score(y|x) = sum_t w . f(y_{t-1}, y_t, x, t)``, where the
features ``f`` combine the current tag with properties of the words around position ``t`` and
with the previous tag (transition features). Training maximises the log-likelihood with L1/L2
regularisation; decoding uses Viterbi to find the best sequence.
"""
from __future__ import annotations

import json
import pickle
import random
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn_crfsuite

from ..config import FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from ..data.lexicons import ABBREVIATIONS, DISEASES, DRUGS, SYMPTOMS
from ..io_utils import load_split

DRUG_SUFFIXES = ("mab", "nib", "pril", "sartan", "olol", "statin", "cillin", "mycin", "floxacin", "azole",
                 "vir", "dipine", "parin", "prazole", "tidine", "oxetine", "pam", "lam", "sone", "lone", "cycline")
DISEASE_SUFFIXES = ("itis", "osis", "emia", "oma", "pathy", "algia", "plasia", "uria", "ectomy", "penia", "trophy")
UNITS = {"mg", "g", "mcg", "μg", "ug", "ml", "l", "units", "unit", "iu", "meq", "mmol", "kg", "m2"}
LEXICON_WORDS = {w for term in list(DRUGS) + DISEASES + SYMPTOMS for w in term.lower().split()}


def word_shape(w: str) -> str:
    s = re.sub("[A-Z]", "X", w)
    s = re.sub("[a-z]", "x", s)
    s = re.sub("[0-9]", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def token_features(tokens: list[str], i: int) -> dict:
    w = tokens[i]
    lw = w.lower()
    f = {
        "bias": 1.0,
        "w.lower": lw,
        "w.prefix3": lw[:3],
        "w.suffix3": lw[-3:],
        "w.suffix4": lw[-4:],
        "w.shape": word_shape(w),
        "w.istitle": w.istitle(),
        "w.isupper": w.isupper() and len(w) > 1,
        "w.isdigit": w.isdigit(),
        "w.hasdigit": any(c.isdigit() for c in w),
        "w.hashyphen": "-" in w,
        "w.len": min(len(w), 15),
        "w.is_unit": lw in UNITS,
        "w.drug_suffix": lw.endswith(DRUG_SUFFIXES),
        "w.disease_suffix": lw.endswith(DISEASE_SUFFIXES),
        "w.in_lexicon": lw in LEXICON_WORDS,
        "w.is_abbrev": w in ABBREVIATIONS,
    }
    for off in (-2, -1, 1, 2):
        j = i + off
        if 0 <= j < len(tokens):
            o = tokens[j]
            f.update({
                f"{off}:w.lower": o.lower(),
                f"{off}:w.istitle": o.istitle(),
                f"{off}:w.isdigit": o.isdigit(),
                f"{off}:w.is_unit": o.lower() in UNITS,
                f"{off}:w.suffix3": o.lower()[-3:],
            })
        else:
            f["BOS" if off < 0 else "EOS"] = True
    if i > 0:
        f["-1:+0:bigram"] = f"{tokens[i - 1].lower()}|{lw}"
    return f


def sent_features(tokens: list[str]) -> list[dict]:
    return [token_features(tokens, i) for i in range(len(tokens))]


class CRFNER:
    def __init__(self, c1: float = 0.05, c2: float = 0.05, max_iterations: int = 150):
        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iterations,
                                        all_possible_transitions=True)

    def fit(self, records: list[dict]) -> "CRFNER":
        self.crf.fit([sent_features(r["tokens"]) for r in records], [r["tags"] for r in records])
        return self

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        return [list(p) for p in self.crf.predict([sent_features(t) for t in batch])]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.crf, f)

    @classmethod
    def load(cls, path: Path) -> "CRFNER":
        obj = cls()
        with open(path, "rb") as f:
            obj.crf = pickle.load(f)
        return obj

    @property
    def n_params(self) -> int:
        return len(self.crf.state_features_) + len(self.crf.transition_features_)


def feature_report(model: CRFNER, top_k: int = 12) -> dict:
    """Strongest state features per entity label and strongest transitions."""
    by_label: dict[str, list] = {}
    for (attr, label), w in model.crf.state_features_.items():
        if label.startswith("B-"):
            by_label.setdefault(label[2:], []).append((attr, round(w, 3)))
    top = {k: sorted(v, key=lambda x: -x[1])[:top_k] for k, v in by_label.items()}
    trans = sorted(model.crf.transition_features_.items(), key=lambda x: -abs(x[1]))
    return {
        "top_state_features": top,
        "top_transitions": [[f"{a} -> {b}", round(w, 3)] for (a, b), w in trans[:15]],
        "impossible_transitions": [[f"{a} -> {b}", round(w, 3)] for (a, b), w in trans if w < -3][:10],
    }


def plot_features(report: dict) -> None:
    labels = list(report["top_state_features"])
    fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 4.5))
    for ax, lab in zip(axes, labels):
        feats = report["top_state_features"][lab][:8][::-1]
        ax.barh([f[0][:28] for f in feats], [f[1] for f in feats], color="#3182bd")
        ax.set_title(f"B-{lab}")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("CRF: strongest state features per entity type")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "crf_feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    from ..evaluate import evaluate_model
    from ..tracking import track_run

    train = load_split("train")
    with track_run("L2-crf", {"c1": 0.05, "c2": 0.05, "max_iterations": 150}) as m:
        model = CRFNER().fit(train)
        model.save(MODELS_DIR / "crf" / "crf.pkl")
        metrics = evaluate_model("L2-crf", model.predict, extra={"level": 2, "family": "crf", "total_params": model.n_params})
        m.update({f"f1_{k}": v["strict"]["f1"] for k, v in metrics["results"].items()})
    rep = feature_report(model)
    (RESULTS_DIR / "crf_features.json").write_text(json.dumps(rep, indent=2))
    plot_features(rep)

    # Data-efficiency curve (Level 6): same CRF, smaller training sets.
    for frac in (0.01, 0.1, 0.5):
        sub = random.Random(13).sample(train, int(len(train) * frac))
        small = CRFNER().fit(sub)
        evaluate_model(f"L6-data-crf-f{int(frac * 100)}", small.predict,
                       extra={"level": 6, "family": "crf", "train_fraction": frac})


if __name__ == "__main__":
    main()
