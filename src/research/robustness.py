"""Level 6 - robustness to the noise real clinical text has.

Label-preserving perturbations of the MACCROBAT and gold test sets:

* ``lowercase``  - EHR exports and quick notes often drop casing;
* ``uppercase``  - legacy systems print everything in capitals;
* ``typos``      - 15% of words longer than 3 characters get one swap/drop/duplicate/replace edit;
* ``no_punct``   - punctuation tokens outside entities are removed (telegraphic notes).

The metric is strict F1 and the drop from clean text. Character-aware models (CRF suffix features,
BiLSTM char-CNN, subword transformers) should degrade more gracefully than dictionaries.
"""
from __future__ import annotations

import json
import random
import string

from ..config import FIGURES_DIR, RESULTS_DIR
from ..evaluate import _train_mentions, evaluate
from ..io_utils import load_split

PERTURBATIONS = ["clean", "lowercase", "uppercase", "typos", "no_punct"]


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(len(word) - 1)
    op = rng.choice(["swap", "drop", "dup", "replace"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    if op == "dup":
        return word[:i] + word[i] + word[i:]
    return word[:i] + rng.choice(string.ascii_lowercase) + word[i + 1:]


def perturb(record: dict, kind: str, seed: int = 0) -> dict:
    r = dict(record)
    toks, tags = list(record["tokens"]), list(record["tags"])
    if kind == "lowercase":
        toks = [t.lower() for t in toks]
    elif kind == "uppercase":
        toks = [t.upper() for t in toks]
    elif kind == "typos":
        rng = random.Random(f"{seed}-{record['id']}")
        toks = [_typo(t, rng) if len(t) > 3 and t.isalpha() and rng.random() < 0.15 else t for t in toks]
    elif kind == "no_punct":
        keep = [i for i, (t, g) in enumerate(zip(toks, tags)) if not (g == "O" and all(c in string.punctuation for c in t))]
        toks, tags = [toks[i] for i in keep], [tags[i] for i in keep]
    r["tokens"], r["tags"] = toks, tags
    return r


def load_models(only=None) -> dict:
    from ..config import MODELS_DIR
    from ..context.structured_output import load_ner

    names = ["rules", "crf", "pubmedbert", "biobert", "bioclinical-modernbert", "bert-base", "gliner"]
    if (MODELS_DIR / "L3-bilstm-pubmed_w2v-s13").exists():
        names.insert(2, "bilstm")
    return {n: load_ner(n) for n in names if not only or n in only}


def run(test_sets=("maccrobat", "gold"), only=None) -> dict:
    from ..config import SOURCE_ENTITY_TYPES

    train_mentions = _train_mentions()
    models = load_models(only)
    path = RESULTS_DIR / "robustness.json"
    report: dict = json.loads(path.read_text()) if path.exists() else {}
    for ts in test_sets:
        clean = [r for r in load_split(f"test_{ts}") if r["tokens"]]
        for kind in PERTURBATIONS:
            recs = [perturb(r, kind) for r in clean]
            for name, model in models.items():
                batch = [r["tokens"] for r in recs]
                if name == "gliner":
                    preds = model.predict(batch, entity_types=SOURCE_ENTITY_TYPES[ts])
                else:
                    preds = model.predict(batch)
                f1 = evaluate(recs, preds, ts, train_mentions, n_boot=0)["strict"]["f1"]
                report.setdefault(ts, {}).setdefault(name, {})[kind] = round(f1, 4)
                print(ts, kind, name, round(f1, 3), flush=True)
    (RESULTS_DIR / "robustness.json").write_text(json.dumps(report, indent=2))
    plot(report)
    return report


def plot(report: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(report), figsize=(6.5 * len(report), 4.2), squeeze=False)
    for ax, (ts, models) in zip(axes[0], report.items()):
        names = list(models)
        width = 0.8 / (len(PERTURBATIONS) - 1)
        for j, kind in enumerate(PERTURBATIONS[1:]):
            drops = [models[n][kind] - models[n]["clean"] for n in names]
            ax.bar([i + j * width for i in range(len(names))], drops, width, label=kind)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks([i + 0.3 for i in range(len(names))])
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("strict F1 change vs clean")
        ax.set_title(f"Robustness - {ts}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "robustness.png", dpi=150)


if __name__ == "__main__":
    import sys

    run(only=sys.argv[1:] or None)
