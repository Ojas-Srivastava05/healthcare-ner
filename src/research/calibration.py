"""Level 6 - are the model's confidences trustworthy? (calibration + selective prediction)

For a clinical tool, *knowing when you are wrong* matters as much as F1: low-confidence entities can be
routed to a human. We measure:

* **Entity-level ECE** (expected calibration error, 10 bins): confidence of a predicted span = mean
  softmax probability of its tokens; it is "correct" if the exact span and type are in the gold data.
* **Temperature scaling** (Guo et al., 2017): divide logits by a scalar T fitted on dev data by
  minimising token-level negative log-likelihood. Argmax - and therefore F1 - does not change.
* **Selective prediction**: precision when we keep only the most confident X% of predicted entities.
"""
from __future__ import annotations

import json
import random

import numpy as np

from ..config import FIGURES_DIR, LABEL2ID, MODELS_DIR, RESULTS_DIR, SOURCE_ENTITY_TYPES
from ..io_utils import load_split
from ..tagging import repair_bio, spans_from_tags


def softmax(x: np.ndarray, T: float) -> np.ndarray:
    z = x / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def fit_temperature(logits: list[np.ndarray], records: list[dict]) -> tuple[float, list]:
    X = np.concatenate([lg for lg in logits if len(lg)])
    y = np.array([LABEL2ID[t] for r, lg in zip(records, logits) if len(lg) for t in r["tags"]])
    curve = []
    for T in np.arange(0.5, 4.01, 0.1):
        p = softmax(X, T)[np.arange(len(y)), y]
        curve.append((round(float(T), 2), float(-np.log(np.clip(p, 1e-12, 1)).mean())))
    best = min(curve, key=lambda c: c[1])[0]
    return best, curve


def entity_confidences(logits, records, test_source, T):
    allowed = set(SOURCE_ENTITY_TYPES[test_source])
    confs, correct = [], []
    id2 = {v: k for k, v in LABEL2ID.items()}
    for r, lg in zip(records, logits):
        if not len(lg):
            continue
        p = softmax(lg, T)
        tags = repair_bio([id2[int(i)] for i in p.argmax(-1)])
        gold = {s for s in spans_from_tags(r["tags"]) if s[2] in allowed}
        for s, e, t in spans_from_tags(tags):
            if t not in allowed:
                continue
            confs.append(float(p[s:e].max(-1).mean()))
            correct.append((s, e, t) in gold)
    return np.array(confs), np.array(correct, dtype=float)


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> tuple[float, list]:
    edges = np.linspace(0, 1, bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            gap = abs(conf[m].mean() - correct[m].mean())
            total += m.mean() * gap
            rows.append((float((lo + hi) / 2), float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return float(total), rows


def selective(conf, correct, coverages=(0.5, 0.7, 0.8, 0.9, 1.0)) -> dict:
    order = np.argsort(-conf)
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(order))))
        out[str(c)] = round(float(correct[order[:k]].mean()), 4)
    return out


def run(models=("pubmedbert", "bioclinical-modernbert", "bert-base")) -> dict:
    from ..models.transformer_ner import TransformerNER

    dev = [r for r in load_split("dev") if r["tokens"] and r["source"] in ("maccrobat", "synthetic", "bc5cdr")]
    random.Random(0).shuffle(dev)
    dev = dev[:2000]
    report, curves = {}, {}
    for name in models:
        path = MODELS_DIR / f"L4-{name}-full-s13"
        if not path.exists():
            continue
        m = TransformerNER(path)
        T, nll_curve = fit_temperature(m.word_logits([r["tokens"] for r in dev]), dev)
        report[name] = {"temperature": T, "nll_curve": nll_curve, "tests": {}}
        for ts in ("maccrobat", "gold", "bc5cdr"):
            recs = [r for r in load_split(f"test_{ts}") if r["tokens"]]
            if ts == "bc5cdr":
                recs = random.Random(0).sample(recs, 1500)
            lg = m.word_logits([r["tokens"] for r in recs])
            res = {}
            for label, temp in (("raw", 1.0), ("scaled", T)):
                conf, corr = entity_confidences(lg, recs, ts, temp)
                e, rows = ece(conf, corr)
                res[label] = {"ece": round(e, 4), "mean_conf": round(float(conf.mean()), 4),
                              "precision": round(float(corr.mean()), 4), "selective_precision": selective(conf, corr),
                              "reliability": rows}
                curves[(name, ts, label)] = rows
            report[name]["tests"][ts] = res
            print(name, ts, "T=", T, "ECE raw", res["raw"]["ece"], "scaled", res["scaled"]["ece"],
                  "sel@80%", res["scaled"]["selective_precision"]["0.8"], flush=True)
    (RESULTS_DIR / "calibration.json").write_text(json.dumps(report, indent=2))
    plot(report)
    return report


def plot(report: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tests = ["maccrobat", "gold"]
    fig, axes = plt.subplots(1, len(tests), figsize=(11, 4.5))
    for ax, ts in zip(axes, tests):
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
        for name, r in report.items():
            for label, style in (("raw", ":"), ("scaled", "-")):
                rows = r["tests"][ts][label]["reliability"]
                ax.plot([x[1] for x in rows], [x[2] for x in rows], style, marker="o", ms=3,
                        label=f"{name} {label} (ECE {r['tests'][ts][label]['ece']:.3f})")
        ax.set_xlabel("mean confidence")
        ax.set_ylabel("entity precision")
        ax.set_title(f"Reliability - {ts}")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration.png", dpi=150)


if __name__ == "__main__":
    run()
