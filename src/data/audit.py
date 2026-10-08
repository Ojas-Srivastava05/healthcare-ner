"""Dataset audit: label distribution, train/test mention overlap, seen vs unseen entities.

Idea adapted from the dataset-overlap audit in ``oguzhantanrikulu/biomedical-abbreviation-ner``:
if most test mentions also occur in training, a high F1 can reflect memorisation.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..config import FIGURES_DIR, RESULTS_DIR, TEST_SETS
from ..io_utils import load_split
from ..tagging import spans_from_tags


def mention_key(tokens: list[str], start: int, end: int, etype: str) -> tuple[str, str]:
    return (" ".join(tokens[start:end]).lower(), etype)


def mentions(records: list[dict]) -> list[tuple[str, str]]:
    return [mention_key(r["tokens"], s, e, t) for r in records for s, e, t in spans_from_tags(r["tags"])]


def train_mention_set(train: list[dict] | None = None) -> set[tuple[str, str]]:
    return set(mentions(train if train is not None else load_split("train")))


def run() -> dict:
    train = load_split("train")
    seen = train_mention_set(train)
    report: dict = {"label_distribution": {}, "overlap": {}}

    for name in ["train", "dev"] + [f"test_{s}" for s in TEST_SETS]:
        recs = load_split(name)
        by_source = defaultdict(Counter)
        for r in recs:
            for _, _, t in spans_from_tags(r["tags"]):
                by_source[r["source"]][t] += 1
        report["label_distribution"][name] = {k: dict(v) for k, v in by_source.items()}
        if name.startswith("test_"):
            ms = mentions(recs)
            uniq = set(ms)
            per_type = defaultdict(lambda: [0, 0])
            for m in ms:
                per_type[m[1]][0] += 1
                per_type[m[1]][1] += m in seen
            report["overlap"][name] = {
                "mentions": len(ms),
                "unique_mentions": len(uniq),
                "seen_mention_ratio": round(sum(m in seen for m in ms) / max(len(ms), 1), 4),
                "seen_unique_ratio": round(len(uniq & seen) / max(len(uniq), 1), 4),
                "per_type_seen_ratio": {t: round(v[1] / v[0], 4) for t, v in per_type.items()},
            }

    (RESULTS_DIR / "dataset_audit.json").write_text(json.dumps(report, indent=2))
    _plot(report)
    return report


def _plot(report: dict) -> None:
    dist = report["label_distribution"]["train"]
    sources = list(dist)
    types = sorted({t for v in dist.values() for t in v})
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = [0] * len(types)
    for src in sources:
        vals = [dist[src].get(t, 0) for t in types]
        ax.bar(types, vals, bottom=bottom, label=src)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("entity mentions")
    ax.set_title("Training-set entity mentions by source")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "label_distribution.png", dpi=150)
    plt.close(fig)

    ov = report["overlap"]
    names = list(ov)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar([n.replace("test_", "") for n in names], [ov[n]["seen_mention_ratio"] for n in names], color="#3182bd")
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of test mentions seen in train")
    ax.set_title("Train/test mention overlap")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mention_overlap.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    rep = run()
    print(json.dumps(rep["overlap"], indent=2))
