"""Level 6 - ensembling by span voting over saved predictions (no extra inference).

A span ``(start, end, type)`` is kept if at least ``k`` of the ``n`` member models predict exactly that
span; overlapping survivors are resolved by vote count, then by length. ``k = 1`` is the union
(high recall), ``k = n`` the intersection (high precision), majority voting sits in between.
"""
from __future__ import annotations

import json
from collections import Counter

from ..config import PREDICTIONS_DIR, TEST_SETS
from ..evaluate import score_prediction_dir
from ..io_utils import read_jsonl, write_jsonl
from ..tagging import spans_from_tags, tags_from_spans

ENSEMBLES = {
    "L6-ensemble-encoders": ["L4-pubmedbert-full-s13", "L4-biobert-full-s13", "L4-bioclinical-modernbert-full-s13",
                             "L4-bert-base-full-s13"],
    "L6-ensemble-pubmedbert-seeds": ["L4-pubmedbert-full-s13", "L4-pubmedbert-full-s21", "L4-pubmedbert-full-s42"],
    "L6-ensemble-diverse": ["L4-pubmedbert-full-s13", "L4-bioclinical-modernbert-full-s13",
                            "L5-gliner-biomed-bi-base-k100", "L2-crf", "L4-biobert-full-s13"],
}


def vote(preds: list[list[str]], k: int) -> list[str]:
    n = len(preds[0])
    votes = Counter(s for p in preds for s in set(spans_from_tags(p)))
    keep, taken = [], [False] * n
    for (s, e, t), c in sorted(votes.items(), key=lambda kv: (-kv[1], -(kv[0][1] - kv[0][0]))):
        if c < k or any(taken[s:e]):
            continue
        keep.append((s, e, t))
        for i in range(s, e):
            taken[i] = True
    return tags_from_spans(n, keep)


def build(name: str, members: list[str], k: int) -> str | None:
    run = f"{name}-k{k}"
    for ts in TEST_SETS:
        files = [PREDICTIONS_DIR / f"{m}__{ts}.jsonl" for m in members]
        if not all(f.exists() for f in files):
            print(f"skip {run}: missing {[f.name for f in files if not f.exists()]}")
            return None
        rows = [{r["id"]: r["pred"] for r in read_jsonl(f)} for f in files]
        ids = [i for i in rows[0] if all(i in r for r in rows)]
        write_jsonl(({"id": i, "pred": vote([r[i] for r in rows], k)} for i in ids), PREDICTIONS_DIR / f"{run}__{ts}.jsonl")
    (PREDICTIONS_DIR / f"{run}__meta.json").write_text(json.dumps({"level": 6, "family": "ensemble", "members": members,
                                                                  "min_votes": k}))
    return run


def main():
    for name, members in ENSEMBLES.items():
        for k in range(1, len(members) + 1):
            build(name, members, k)
    score_prediction_dir(only="L6-ensemble")


if __name__ == "__main__":
    main()
