"""Build the unified train/dev/test splits.

* MACCROBAT: split by **document** (70/15/15) so sentences of one case report never leak
  across splits.
* BC5CDR: official train/dev/test.
* Synthetic: disjoint templates and held-out vocabulary for test (see generate_synthetic).
* NCBI-disease and the gold set: test only.

Outputs ``data/processed/{train,dev}.jsonl``, ``test_<source>.jsonl`` and CoNLL copies.
"""
from __future__ import annotations

import json
import random
from collections import Counter

from ..config import DEFAULT_SEED, PROCESSED_DIR
from ..io_utils import write_conll, write_jsonl
from .generate_synthetic import generate_splits
from .gold import load_gold
from .load_bigbio import load_bc5cdr, load_ncbi_disease
from .load_maccrobat import load_documents


def split_maccrobat(records: list[dict], seed: int = DEFAULT_SEED) -> dict[str, list[dict]]:
    docs = sorted({r["doc_id"] for r in records})
    random.Random(seed).shuffle(docs)
    n = len(docs)
    cut1, cut2 = int(0.7 * n), int(0.85 * n)
    assign = {d: "train" for d in docs[:cut1]} | {d: "dev" for d in docs[cut1:cut2]} | {d: "test" for d in docs[cut2:]}
    out = {"train": [], "dev": [], "test": []}
    for r in records:
        out[assign[r["doc_id"]]].append(r)
    return out


def entity_counts(records: list[dict]) -> dict[str, int]:
    return dict(Counter(t[2:] for r in records for t in r["tags"] if t.startswith("B-")))


def build(seed: int = DEFAULT_SEED) -> dict:
    macc = split_maccrobat(load_documents(), seed)
    bc5 = load_bc5cdr()
    ncbi = load_ncbi_disease()
    syn = generate_splits(seed=seed)
    gold = load_gold()

    splits = {
        "train": macc["train"] + bc5["train"] + syn["train"],
        "dev": macc["dev"] + bc5["dev"] + syn["dev"],
        "test_maccrobat": macc["test"],
        "test_bc5cdr": bc5["test"],
        "test_ncbi": ncbi["test"],
        "test_synthetic": syn["test"],
        "test_gold": gold,
    }
    meta = {}
    for name, recs in splits.items():
        write_jsonl(recs, PROCESSED_DIR / f"{name}.jsonl")
        write_conll(recs, PROCESSED_DIR / "conll" / f"{name}.conll")
        meta[name] = {
            "sentences": len(recs),
            "tokens": sum(len(r["tokens"]) for r in recs),
            "by_source": dict(Counter(r["source"] for r in recs)),
            "entities": entity_counts(recs),
        }
    (PROCESSED_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
