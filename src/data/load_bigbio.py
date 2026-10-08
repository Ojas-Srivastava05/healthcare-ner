"""Load BC5CDR and NCBI-disease into the unified record format.

The official BigBIO loaders (``bigscience-workshop/biomedical``) need the ``bioc`` package
and remote loading scripts, so we read pre-tokenised Hugging Face mirrors of the same
corpora and convert them to a BigBIO-like flat record (id, source, doc_id, tokens, tags).
Adding a corpus means writing one more ``load_*`` function that returns those records.
"""
from __future__ import annotations

from datasets import load_dataset

from .label_mapping import BC5CDR_MAP, BC5CDR_TNER_IDS, NCBI_IDS, NCBI_MAP, map_tags


def load_bc5cdr() -> dict[str, list[dict]]:
    ds = load_dataset("tner/bc5cdr")
    out = {}
    for split, hf_split in (("train", "train"), ("dev", "validation"), ("test", "test")):
        recs = []
        for i, ex in enumerate(ds[hf_split]):
            native = [BC5CDR_TNER_IDS[t] for t in ex["tags"]]
            recs.append({
                "id": f"bc5cdr-{split}-{i}",
                "source": "bc5cdr",
                "doc_id": f"bc5cdr-{split}-{i}",
                "tokens": list(ex["tokens"]),
                "tags": map_tags(native, BC5CDR_MAP),
            })
        out[split] = recs
    return out


def load_ncbi_disease() -> dict[str, list[dict]]:
    ds = load_dataset("ncbi/ncbi_disease", trust_remote_code=True)
    out = {}
    for split, hf_split in (("train", "train"), ("dev", "validation"), ("test", "test")):
        recs = []
        for i, ex in enumerate(ds[hf_split]):
            native = [NCBI_IDS[t] for t in ex["ner_tags"]]
            recs.append({
                "id": f"ncbi-{split}-{i}",
                "source": "ncbi",
                "doc_id": f"ncbi-{split}-{i}",
                "tokens": list(ex["tokens"]),
                "tags": map_tags(native, NCBI_MAP),
            })
        out[split] = recs
    return out
