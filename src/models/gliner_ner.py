"""Level 5 - GLiNER-BioMed (Yazdani et al., Bioinformatics 2026): open-vocabulary span NER.

GLiNER encodes the label names ("disease", "drug", ...) together with the text and scores every
candidate span against every label embedding, so new entity types only need a new label string.
We evaluate it **zero-shot** (label names only) and **few-shot** (fine-tuned on k = 10/50/100
training sentences).

For each test set we only ask for the entity types that corpus annotates, which is the fair
open-vocabulary protocol.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from ..config import SOURCE_ENTITY_TYPES, TEST_SETS, set_seed
from ..io_utils import load_split, write_jsonl
from ..tagging import char_spans_to_token_spans, spans_from_tags, tags_from_spans

LABEL_TEXT = {"DISEASE": "disease", "MEDICATION": "drug", "DOSAGE": "dosage", "SYMPTOM": "symptom",
              "PATIENT": "patient name"}
TEXT_LABEL = {v: k for k, v in LABEL_TEXT.items()}


def _join(tokens: list[str]) -> tuple[str, list[tuple[str, int, int]]]:
    text, toks, pos = [], [], 0
    for t in tokens:
        toks.append((t, pos, pos + len(t)))
        text.append(t)
        pos += len(t) + 1
    return " ".join(text), toks


class GLiNERNER:
    def __init__(self, model_name_or_path: str = "Ihor/gliner-biomed-base-v1.0", threshold: float = 0.4,
                 device: str | None = None):
        import torch
        from gliner import GLiNER

        self.model = GLiNER.from_pretrained(model_name_or_path)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.threshold = threshold

    def predict(self, batch: list[list[str]], entity_types: list[str] | None = None, batch_size: int = 16) -> list[list[str]]:
        entity_types = entity_types or list(LABEL_TEXT)
        labels = [LABEL_TEXT[t] for t in entity_types]
        joined = [_join(t) for t in batch]
        out: list[list[str]] = [[] for _ in batch]
        idx = [i for i, t in enumerate(batch) if t]
        texts = [joined[i][0] for i in idx]
        preds = self.model.inference(texts, labels, threshold=self.threshold, flat_ner=True, batch_size=batch_size)
        for i, ents in zip(idx, preds):
            spans = [(e["start"], e["end"], TEXT_LABEL[e["label"]]) for e in ents if e["label"] in TEXT_LABEL]
            out[i] = tags_from_spans(len(batch[i]), char_spans_to_token_spans(joined[i][1], spans))
        return out


def to_gliner_example(r: dict) -> dict:
    allowed = SOURCE_ENTITY_TYPES.get(r["source"], list(LABEL_TEXT))
    return {
        "tokenized_text": r["tokens"],
        "ner": [[s, e - 1, LABEL_TEXT[t]] for s, e, t in spans_from_tags(r["tags"])],
        "label": [LABEL_TEXT[t] for t in allowed],
    }


def sample_few_shot(k: int, seed: int) -> list[dict]:
    """Sample k training sentences that contain at least one entity, balanced across sources."""
    rng = random.Random(seed)
    train = [r for r in load_split("train") if any(t != "O" for t in r["tags"])]
    by_src: dict[str, list[dict]] = {}
    for r in train:
        by_src.setdefault(r["source"], []).append(r)
    sources = sorted(by_src)
    picked = []
    for i in range(k):
        picked.append(rng.choice(by_src[sources[i % len(sources)]]))
    return picked


def few_shot_finetune(model_name: str, k: int, seed: int, out_dir: str) -> str:
    import torch
    from gliner import GLiNER

    set_seed(seed)
    model = GLiNER.from_pretrained(model_name)
    examples = [to_gliner_example(r) for r in sample_few_shot(k, seed)]
    steps = {10: 60, 50: 150, 100: 250}.get(k, 200)
    save_dir = os.path.join(out_dir, f"gliner-k{k}-s{seed}")
    model.train_model(
        train_dataset=examples, eval_dataset=examples[: min(10, len(examples))], output_dir="/tmp/gliner_ft",
        learning_rate=5e-6, others_lr=1e-5, weight_decay=0.01, others_weight_decay=0.01,
        per_device_train_batch_size=8, max_steps=steps, save_steps=10_000, save_total_limit=1,
        warmup_ratio=0.1, logging_steps=20, use_cpu=not torch.cuda.is_available(), report_to="none",
        save_strategy="no", eval_strategy="no",
    )
    model.save_pretrained(save_dir)
    return save_dir


def evaluate_to_files(run_name: str, model_path: str, out_dir: str, threshold: float = 0.4, extra: dict | None = None) -> dict:
    ner = GLiNERNER(model_path, threshold)
    pred_dir = Path(out_dir) / "predictions"
    n, t_total = 0, 0.0
    for ts in TEST_SETS:
        recs = load_split(f"test_{ts}")
        t0 = time.time()
        preds = ner.predict([r["tokens"] for r in recs], entity_types=SOURCE_ENTITY_TYPES[ts])
        t_total += time.time() - t0
        n += len(recs)
        write_jsonl(({"id": r["id"], "pred": p} for r, p in zip(recs, preds)), pred_dir / f"{run_name}__{ts}.jsonl")
        print(f"[{run_name}] {ts} done ({time.time() - t0:.0f}s)", flush=True)
    meta = {"level": 5, "family": "gliner", "model_path": model_path, "threshold": threshold,
            "total_params": sum(p.numel() for p in ner.model.parameters()),
            "throughput_sents_per_sec": round(n / t_total, 1), **(extra or {})}
    (pred_dir / f"{run_name}__meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default="Ihor/gliner-biomed-base-v1.0")
    ap.add_argument("--k", type=int, default=0, help="few-shot examples (0 = zero-shot)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--out", default=os.environ.get("NER_OUT", "outputs"))
    a = ap.parse_args()
    path = a.model
    if a.k > 0:
        path = few_shot_finetune(a.model, a.k, a.seed, os.path.join(a.out, "models") if a.save_model else "/tmp/gliner_models")
    evaluate_to_files(a.run_name, path, a.out, a.threshold, {"base_model": a.model, "k": a.k, "seed": a.seed})
