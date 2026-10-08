"""Shared evaluation used by every level, so all models are scored identically.

Metrics
-------
* strict entity-level precision / recall / F1 (seqeval, default CoNLL mode), micro + per type
* partial (overlap) matching: a prediction counts if it overlaps a gold span of the same type
* recall on *seen* vs *unseen* gold mentions (mention text + type present in training or not)
* 95% bootstrap confidence interval for strict micro-F1 (resampling sentences)
* throughput, parameter count and model size when the model reports them

Scores on a test set only consider entity types that corpus annotates
(``SOURCE_ENTITY_TYPES``), e.g. NCBI-disease is scored on DISEASE only.

Predictions are stored as ``results/predictions/<model>__<test_set>.jsonl`` with
``{"id": ..., "pred": [...]}`` rows, so models trained elsewhere (Kaggle) are scored by the
same code: ``python -m src.evaluate score-dir``.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
from seqeval.metrics import classification_report

from .config import METRICS_DIR, PREDICTIONS_DIR, SOURCE_ENTITY_TYPES, TEST_SETS
from .io_utils import load_split, read_jsonl, write_jsonl
from .tagging import repair_bio, restrict_tags, spans_from_tags


def _counts(gold_spans: set, pred_spans: set) -> tuple[int, int, int]:
    tp = len(gold_spans & pred_spans)
    return tp, len(pred_spans) - tp, len(gold_spans) - tp


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def partial_match_counts(gold: list[tuple], pred: list[tuple]) -> tuple[int, int, int]:
    used, tp = set(), 0
    for gs, ge, gt in gold:
        for j, (ps, pe, pt) in enumerate(pred):
            if j not in used and pt == gt and ps < ge and pe > gs:
                used.add(j)
                tp += 1
                break
    return tp, len(pred) - tp, len(gold) - tp


def evaluate(
    gold_records: list[dict],
    pred_tags: list[list[str]],
    test_source: str,
    train_mentions: set | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    allowed = SOURCE_ENTITY_TYPES[test_source]
    y_true = [restrict_tags(r["tags"], allowed) for r in gold_records]
    y_pred = [restrict_tags(repair_bio(list(p)), allowed) for p in pred_tags]
    for r, p in zip(gold_records, y_pred):
        if len(p) != len(r["tokens"]):
            raise ValueError(f"length mismatch for {r['id']}: {len(p)} vs {len(r['tokens'])}")

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    per_type = {
        t: {k: round(float(report[t][k]), 4) for k in ("precision", "recall", "f1-score", "support")}
        for t in allowed if t in report
    }
    for v in per_type.values():
        v["f1"] = v.pop("f1-score")
        v["support"] = int(v["support"])

    sent_counts = np.zeros((len(y_true), 3), dtype=np.int64)
    partial = np.zeros(3, dtype=np.int64)
    seen_stats = {"seen": [0, 0], "unseen": [0, 0]}  # [found, total]
    for i, (r, t, p) in enumerate(zip(gold_records, y_true, y_pred)):
        gs, ps = spans_from_tags(t), spans_from_tags(p)
        sent_counts[i] = _counts(set(gs), set(ps))
        partial += partial_match_counts(gs, ps)
        if train_mentions is not None:
            pset = set(ps)
            for s, e, et in gs:
                key = "seen" if (" ".join(r["tokens"][s:e]).lower(), et) in train_mentions else "unseen"
                seen_stats[key][1] += 1
                seen_stats[key][0] += (s, e, et) in pset

    tp, fp, fn = sent_counts.sum(0)
    micro = _prf(int(tp), int(fp), int(fn))

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(sent_counts), len(sent_counts))
        btp, bfp, bfn = sent_counts[idx].sum(0)
        boots.append(_prf(int(btp), int(bfp), int(bfn))["f1"])
    ci = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)] if boots else None

    out = {
        "test_set": test_source,
        "n_sentences": len(gold_records),
        "strict": micro | {"f1_ci95": ci, "tp": int(tp), "fp": int(fp), "fn": int(fn)},
        "partial": _prf(*map(int, partial)),
        "per_type": per_type,
    }
    if train_mentions is not None:
        out["seen_unseen_recall"] = {
            k: {"recall": round(v[0] / v[1], 4) if v[1] else None, "support": v[1]} for k, v in seen_stats.items()
        }
    subsets = sorted({r["subset"] for r in gold_records if r.get("subset")})
    if len(subsets) > 1:
        out["subsets"] = {}
        for sub in subsets:
            idx = [i for i, r in enumerate(gold_records) if r.get("subset") == sub]
            sub_eval = evaluate([gold_records[i] for i in idx], [pred_tags[i] for i in idx], test_source,
                                train_mentions, n_boot=n_boot, seed=seed)
            out["subsets"][sub] = {"strict": sub_eval["strict"], "per_type": sub_eval["per_type"]}
    return out


# --------------------------------------------------------------------------- persistence

def save_predictions(model_name: str, test_set: str, records: list[dict], preds: list[list[str]]) -> Path:
    path = PREDICTIONS_DIR / f"{model_name}__{test_set}.jsonl"
    write_jsonl(({"id": r["id"], "pred": p} for r, p in zip(records, preds)), path)
    return path


def load_predictions(model_name: str, test_set: str, directory: Path = PREDICTIONS_DIR) -> dict[str, list[str]]:
    return {row["id"]: row["pred"] for row in read_jsonl(directory / f"{model_name}__{test_set}.jsonl")}


def save_metrics(model_name: str, metrics: dict) -> Path:
    path = METRICS_DIR / f"{model_name}.json"
    path.write_text(json.dumps(metrics, indent=2))
    return path


def _train_mentions() -> set:
    from .data.audit import train_mention_set

    return train_mention_set()


def evaluate_model(
    model_name: str,
    predict_fn: Callable[[list[list[str]]], list[list[str]]],
    test_sets: list[str] = TEST_SETS,
    extra: dict | None = None,
    limit: int | None = None,
) -> dict:
    """Run ``predict_fn`` on every test set, save predictions and metrics, return metrics."""
    train_mentions = _train_mentions()
    metrics = {"model": model_name, **(extra or {}), "results": {}}
    total_sents, total_time = 0, 0.0
    for ts in test_sets:
        records = load_split(f"test_{ts}")[:limit]
        start = time.perf_counter()
        preds = predict_fn([r["tokens"] for r in records])
        elapsed = time.perf_counter() - start
        total_sents += len(records)
        total_time += elapsed
        save_predictions(model_name, ts, records, preds)
        metrics["results"][ts] = evaluate(records, preds, ts, train_mentions)
        print(f"[{model_name}] {ts:10s} strict F1 = {metrics['results'][ts]['strict']['f1']:.4f}")
    metrics["throughput_sents_per_sec"] = round(total_sents / total_time, 1) if total_time else None
    save_metrics(model_name, metrics)
    return metrics


def score_prediction_dir(directory: Path = PREDICTIONS_DIR, only: str | None = None) -> list[str]:
    """Score every ``<model>__<test>.jsonl`` file (e.g. produced on Kaggle)."""
    train_mentions = _train_mentions()
    grouped: dict[str, dict[str, Path]] = defaultdict(dict)
    for p in sorted(directory.glob("*__*.jsonl")):
        model, ts = p.stem.split("__", 1)
        if only and not model.startswith(only):
            continue
        grouped[model][ts] = p
    done = []
    for model, files in grouped.items():
        meta_path = directory / f"{model}__meta.json"
        extra = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        metrics = {"model": model, **extra, "results": {}}
        for ts, path in files.items():
            if ts not in TEST_SETS:
                continue
            records = load_split(f"test_{ts}")
            preds_by_id = {row["id"]: row["pred"] for row in read_jsonl(path)}
            subset = [r for r in records if r["id"] in preds_by_id]
            preds = [preds_by_id[r["id"]] for r in subset]
            metrics["results"][ts] = evaluate(subset, preds, ts, train_mentions)
        save_metrics(model, metrics)
        done.append(model)
    return done


def aggregate_seeds(prefix: str, seeds: list[int]) -> dict:
    """Mean and standard deviation of strict F1 over ``<prefix>-s<seed>`` runs."""
    runs = [json.loads((METRICS_DIR / f"{prefix}-s{s}.json").read_text()) for s in seeds
            if (METRICS_DIR / f"{prefix}-s{s}.json").exists()]
    out = {"model": prefix, "seeds": len(runs), "results": {}}
    for ts in TEST_SETS:
        vals = [r["results"][ts]["strict"]["f1"] for r in runs if ts in r["results"]]
        if vals:
            out["results"][ts] = {"f1_mean": round(float(np.mean(vals)), 4), "f1_std": round(float(np.std(vals)), 4)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sd = sub.add_parser("score-dir")
    sd.add_argument("--dir", type=Path, default=PREDICTIONS_DIR)
    sd.add_argument("--only", default=None)
    args = ap.parse_args()
    if args.cmd == "score-dir":
        print(score_prediction_dir(args.dir, args.only))
