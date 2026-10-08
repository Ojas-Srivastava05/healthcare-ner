"""Comparison tables, figures and error analysis across all levels.

Run after scoring (``python -m src.evaluate score-dir``):

    python -m src.research.compare

Writes ``results/main_table.md``, ``results/all_runs.csv``, ``results/llm_subset_table.md``,
``results/error_analysis.{json,md}`` and figures in ``results/figures/``.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict

import numpy as np

from ..config import FIGURES_DIR, METRICS_DIR, PREDICTIONS_DIR, RESULTS_DIR, SOURCE_ENTITY_TYPES, TEST_SETS
from ..evaluate import _train_mentions, evaluate
from ..io_utils import load_split, read_jsonl
from ..tagging import spans_from_tags

REAL = ["maccrobat", "bc5cdr", "ncbi"]
SEEDS = [13, 21, 42]

# (display name, metrics prefix, aggregate over seeds?)
MAIN_ROWS = [
    ("L1 Rules (lexicon)", "L1-rules-lexicon", False),
    ("L1 Rules (+train dictionary)", "L1-rules-traindict", False),
    ("L1 scispaCy bc5cdr_md", "L1-scispacy-bc5cdr", False),
    ("L1 HunFlair2", "L1-hunflair2", False),
    ("L1 Toolkit combo", "L1-toolkit-combo", False),
    ("L2 CRF", "L2-crf", False),
    ("L3 BiLSTM-CRF (random emb.)", "L3-bilstm-random", True),
    ("L3 BiLSTM-CRF (PubMed w2v)", "L3-bilstm-pubmed_w2v", True),
    ("L4 BERT-base", "L4-bert-base-full", True),
    ("L4 BioBERT", "L4-biobert-full", True),
    ("L4 PubMedBERT", "L4-pubmedbert-full", True),
    ("L4 BioClinical ModernBERT", "L4-bioclinical-modernbert-full", True),
    ("L4 PubMedBERT LoRA r8", "L4-pubmedbert-lora-r8-f100", False),
    ("L4 PubMedBERT QLoRA r8", "L4-pubmedbert-qlora-r8-f100", False),
    ("L4 PubMedBERT multi-head (merged)", "L4-pubmedbert-multihead", False),
    ("L4 PubMedBERT multi-head (routed)", "L4-pubmedbert-multihead-routed", False),
    ("L5 GLiNER-BioMed zero-shot", "L5-gliner-biomed-base-zeroshot", False),
    ("L5 GLiNER-BioMed-bi zero-shot", "L5-gliner-biomed-bi-base-zeroshot", False),
    ("L5 GLiNER-BioMed large zero-shot", "L5-gliner-biomed-large-zeroshot", False),
    ("L5 GLiNER-BioMed 100-shot", "L5-gliner-biomed-base-k100", False),
    ("L5 GLiNER-BioMed-bi 100-shot", "L5-gliner-biomed-bi-base-k100", False),
    ("L6 Ensemble: PubMedBERT 3 seeds (2/3)", "L6-ensemble-pubmedbert-seeds-k2", False),
    ("L6 Ensemble: 4 encoders (2/4)", "L6-ensemble-encoders-k2", False),
    ("L6 Ensemble: diverse 5 (3/5)", "L6-ensemble-diverse-k3", False),
    ("L6 PubMedBERT + LLM silver notes", "L6-llmsynth-pubmedbert", False),
    ("L6 PubMedBERT LLM silver (no templates)", "L6-llmsynth-only-mix", False),
]
LLM_ROWS = [("L5 Qwen2.5-7B zero-shot", "L5-qwen2.5-7b-zeroshot"), ("L5 Qwen2.5-7B 5-shot", "L5-qwen2.5-7b-fewshot5"),
            ("L5 Qwen2.5-7B QLoRA", "L5-qwen2.5-7b-qlora"), ("L5 Qwen2.5-7B QLoRA + SC5", "L5-qwen2.5-7b-qlora-sc5")]


def load_metrics(name: str) -> dict | None:
    p = METRICS_DIR / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f1(m: dict, ts: str, subset: str | None = None) -> float | None:
    r = m.get("results", {}).get(ts)
    if not r:
        return None
    if subset:
        return r.get("subsets", {}).get(subset, {}).get("strict", {}).get("f1")
    return r["strict"]["f1"]


def row_values(prefix: str, seeds: bool) -> dict | None:
    runs = [load_metrics(f"{prefix}-s{s}") for s in SEEDS] if seeds else [load_metrics(prefix)]
    runs = [r for r in runs if r]
    if not runs:
        return None
    vals = {}
    for ts in TEST_SETS:
        xs = [f1(r, ts) for r in runs if f1(r, ts) is not None]
        if xs:
            vals[ts] = (float(np.mean(xs)), float(np.std(xs)) if len(xs) > 1 else None)
    hard = [f1(r, "gold", "hard") for r in runs if f1(r, "gold", "hard") is not None]
    if hard:
        vals["gold_hard"] = (float(np.mean(hard)), float(np.std(hard)) if len(hard) > 1 else None)
    real = [vals[t][0] for t in REAL if t in vals]
    vals["avg_real"] = (float(np.mean(real)), None) if len(real) == len(REAL) else None
    m = runs[0]
    vals["params"] = m.get("total_params")
    vals["trainable"] = m.get("trainable_params")
    vals["throughput"] = m.get("throughput_sents_per_sec")
    vals["n_seeds"] = len(runs)
    vals["ci_maccrobat"] = m.get("results", {}).get("maccrobat", {}).get("strict", {}).get("f1_ci95")
    return vals


def fmt(v) -> str:
    if v is None:
        return "-"
    mean, sd = v
    return f"{mean:.3f}" + (f" ± {sd:.3f}" if sd else "")


def main_table() -> list[tuple[str, dict]]:
    rows = [(name, row_values(prefix, seeds)) for name, prefix, seeds in MAIN_ROWS]
    rows = [(n, v) for n, v in rows if v]
    cols = ["maccrobat", "bc5cdr", "ncbi", "synthetic", "gold", "gold_hard", "avg_real"]
    lines = ["| Model | MACCROBAT | BC5CDR | NCBI | Synthetic | Gold | Gold (hard) | Avg real | Params | Sent/s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    trained_on = {"L1 HunFlair2": {"bc5cdr", "ncbi", "avg_real"}}
    best = {c: max((v[c][0] for n, v in rows if v.get(c) and c not in trained_on.get(n, ())), default=None)
            for c in cols}
    for name, v in rows:
        cells = []
        for c in cols:
            s = fmt(v.get(c))
            if c in trained_on.get(name, ()):
                s += "*"
            elif v.get(c) and best[c] is not None and abs(v[c][0] - best[c]) < 1e-9:
                s = f"**{s}**"
            cells.append(s)
        params = f"{v['params'] / 1e6:.1f}M" if v.get("params") else "-"
        tp = f"{v['throughput']:.0f}" if v.get("throughput") else "-"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {params} | {tp} |")
    note = ("\nStrict entity-level F1 (seqeval). Each test set is scored only on the entity types it annotates. "
            "Rows with ± are mean ± std over seeds 13/21/42. *Avg real* = mean of MACCROBAT, BC5CDR and NCBI. "
            "Gold (hard) = 50 notes with out-of-lexicon terms, brand names, typos and lowercase. "
            "HunFlair2 was trained on BC5CDR and NCBI-disease, so its scores on those two sets are likely not held-out.\n")
    (RESULTS_DIR / "main_table.md").write_text("\n".join(lines) + "\n" + note)
    return rows


def all_runs_csv():
    rows = []
    for p in sorted(METRICS_DIR.glob("*.json")):
        m = json.loads(p.read_text())
        row = {"model": m.get("model", p.stem), "level": m.get("level"), "family": m.get("family"),
               "params": m.get("total_params"), "trainable": m.get("trainable_params"),
               "train_time_sec": m.get("train_time_sec"), "throughput": m.get("throughput_sents_per_sec"),
               "peak_gpu_mem_gb": m.get("peak_gpu_mem_gb")}
        for ts in TEST_SETS:
            r = m.get("results", {}).get(ts)
            row[f"{ts}_f1"] = r["strict"]["f1"] if r else None
            row[f"{ts}_partial_f1"] = r["partial"]["f1"] if r else None
            row[f"{ts}_unseen_recall"] = r.get("seen_unseen_recall", {}).get("unseen", {}).get("recall") if r else None
        rows.append(row)
    with open(RESULTS_DIR / "all_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def llm_subset_table():
    """LLMs were scored on a 200-sentence sample per test set; re-score other models on the same sentences."""
    ref = "L5-qwen2.5-7b-zeroshot"
    if not (PREDICTIONS_DIR / f"{ref}__gold.jsonl").exists():
        return None
    train_mentions = _train_mentions()
    compare = [("L2 CRF", "L2-crf"), ("L4 PubMedBERT", "L4-pubmedbert-full-s13"),
               ("L5 GLiNER-BioMed-bi zero-shot", "L5-gliner-biomed-bi-base-zeroshot"),
               ("L5 GLiNER-BioMed 100-shot", "L5-gliner-biomed-base-k100")] + LLM_ROWS
    table = {}
    for ts in TEST_SETS:
        ids = {r["id"] for r in read_jsonl(PREDICTIONS_DIR / f"{ref}__{ts}.jsonl")}
        recs = [r for r in load_split(f"test_{ts}") if r["id"] in ids]
        for name, run in compare:
            p = PREDICTIONS_DIR / f"{run}__{ts}.jsonl"
            if not p.exists():
                continue
            pred = {r["id"]: r["pred"] for r in read_jsonl(p)}
            sub = [r for r in recs if r["id"] in pred]
            if len(sub) < len(recs) * 0.5:
                continue
            res = evaluate(sub, [pred[r["id"]] for r in sub], ts, train_mentions, n_boot=0)
            table.setdefault(name, {})[ts] = (res["strict"]["f1"], len(sub))
    lines = ["| Model | " + " | ".join(TEST_SETS) + " |", "|---|" + "---|" * len(TEST_SETS)]
    for name, vals in table.items():
        lines.append(f"| {name} | " + " | ".join(f"{vals[t][0]:.3f}" if t in vals else "-" for t in TEST_SETS) + " |")
    note = ("\nAll models scored on the *same* random sample of sentences the LLMs saw (200 per test set, all 150 "
            "gold notes; 100 per set for self-consistency SC5, so that row uses its own smaller sample).\n")
    (RESULTS_DIR / "llm_subset_table.md").write_text("\n".join(lines) + "\n" + note)
    return table


# ----------------------------------------------------------------------------- figures

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 150, "font.size": 9})
    return plt


def fig_data_efficiency():
    plt = _plt()
    n_train = 11340
    families = {
        "CRF": [(0.01, "L6-data-crf-f1"), (0.1, "L6-data-crf-f10"), (0.5, "L6-data-crf-f50"), (1.0, "L2-crf")],
        "BiLSTM-CRF": [(0.01, "L6-data-bilstm-f1"), (0.1, "L6-data-bilstm-f10"), (0.5, "L6-data-bilstm-f50"),
                       (1.0, "L3-bilstm-pubmed_w2v-s13")],
        "PubMedBERT full FT": [(0.01, "L6-data-pubmedbert-f1"), (0.1, "L4-pubmedbert-full-f10"),
                               (0.5, "L4-pubmedbert-full-f50"), (1.0, "L4-pubmedbert-full-s13")],
        "PubMedBERT LoRA": [(0.1, "L4-pubmedbert-lora-r8-f10"), (0.5, "L4-pubmedbert-lora-r8-f50"),
                            (1.0, "L4-pubmedbert-lora-r8-f100")],
        "PubMedBERT QLoRA": [(0.1, "L4-pubmedbert-qlora-r8-f10"), (0.5, "L4-pubmedbert-qlora-r8-f50"),
                             (1.0, "L4-pubmedbert-qlora-r8-f100")],
        "GLiNER-BioMed": [(0, "L5-gliner-biomed-base-zeroshot"), (10 / n_train, "L5-gliner-biomed-base-k10"),
                          (50 / n_train, "L5-gliner-biomed-base-k50"), (100 / n_train, "L5-gliner-biomed-base-k100")],
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, ts in zip(axes, ["maccrobat", "bc5cdr", "gold"]):
        for fam, pts in families.items():
            xs, ys = [], []
            for frac, run in pts:
                m = load_metrics(run)
                if m and f1(m, ts) is not None:
                    xs.append(max(frac * n_train, 5))
                    ys.append(f1(m, ts))
            if xs:
                ax.plot(xs, ys, marker="o", label=fam)
        ax.set_xscale("log")
        ax.set_xlabel("training sentences (log; zero-shot plotted at 5)")
        ax.set_ylabel("strict F1")
        ax.set_title(f"Data efficiency - {ts}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "data_efficiency.png")


def fig_synmix():
    plt = _plt()
    ps = [0, 20, 40, 60, 80, 100]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for ts in TEST_SETS:
        ys = [f1(load_metrics(f"L6-synmix-p{p}") or {}, ts) for p in ps]
        if any(y is not None for y in ys):
            ax.plot(ps, ys, marker="o", label=ts)
    ax.set_xlabel("% synthetic sentences in a fixed 4,000-sentence training set")
    ax.set_ylabel("strict F1")
    ax.set_title("Synthetic-to-real mix ratio (PubMedBERT)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "synthetic_mix.png")


def fig_xcorpus():
    plt = _plt()
    rows = [("MACCROBAT only", "L6-xcorpus-maccrobat"), ("BC5CDR only", "L6-xcorpus-bc5cdr"),
            ("Synthetic only", "L6-xcorpus-synthetic"), ("All (mixed)", "L4-pubmedbert-full-s13"),
            ("All (multi-head, routed)", "L4-pubmedbert-multihead-routed")]
    rows = [(n, load_metrics(r)) for n, r in rows if load_metrics(r)]
    mat = np.array([[f1(m, ts) or np.nan for ts in TEST_SETS] for _, m in rows])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    im = ax.imshow(mat, cmap="viridis", vmin=0.2, vmax=1.0)
    ax.set_xticks(range(len(TEST_SETS)))
    ax.set_xticklabels(TEST_SETS)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _ in rows])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] < 0.7 else "black")
    ax.set_title("Cross-corpus transfer (PubMedBERT; rows = training data)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cross_corpus.png")


def fig_speed_accuracy(rows):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, v in rows:
        if not v.get("avg_real") or not v.get("throughput") or "Ensemble" in name:
            continue
        size = 20 + (v.get("params") or 1e5) / 4e6
        ax.scatter(v["throughput"], v["avg_real"][0], s=size, alpha=0.6)
        ax.annotate(name.replace("L4 ", "").replace("L5 ", "").replace("L1 ", "").replace("L2 ", "").replace("L3 ", ""),
                    (v["throughput"], v["avg_real"][0]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("throughput (sentences / second, log; GPU for L3-L5 on Kaggle T4, CPU for L1-L2)")
    ax.set_ylabel("avg strict F1 on real corpora")
    ax.set_title("Speed vs accuracy (bubble size ~ parameters)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "speed_accuracy.png")


def fig_peft():
    plt = _plt()
    runs = [("Full FT", "L4-pubmedbert-full-s13"), ("LoRA r4", "L4-pubmedbert-lora-r4-f100"),
            ("LoRA r8", "L4-pubmedbert-lora-r8-f100"), ("LoRA r16", "L4-pubmedbert-lora-r16-f100"),
            ("QLoRA r8", "L4-pubmedbert-qlora-r8-f100")]
    runs = [(n, load_metrics(r)) for n, r in runs if load_metrics(r)]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / 3
    for j, ts in enumerate(["maccrobat", "bc5cdr", "gold"]):
        ax.bar([i + j * w for i in range(len(runs))], [f1(m, ts) for _, m in runs], w, label=ts)
    labels = []
    for n, m in runs:
        tr = m.get("trainable_params")
        mem = m.get("peak_gpu_mem_gb")
        labels.append(f"{n}\n{tr / 1e6:.2f}M trainable" + (f"\n{mem} GB" if mem else ""))
    ax.set_xticks([i + w for i in range(len(runs))])
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("strict F1")
    ax.set_title("Full fine-tuning vs LoRA vs QLoRA (PubMedBERT, 100% data)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "peft_comparison.png")


def fig_embeddings():
    plt = _plt()
    embs = ["random", "word2vec", "fasttext", "glove", "pubmed_w2v"]
    ms = [(e, load_metrics(f"L3-bilstm-{e}-s13")) for e in embs]
    ms = [(e, m) for e, m in ms if m]
    if not ms:
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.8 / 3
    for j, ts in enumerate(["maccrobat", "bc5cdr", "ncbi"]):
        ax.bar([i + j * w for i in range(len(ms))], [f1(m, ts) for _, m in ms], w, label=ts)
    ax.set_xticks([i + w for i in range(len(ms))])
    ax.set_xticklabels([e for e, _ in ms])
    ax.set_ylabel("strict F1")
    ax.set_title("BiLSTM-CRF embedding initialisation (seed 13)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "embedding_ablation.png")


def fig_seen_unseen(rows_spec=None):
    plt = _plt()
    rows_spec = rows_spec or [("Rules+dict", "L1-rules-traindict"), ("CRF", "L2-crf"),
                              ("BiLSTM", "L3-bilstm-pubmed_w2v-s13"), ("PubMedBERT", "L4-pubmedbert-full-s13"),
                              ("ModernBERT", "L4-bioclinical-modernbert-full-s13"),
                              ("GLiNER 0-shot", "L5-gliner-biomed-bi-base-zeroshot"),
                              ("GLiNER 100-shot", "L5-gliner-biomed-base-k100")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, ts in zip(axes, ["maccrobat", "gold"]):
        names, seen, unseen = [], [], []
        for n, r in rows_spec:
            m = load_metrics(r)
            if not m or ts not in m.get("results", {}):
                continue
            su = m["results"][ts]["seen_unseen_recall"]
            names.append(n)
            seen.append(su["seen"]["recall"])
            unseen.append(su["unseen"]["recall"])
        x = np.arange(len(names))
        ax.bar(x - 0.2, seen, 0.4, label="seen in training")
        ax.bar(x + 0.2, unseen, 0.4, label="unseen")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("recall")
        ax.set_title(f"Seen vs unseen mentions - {ts}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "seen_unseen.png")


def fig_per_type():
    plt = _plt()
    runs = [("Rules+dict", "L1-rules-traindict"), ("CRF", "L2-crf"), ("BiLSTM", "L3-bilstm-pubmed_w2v-s13"),
            ("PubMedBERT", "L4-pubmedbert-full-s13"), ("GLiNER 100-shot", "L5-gliner-biomed-base-k100"),
            ("Qwen QLoRA", "L5-qwen2.5-7b-qlora")]
    types = ["DISEASE", "MEDICATION", "DOSAGE", "SYMPTOM", "PATIENT"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, ts in zip(axes, ["maccrobat", "gold"]):
        names, mat = [], []
        for n, r in runs:
            m = load_metrics(r)
            if not m or ts not in m.get("results", {}):
                continue
            pt = m["results"][ts]["per_type"]
            names.append(n)
            mat.append([pt.get(t, {}).get("f1", np.nan) for t in types])
        mat = np.array(mat)
        im = ax.imshow(mat, cmap="magma", vmin=0, vmax=1)
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels(types, fontsize=7)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if mat[i, j] < 0.6 else "black")
        ax.set_title(f"Per-type F1 - {ts}")
    fig.colorbar(im, ax=axes, fraction=0.02)
    fig.savefig(FIGURES_DIR / "per_type.png", bbox_inches="tight")


# ----------------------------------------------------------------------------- error analysis

def classify_errors(gold_spans, pred_spans):
    """Error taxonomy of Chinchor & Sundheim (MUC) as used by nervaluate."""
    out = Counter()
    examples = defaultdict(list)
    gold_left = set(gold_spans)
    for p in pred_spans:
        if p in gold_left:
            out["correct"] += 1
            gold_left.discard(p)
            continue
        overl = [g for g in gold_spans if g[0] < p[1] and p[0] < g[1]]
        if not overl:
            out["false_positive"] += 1
            examples["false_positive"].append((p, None))
            continue
        g = overl[0]
        gold_left.discard(g)
        if (g[0], g[1]) == (p[0], p[1]):
            out["wrong_type"] += 1
            examples["wrong_type"].append((p, g))
        elif g[2] == p[2]:
            out["boundary"] += 1
            examples["boundary"].append((p, g))
        else:
            out["boundary_and_type"] += 1
            examples["boundary_and_type"].append((p, g))
    for g in gold_left:
        out["missed"] += 1
        examples["missed"].append((None, g))
    return out, examples


def error_analysis(run="L4-pubmedbert-full-s13", test_sets=("maccrobat", "gold")):
    report, md = {}, [f"# Error analysis - {run}\n"]
    for ts in test_sets:
        p = PREDICTIONS_DIR / f"{run}__{ts}.jsonl"
        if not p.exists():
            continue
        pred = {r["id"]: r["pred"] for r in read_jsonl(p)}
        allowed = set(SOURCE_ENTITY_TYPES[ts])
        total, confusion = Counter(), Counter()
        samples = defaultdict(list)
        for r in load_split(f"test_{ts}"):
            if r["id"] not in pred:
                continue
            g = [s for s in spans_from_tags(r["tags"]) if s[2] in allowed]
            q = [s for s in spans_from_tags(pred[r["id"]]) if s[2] in allowed]
            c, ex = classify_errors(g, q)
            total.update(c)
            for kind, items in ex.items():
                for pp, gg in items:
                    if kind in ("wrong_type", "boundary_and_type"):
                        confusion[(gg[2], pp[2])] += 1
                    if len(samples[kind]) < 8:
                        toks = r["tokens"]
                        samples[kind].append({
                            "sentence": " ".join(toks)[:220],
                            "pred": f"{' '.join(toks[pp[0]:pp[1]])} [{pp[2]}]" if pp else None,
                            "gold": f"{' '.join(toks[gg[0]:gg[1]])} [{gg[2]}]" if gg else None})
        n_err = sum(v for k, v in total.items() if k != "correct")
        report[ts] = {"counts": dict(total), "share_of_errors": {k: round(v / max(1, n_err), 3) for k, v in total.items()
                                                                 if k != "correct"},
                      "type_confusion": {f"{a}->{b}": v for (a, b), v in confusion.most_common()},
                      "examples": samples}
        md.append(f"## {ts}\n")
        md.append("| Category | Count | Share of errors |\n|---|---|---|")
        for k in ["missed", "false_positive", "boundary", "wrong_type", "boundary_and_type"]:
            md.append(f"| {k} | {total.get(k, 0)} | {report[ts]['share_of_errors'].get(k, 0):.1%} |")
        md.append(f"\nCorrect: {total.get('correct', 0)}. Most frequent type confusions (gold -> predicted): "
                  + ", ".join(f"{k} ({v})" for k, v in list(report[ts]["type_confusion"].items())[:6]) + "\n")
        for k in ["boundary", "wrong_type", "missed", "false_positive"]:
            md.append(f"**{k}** examples:\n")
            for e in samples[k][:4]:
                md.append(f"- pred: `{e['pred']}` | gold: `{e['gold']}` | _{e['sentence']}_")
            md.append("")
    (RESULTS_DIR / "error_analysis.json").write_text(json.dumps(report, indent=2))
    (RESULTS_DIR / "error_analysis.md").write_text("\n".join(md))
    return report


def main():
    rows = main_table()
    all_runs_csv()
    llm_subset_table()
    fig_data_efficiency()
    fig_synmix()
    fig_xcorpus()
    fig_speed_accuracy(rows)
    fig_peft()
    fig_embeddings()
    fig_seen_unseen()
    fig_per_type()
    error_analysis()
    print((RESULTS_DIR / "main_table.md").read_text())


if __name__ == "__main__":
    main()
