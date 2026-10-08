# Level 6: PubMedBERT trained with LLM-generated silver notes (extra_train_file).
# Needs kaggle/extra_data/llm_synthetic.jsonl in the uploaded dataset.
import os
from pathlib import Path

BASE = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
EXTRA = "data/processed/llm_synthetic.jsonl"

extra_path = Path(EXTRA)
print(f"extra_train_file={extra_path} exists={extra_path.exists()} size={extra_path.stat().st_size if extra_path.exists() else 0}", flush=True)
if not extra_path.exists():
    raise SystemExit(f"missing {EXTRA}; dataset upload did not include llm_synthetic.jsonl")

jobs = []

# Real + template synthetic + LLM silver notes
jobs.append(("L6-llmsynth-pubmedbert", spec_cmd({
    "run_name": "L6-llmsynth-pubmedbert",
    "model_name": BASE,
    "lr": 3e-5,
    "epochs": 3,
    "seed": 13,
    "train_sources": ["maccrobat", "bc5cdr", "synthetic"],
    "extra_train_file": EXTRA,
    "save_model": False,
})))

# LLM notes replace template synthetic
jobs.append(("L6-llmsynth-only-mix", spec_cmd({
    "run_name": "L6-llmsynth-only-mix",
    "model_name": BASE,
    "lr": 3e-5,
    "epochs": 3,
    "seed": 13,
    "train_sources": ["maccrobat", "bc5cdr"],
    "extra_train_file": EXTRA,
    "save_model": False,
})))

print(f"launching {len(jobs)} jobs; cuda={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
print(run_parallel(jobs), flush=True)
