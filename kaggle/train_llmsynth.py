# Level 6: PubMedBERT trained with LLM-generated silver notes (extra_train_file).
# Needs kaggle/extra_data/llm_synthetic.jsonl in the uploaded dataset.
BASE = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
EXTRA = "data/processed/llm_synthetic.jsonl"  # copied from dataset root by bootstrap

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

# LLM notes replace template synthetic (budget permitting; same GPU session)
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

print(run_parallel(jobs))
