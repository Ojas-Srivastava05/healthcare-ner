# Level 4 PEFT comparison + Level 6 research experiments (PubMedBERT backbone).
pip("bitsandbytes>=0.45")

BASE = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
jobs = []


def add(name, **kw):
    spec = {"run_name": name, "model_name": BASE, "epochs": 3, "lr": 3e-5, "seed": 13, **kw}
    jobs.append((name, spec_cmd(spec)))


# Full FT vs LoRA vs QLoRA across training-set sizes
for frac in (0.1, 0.5, 1.0):
    tag = f"f{int(frac * 100)}"
    if frac < 1.0:
        add(f"L4-pubmedbert-full-{tag}", train_fraction=frac, epochs=5 if frac == 0.1 else 3)
    add(f"L4-pubmedbert-lora-r8-{tag}", method="lora", lora_r=8, lora_alpha=16, lr=5e-4, epochs=5, train_fraction=frac)
    add(f"L4-pubmedbert-qlora-r8-{tag}", method="qlora", lora_r=8, lora_alpha=16, lr=5e-4, epochs=5, train_fraction=frac,
        batch_size=16)
for r in (4, 16):
    add(f"L4-pubmedbert-lora-r{r}-f100", method="lora", lora_r=r, lora_alpha=2 * r, lr=5e-4, epochs=5)

# Data-efficiency curve (1% point; 10/50/100% come from the runs above / main job)
add("L6-data-pubmedbert-f1", train_fraction=0.01, epochs=15)

# Synthetic-to-real mix ratio at a fixed training-set size
for p in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
    add(f"L6-synmix-p{int(p * 100)}", synthetic_mix=p, mix_total=4000, epochs=4)

# Cross-corpus matrix: train on one corpus, test on all
for src_name in ("maccrobat", "bc5cdr", "synthetic"):
    add(f"L6-xcorpus-{src_name}", train_sources=[src_name], epochs=4 if src_name != "bc5cdr" else 3)

# Multi-corpus training with one head per corpus
add("L4-pubmedbert-multihead", multi_head=True, epochs=3)

results = run_parallel(jobs)
print("results:", results)
