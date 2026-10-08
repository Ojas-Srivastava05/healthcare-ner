# Level 3: BiLSTM-CRF embedding ablation, seeds, and data-efficiency points.
pip("pytorch-crf==0.7.2")

from src.io_utils import load_split
from src.models.bilstm_crf import load_pretrained_vectors

EMBEDDINGS = ["random", "word2vec", "fasttext", "glove", "pubmed_w2v"]
train_recs = load_split("train")
for emb in EMBEDDINGS[1:]:
    v = load_pretrained_vectors(emb, train_recs)
    print(f"precomputed {emb}: {len(v)} vectors", flush=True)


def cmd(run, emb, seed=13, frac=1.0, save=False, epochs=15):
    return (run, f"{sys.executable} -m src.models.bilstm_crf --run-name {run} --embedding {emb} --seed {seed} "
                 f"--train-fraction {frac} --epochs {epochs} --out {OUT}" + (" --save-model" if save else ""))


jobs = [cmd(f"L3-bilstm-{e}-s13", e, save=e in ("pubmed_w2v", "random")) for e in EMBEDDINGS]
for seed in (21, 42):
    jobs += [cmd(f"L3-bilstm-pubmed_w2v-s{seed}", "pubmed_w2v", seed), cmd(f"L3-bilstm-random-s{seed}", "random", seed)]
for frac, ep in ((0.01, 40), (0.1, 25), (0.5, 15)):
    jobs.append(cmd(f"L6-data-bilstm-f{int(frac * 100)}", "pubmed_w2v", 13, frac, epochs=ep))

# LoRA reruns (the first PEFT job hit a peft/torchao version clash; QLoRA was unaffected).
BASE = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
for frac in (0.1, 0.5, 1.0):
    name = f"L4-pubmedbert-lora-r8-f{int(frac * 100)}"
    jobs.insert(0, (name, spec_cmd({"run_name": name, "model_name": BASE, "method": "lora", "lora_r": 8, "lora_alpha": 16,
                                    "lr": 5e-4, "epochs": 5, "train_fraction": frac, "seed": 13})))
for r in (4, 16):
    name = f"L4-pubmedbert-lora-r{r}-f100"
    jobs.insert(0, (name, spec_cmd({"run_name": name, "model_name": BASE, "method": "lora", "lora_r": r, "lora_alpha": 2 * r,
                                    "lr": 5e-4, "epochs": 5, "seed": 13})))

print(run_parallel(jobs))
