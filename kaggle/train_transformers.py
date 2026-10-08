# Level 4 main comparison: four encoders x three seeds, full fine-tuning.
MODELS = {
    "bert-base": ("bert-base-cased", 3e-5),
    "biobert": ("dmis-lab/biobert-base-cased-v1.2", 3e-5),
    "pubmedbert": ("microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", 3e-5),
    "bioclinical-modernbert": ("thomas-sounack/BioClinical-ModernBERT-base", 5e-5),
}
SEEDS = [13, 21, 42]

jobs = []
for seed in SEEDS:
    for short, (name, lr) in MODELS.items():
        spec = {"run_name": f"L4-{short}-full-s{seed}", "model_name": name, "lr": lr, "epochs": 3, "seed": seed,
                "save_model": seed == 13}
        jobs.append((spec["run_name"], spec_cmd(spec)))

results = run_parallel(jobs)
print("results:", results)
