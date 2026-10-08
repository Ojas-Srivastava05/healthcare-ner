# Quick end-to-end check of the risky code paths before the long jobs.
pip("bitsandbytes>=0.45")
common = {"epochs": 1, "train_fraction": 0.03, "dev_limit": 200, "test_limit": 100}
jobs = [
    ("smk-modernbert", spec_cmd({"run_name": "smk-modernbert", "model_name": "thomas-sounack/BioClinical-ModernBERT-base", "lr": 5e-5, **common})),
    ("smk-qlora", spec_cmd({"run_name": "smk-qlora", "model_name": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", "method": "qlora", "lr": 5e-4, "batch_size": 16, **common})),
    ("smk-multihead", spec_cmd({"run_name": "smk-multihead", "model_name": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", "multi_head": True, **common})),
    ("smk-biobert", spec_cmd({"run_name": "smk-biobert", "model_name": "dmis-lab/biobert-base-cased-v1.2", "save_model": True, **common})),
]
print(run_parallel(jobs))
subprocess.run(f"tail -n 25 {OUT}/logs/*.log", shell=True)
