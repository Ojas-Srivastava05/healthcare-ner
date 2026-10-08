# Level 5: GLiNER-BioMed zero-shot / few-shot, plus HunFlair2 as a Level 1 toolkit baseline.
pip("gliner>=0.2.29", "pytorch-crf==0.7.2")

UNI = "Ihor/gliner-biomed-base-v1.0"
BI = "Ihor/gliner-biomed-bi-base-v1.0"
LARGE = "Ihor/gliner-biomed-large-v1.0"


def g(run, model, k=0, seed=13, save=False):
    return (run, f"{sys.executable} -m src.models.gliner_ner --run-name {run} --model {model} --k {k} --seed {seed} "
                 f"--out {OUT}" + (" --save-model" if save else ""))


jobs = [
    g("L5-gliner-biomed-base-zeroshot", UNI),
    g("L5-gliner-biomed-bi-base-zeroshot", BI),
    g("L5-gliner-biomed-large-zeroshot", LARGE),
]
for k in (10, 50, 100):
    jobs.append(g(f"L5-gliner-biomed-base-k{k}", UNI, k, save=(k == 100)))
    jobs.append(g(f"L5-gliner-biomed-bi-base-k{k}", BI, k))
for k in (10, 100):
    jobs.append(g(f"L5-gliner-biomed-base-k{k}-s21", UNI, k, seed=21))

jobs.append(("L4-pubmedbert-multihead", spec_cmd({
    "run_name": "L4-pubmedbert-multihead", "model_name": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    "multi_head": True, "epochs": 3, "lr": 3e-5, "seed": 13})))

HUNFLAIR = r'''
import sys; sys.path.insert(0, "/kaggle/tmp/project")
import json, time
from pathlib import Path
from src.config import TEST_SETS
from src.io_utils import load_split, write_jsonl
from src.models.toolkits import HunFlairNER
m = HunFlairNER()
pred_dir = Path("%s") / "predictions"
n, tt = 0, 0.0
for ts in TEST_SETS:
    recs = load_split(f"test_{ts}")
    t0 = time.time()
    preds = m.predict([r["tokens"] if r["tokens"] else ["."] for r in recs])
    preds = [p if r["tokens"] else [] for r, p in zip(recs, preds)]
    tt += time.time() - t0; n += len(recs)
    write_jsonl(({"id": r["id"], "pred": p} for r, p in zip(recs, preds)), pred_dir / f"L1-hunflair2__{ts}.jsonl")
    print(ts, "done", flush=True)
(pred_dir / "L1-hunflair2__meta.json").write_text(json.dumps({"level": 1, "family": "toolkit", "throughput_sents_per_sec": round(n / tt, 1)}))
''' % OUT
with open("/kaggle/tmp/hunflair_job.py", "w") as f:
    f.write(HUNFLAIR)
jobs.append(("L1-hunflair2", f"{sys.executable} -m venv --system-site-packages /kaggle/tmp/fenv && /kaggle/tmp/fenv/bin/pip install -q flair && /kaggle/tmp/fenv/bin/python /kaggle/tmp/hunflair_job.py"))

print(run_parallel(jobs))
