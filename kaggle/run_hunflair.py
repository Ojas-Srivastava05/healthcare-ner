# Level 1: HunFlair2 (Sänger et al., 2024) as an off-the-shelf biomedical NER baseline.
pip("flair")

import json
import time
from pathlib import Path

from src.config import TEST_SETS
from src.io_utils import load_split, write_jsonl
from src.models.toolkits import HunFlairNER

m = HunFlairNER()
pred_dir = Path(OUT) / "predictions"
n, tt = 0, 0.0
for ts in TEST_SETS:
    recs = load_split(f"test_{ts}")
    t0 = time.time()
    preds = m.predict([r["tokens"] if r["tokens"] else ["."] for r in recs])
    preds = [p if r["tokens"] else [] for r, p in zip(recs, preds)]
    tt += time.time() - t0
    n += len(recs)
    write_jsonl(({"id": r["id"], "pred": p} for r, p in zip(recs, preds)), pred_dir / f"L1-hunflair2__{ts}.jsonl")
    print(ts, "done", round(time.time() - t0), "s", flush=True)
(pred_dir / "L1-hunflair2__meta.json").write_text(json.dumps({"level": 1, "family": "toolkit",
                                                              "throughput_sents_per_sec": round(n / tt, 1)}))
