"""Lightweight experiment tracking.

Logs to MLflow (``mlruns/``) when ``mlflow`` is importable, and always appends a JSON line to
``results/experiments.jsonl`` so runs are tracked even without MLflow.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager

from .config import RESULTS_DIR, ROOT


@contextmanager
def track_run(name: str, params: dict | None = None):
    record = {"run": name, "params": params or {}, "metrics": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        import mlflow

        mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
        mlflow.set_experiment("healthcare-ner")
        run = mlflow.start_run(run_name=name)
        if params:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
    except Exception:
        mlflow, run = None, None
    start = time.perf_counter()
    try:
        yield record["metrics"]
    finally:
        record["duration_sec"] = round(time.perf_counter() - start, 2)
        if run is not None:
            flat = {k: v for k, v in record["metrics"].items() if isinstance(v, (int, float))}
            if flat:
                mlflow.log_metrics(flat)
            mlflow.end_run()
        with open(RESULTS_DIR / "experiments.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
