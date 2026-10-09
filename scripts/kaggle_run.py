"""Run training jobs on Kaggle GPUs and fetch their outputs.

Usage::

    python scripts/kaggle_run.py upload-data              # (re)publish private dataset with data + code
    python scripts/kaggle_run.py run kaggle/train_transformers.py --slug ner-transformers --timeout 32400
    python scripts/kaggle_run.py status ner-transformers
    python scripts/kaggle_run.py fetch ner-transformers

Each job script starts with ``from kaggle_bootstrap import *`` semantics: the bootstrap
prelude (``kaggle/bootstrap.py``) is prepended automatically. It unpacks the project code and
processed data from the private dataset, so Kaggle runs exactly the same code as local runs.
Kaggle-side outputs written to ``/kaggle/working`` are downloaded into ``kaggle/_outputs/<slug>``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "kaggle" / "_build"
OUTPUTS = ROOT / "kaggle" / "_outputs"
DATASET_SLUG = "healthcare-ner-data"


def api():
    token_file = Path.home() / ".kaggle" / "access_token"
    if "KAGGLE_API_TOKEN" not in os.environ and token_file.exists():
        os.environ["KAGGLE_API_TOKEN"] = token_file.read_text().strip()
    from kaggle.api.kaggle_api_extended import KaggleApi

    a = KaggleApi()
    a.authenticate()
    return a


def username(a) -> str:
    return a.get_config_value(a.CONFIG_NAME_USER) or os.environ["KAGGLE_USERNAME"]


def upload_data() -> None:
    a = api()
    user = username(a)
    stage = BUILD / "dataset"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for p in (ROOT / "data" / "processed").glob("*.jsonl"):
        shutil.copy2(p, stage / p.name)
    shutil.copy2(ROOT / "configs" / "experiments.yaml", stage / "experiments.yaml")
    with zipfile.ZipFile(stage / "code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in (ROOT / "src").rglob("*.py"):
            z.write(p, p.relative_to(ROOT))
        for p in (ROOT / "data" / "gold").glob("*.txt"):
            z.write(p, p.relative_to(ROOT))
    extra = ROOT / "kaggle" / "extra_data"
    if extra.exists():
        for p in extra.glob("*"):
            if p.is_file():
                shutil.copy2(p, stage / p.name)
    meta = {"title": "Healthcare NER data", "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "CC-BY-4.0"}]}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    try:
        a.dataset_status(f"{user}/{DATASET_SLUG}")
        exists = True
    except Exception:
        exists = False
    if exists:
        a.dataset_create_version(str(stage), version_notes=time.strftime("%Y-%m-%d %H:%M"), quiet=True, dir_mode="zip")
    else:
        a.dataset_create_new(str(stage), public=False, quiet=True, dir_mode="zip")
    print(f"dataset {user}/{DATASET_SLUG} uploaded; waiting until ready...")
    for _ in range(60):
        try:
            if str(a.dataset_status(f"{user}/{DATASET_SLUG}")).lower().endswith("ready"):
                print("ready")
                return
        except Exception as e:  # noqa: BLE001
            print("status error", e)
        time.sleep(10)


def push(script: Path, slug: str, gpu: bool = True, internet: bool = True) -> str:
    a = api()
    user = username(a)
    stage = BUILD / "kernels" / slug
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    bootstrap = (ROOT / "kaggle" / "bootstrap.py").read_text()
    (stage / "script.py").write_text(bootstrap + "\n\n# ===== job: " + script.name + " =====\n" + script.read_text())
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": str(gpu).lower(),
        "enable_internet": str(internet).lower(),
        "dataset_sources": [f"{user}/{DATASET_SLUG}"],
        "machine_shape": "NvidiaTeslaT4" if gpu else "None",
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    res = a.kernels_push(str(stage))
    err = getattr(res, "error", None) or getattr(res, "errorMessage", None)
    if err:
        raise SystemExit(f"push failed: {err}")
    return f"{user}/{slug}"


def status(slug: str) -> str:
    a = api()
    s = a.kernels_status(f"{username(a)}/{slug}")
    raw = str(getattr(s, "status", s)).lower()
    msg = getattr(s, "failure_message", None) or getattr(s, "failureMessage", None)
    return raw.split(".")[-1] + (f" ({msg})" if msg else "")


def fetch(slug: str) -> Path:
    a = api()
    out = OUTPUTS / slug
    out.mkdir(parents=True, exist_ok=True)
    a.kernels_output(f"{username(a)}/{slug}", path=str(out), force=True)
    return out


def wait(slug: str, timeout: int, interval: int = 60) -> str:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            st = status(slug)
        except Exception as e:  # noqa: BLE001
            st = f"poll-error {e}"
        if st != last:
            print(time.strftime("%H:%M:%S"), slug, st, flush=True)
            last = st
        if st.startswith(("complete", "error", "cancel")):
            return st
        time.sleep(interval)
    return "timeout"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("upload-data")
    r = sub.add_parser("run")
    r.add_argument("script", type=Path)
    r.add_argument("--slug", required=True)
    r.add_argument("--timeout", type=int, default=43200)
    r.add_argument("--cpu", action="store_true")
    r.add_argument("--no-wait", action="store_true")
    for name in ("status", "fetch", "wait"):
        p = sub.add_parser(name)
        p.add_argument("slug")
        p.add_argument("--timeout", type=int, default=43200)
    args = ap.parse_args()

    if args.cmd == "upload-data":
        upload_data()
    elif args.cmd == "run":
        print("pushed", push(args.script, args.slug, gpu=not args.cpu))
        if not args.no_wait:
            st = wait(args.slug, args.timeout)
            print("final:", st)
            print("outputs in", fetch(args.slug))
            sys.exit(0 if st.startswith("complete") else 1)
    elif args.cmd == "status":
        print(status(args.slug))
    elif args.cmd == "wait":
        print(wait(args.slug, args.timeout))
    elif args.cmd == "fetch":
        print(fetch(args.slug))


if __name__ == "__main__":
    main()
