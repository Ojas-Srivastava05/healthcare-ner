# ===== bootstrap (prepended to every Kaggle job by scripts/kaggle_run.py) =====
import glob
import os
import shutil
import subprocess
import sys
import zipfile

_cfg = glob.glob("/kaggle/input/**/experiments.yaml", recursive=True)
if not _cfg:
    subprocess.run("find /kaggle/input -maxdepth 6 | head -50", shell=True)
    raise SystemExit("healthcare-ner-data dataset not attached")
DATA_IN = os.path.dirname(_cfg[0])
PROJECT = "/kaggle/tmp/project"
OUT = "/kaggle/working"
os.makedirs(PROJECT, exist_ok=True)
_zip = glob.glob("/kaggle/input/**/code.zip", recursive=True)
if _zip:
    with zipfile.ZipFile(_zip[0]) as _z:
        _z.extractall(PROJECT)
else:  # Kaggle auto-extracts uploaded archives
    _src = [p for p in glob.glob("/kaggle/input/**/src/config.py", recursive=True)]
    _code_root = os.path.dirname(os.path.dirname(_src[0]))
    shutil.copytree(_code_root, PROJECT, dirs_exist_ok=True)
os.makedirs(os.path.join(PROJECT, "data", "processed"), exist_ok=True)
os.makedirs(os.path.join(PROJECT, "configs"), exist_ok=True)
for _f in glob.glob(os.path.join(DATA_IN, "*.jsonl")):
    shutil.copy2(_f, os.path.join(PROJECT, "data", "processed"))
shutil.copy2(os.path.join(DATA_IN, "experiments.yaml"), os.path.join(PROJECT, "configs", "experiments.yaml"))
os.environ["NER_PROJECT_ROOT"] = PROJECT
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)


def out_path(*parts):
    p = os.path.join(OUT, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


print("bootstrap ok; data files:", sorted(os.listdir(os.path.join(PROJECT, "data", "processed"))), flush=True)


def run_parallel(commands, n_gpus=None, log_dir=None):
    """Run shell commands, one per GPU at a time. ``commands`` is a list of (name, cmd)."""
    import time as _time

    import torch as _torch

    n_gpus = n_gpus or max(1, _torch.cuda.device_count())
    log_dir = log_dir or out_path("logs", "x")
    log_dir = os.path.dirname(log_dir)
    queue, running, results = list(commands), {}, {}
    while queue or running:
        for gpu in range(n_gpus):
            if gpu not in running and queue:
                name, cmd = queue.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), NER_OUT=OUT)
                logf = open(os.path.join(log_dir, f"{name}.log"), "w")
                running[gpu] = (name, subprocess.Popen(cmd, shell=True, env=env, stdout=logf, stderr=subprocess.STDOUT), logf, _time.time())
                print(f"[launch] {name} on GPU {gpu}", flush=True)
        for gpu, (name, proc, logf, t0) in list(running.items()):
            if proc.poll() is not None:
                logf.close()
                results[name] = proc.returncode
                tail = open(os.path.join(log_dir, f"{name}.log")).read().splitlines()[-4:]
                print(f"[done] {name} rc={proc.returncode} {(_time.time() - t0) / 60:.1f} min | " + " | ".join(tail), flush=True)
                del running[gpu]
        _time.sleep(5)
    return results


def spec_cmd(spec):
    import json as _json
    import shlex as _shlex

    return f"{sys.executable} -m src.models.transformer_ner --spec {_shlex.quote(_json.dumps(spec))} --out {OUT}"
