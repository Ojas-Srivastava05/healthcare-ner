"""Level 4 - transformer token classification (full fine-tuning, LoRA, QLoRA, multi-head).

One explicit PyTorch training loop is used for every variant so the code is easy to read and
does not depend on a specific ``transformers.Trainer`` version.

Key ideas implemented here:

* **subword label alignment** - only the first sub-token of each word carries the word's
  label; the remaining sub-tokens get ``-100`` and are ignored by the loss.
* **PEFT** - ``method="lora"`` trains low-rank adapters on the attention projections plus the
  classifier; ``method="qlora"`` additionally loads the frozen encoder in 4-bit NF4.
* **multi-head** (``multi_head=True``) - a shared encoder with one classifier per corpus. Each
  head is trained only on its own corpus, so BC5CDR sentences no longer teach the model that
  symptoms are ``O``. At inference the heads are merged: each head contributes only the entity
  types its corpus annotates.

Run on Kaggle through ``kaggle/train_transformers.py``; use :class:`TransformerNER` locally for
inference with a saved model directory.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import ID2LABEL, LABEL2ID, LABELS, SOURCE_ENTITY_TYPES, TEST_SETS, set_seed
from ..io_utils import load_split, write_jsonl
from ..tagging import repair_bio, spans_from_tags


@dataclass
class TrainSpec:
    run_name: str
    model_name: str
    method: str = "full"            # full | lora | qlora
    lora_r: int = 8
    lora_alpha: int = 16
    epochs: int = 3
    lr: float = 3e-5
    batch_size: int = 32
    max_length: int = 192
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 13
    train_fraction: float = 1.0
    train_sources: list[str] = field(default_factory=lambda: ["maccrobat", "bc5cdr", "synthetic"])
    synthetic_mix: float | None = None   # fraction of synthetic sentences in a fixed-size training set
    mix_total: int = 4000
    extra_train_file: str | None = None  # e.g. LLM-generated synthetic notes
    multi_head: bool = False
    save_model: bool = False
    dev_limit: int = 3000
    test_limit: int | None = None


# --------------------------------------------------------------------------- data

def select_training_data(spec: TrainSpec) -> list[dict]:
    train = [r for r in load_split("train") if r["source"] in spec.train_sources]
    rng = random.Random(spec.seed)
    if spec.synthetic_mix is not None:
        syn = [r for r in train if r["source"] == "synthetic"]
        real = [r for r in train if r["source"] != "synthetic"]
        n_syn = int(round(spec.mix_total * spec.synthetic_mix))
        train = rng.sample(syn, min(n_syn, len(syn))) + rng.sample(real, min(spec.mix_total - n_syn, len(real)))
    if spec.train_fraction < 1.0:
        train = rng.sample(train, max(1, int(len(train) * spec.train_fraction)))
    if spec.extra_train_file:
        with open(spec.extra_train_file) as f:
            train += [json.loads(line) for line in f if line.strip()]
    rng.shuffle(train)
    return train


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(name, add_prefix_space=True)
    except Exception:  # noqa: BLE001
        tok = AutoTokenizer.from_pretrained(name)
    if not tok.is_fast:
        raise ValueError("a fast tokenizer is required for word_ids() alignment")
    return tok


def encode(records: list[dict], tokenizer, max_length: int, with_labels: bool = True) -> list[dict]:
    feats = []
    for r in records:
        enc = tokenizer(r["tokens"], is_split_into_words=True, truncation=True, max_length=max_length)
        word_ids = enc.word_ids()
        item = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "word_ids": word_ids,
                "source": r.get("source", "")}
        if with_labels:
            labels, prev = [], None
            for w in word_ids:
                if w is None or w == prev:
                    labels.append(-100)
                else:
                    labels.append(LABEL2ID[r["tags"][w]])
                prev = w
            item["labels"] = labels
        feats.append(item)
    return feats


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    out = {
        "input_ids": torch.tensor([b["input_ids"] + [pad_id] * (n - len(b["input_ids"])) for b in batch]),
        "attention_mask": torch.tensor([b["attention_mask"] + [0] * (n - len(b["attention_mask"])) for b in batch]),
    }
    if "labels" in batch[0]:
        out["labels"] = torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch])
    out["sources"] = [b["source"] for b in batch]
    return out


# --------------------------------------------------------------------------- models

HEAD_SOURCES = ["maccrobat", "bc5cdr", "synthetic"]
ROUTE_HEAD = {"maccrobat": "maccrobat", "bc5cdr": "bc5cdr", "ncbi": "bc5cdr", "synthetic": "synthetic", "gold": "synthetic"}


class MultiHeadTagger(nn.Module):
    def __init__(self, model_name: str, heads: list[str] = HEAD_SOURCES):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({h: nn.Linear(hidden, len(LABELS)) for h in heads})

    def forward(self, input_ids, attention_mask, head: str):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.heads[head](self.dropout(h))


def build_model(spec: TrainSpec):
    from transformers import AutoModelForTokenClassification

    if spec.multi_head:
        return MultiHeadTagger(spec.model_name)
    kwargs = dict(num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True)
    if spec.method == "qlora":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["classifier"])
        kwargs["device_map"] = {"": 0}
    model = AutoModelForTokenClassification.from_pretrained(spec.model_name, **kwargs)
    if spec.method in ("lora", "qlora"):
        import peft.import_utils
        import peft.tuners.lora.torchao as lora_torchao
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

        # Kaggle images ship torchao 0.10, which peft >= 0.18 rejects with an ImportError.
        peft.import_utils.is_torchao_available = lambda: False
        lora_torchao.is_torchao_available = lambda: False

        if spec.method == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear) or "Linear" in type(m).__name__}
        targets = [t for t in ("query", "value", "Wqkv", "q_proj", "v_proj") if t in names] or ["query", "value"]
        cfg = LoraConfig(task_type=TaskType.TOKEN_CLS, r=spec.lora_r, lora_alpha=spec.lora_alpha, lora_dropout=0.1,
                         target_modules=targets, modules_to_save=["classifier"])
        model = get_peft_model(model, cfg)
    return model


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# --------------------------------------------------------------------------- decoding

def logits_to_tags(logits: np.ndarray, word_ids: list, n_words: int) -> tuple[list[str], list[float]]:
    tags, probs = ["O"] * n_words, [1.0] * n_words
    seen = set()
    for pos, w in enumerate(word_ids):
        if w is None or w in seen or w >= n_words:
            continue
        seen.add(w)
        row = logits[pos]
        p = np.exp(row - row.max())
        p /= p.sum()
        tags[w] = ID2LABEL[int(p.argmax())]
        probs[w] = float(p.max())
    return repair_bio(tags), probs


def merge_head_predictions(per_head: dict[str, tuple[list[str], list[float]]]) -> list[str]:
    """Each head contributes spans of the types its corpus annotates; overlaps keep the most confident."""
    candidates = []
    for head, (tags, probs) in per_head.items():
        allowed = set(SOURCE_ENTITY_TYPES[head])
        for s, e, t in spans_from_tags(tags):
            if t in allowed:
                candidates.append((float(np.mean(probs[s:e])), s, e, t))
    n = len(next(iter(per_head.values()))[0])
    out, taken = ["O"] * n, [False] * n
    for _, s, e, t in sorted(candidates, reverse=True):
        if any(taken[s:e]):
            continue
        out[s] = f"B-{t}"
        for i in range(s + 1, e):
            out[i] = f"I-{t}"
        for i in range(s, e):
            taken[i] = True
    return out


@torch.no_grad()
def predict_records(model, tokenizer, records: list[dict], max_length: int, device, multi_head: bool = False,
                    batch_size: int = 64, return_probs: bool = False, head: str | None = None):
    model.eval()
    feats = encode(records, tokenizer, max_length, with_labels=False)
    preds, all_probs = [], []
    for i in range(0, len(feats), batch_size):
        chunk = feats[i:i + batch_size]
        batch = collate(chunk, tokenizer.pad_token_id or 0)
        ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            if multi_head:
                head_logits = {h: model(ids, mask, h).float().cpu().numpy() for h in model.heads}
            else:
                logits = model(input_ids=ids, attention_mask=mask).logits.float().cpu().numpy()
        for j, f in enumerate(chunk):
            n_words = len(records[i + j]["tokens"])
            if multi_head:
                per_head = {h: logits_to_tags(lg[j], f["word_ids"], n_words) for h, lg in head_logits.items()}
                preds.append(per_head[head][0] if head else merge_head_predictions(per_head))
                all_probs.append([])
            else:
                tags, probs = logits_to_tags(logits[j], f["word_ids"], n_words)
                preds.append(tags)
                all_probs.append(probs)
    return (preds, all_probs) if return_probs else preds


def quick_f1(records: list[dict], preds: list[list[str]]) -> float:
    tp = fp = fn = 0
    for r, p in zip(records, preds):
        allowed = set(SOURCE_ENTITY_TYPES.get(r["source"], LABELS))
        g = {s for s in spans_from_tags(r["tags"]) if s[2] in allowed}
        q = {s for s in spans_from_tags(p) if s[2] in allowed}
        tp += len(g & q)
        fp += len(q - g)
        fn += len(g - q)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


# --------------------------------------------------------------------------- training

def train(spec: TrainSpec, out_dir: str) -> dict:
    from transformers import get_linear_schedule_with_warmup

    set_seed(spec.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(spec.model_name)
    train_recs = select_training_data(spec)
    dev_recs = [r for r in load_split("dev") if r["source"] in spec.train_sources]
    random.Random(0).shuffle(dev_recs)
    dev_recs = dev_recs[: spec.dev_limit]

    model = build_model(spec)
    if spec.method != "qlora":
        model.to(device)
    total_params, trainable_params = count_params(model)

    feats = encode(train_recs, tokenizer, spec.max_length)
    pad_id = tokenizer.pad_token_id or 0
    if spec.multi_head:
        by_head = {h: [f for f in feats if f["source"] == h] for h in HEAD_SOURCES}
        loaders = {h: DataLoader(fs, batch_size=spec.batch_size, shuffle=True, collate_fn=lambda b: collate(b, pad_id))
                   for h, fs in by_head.items() if fs}
        steps_per_epoch = sum(len(dl) for dl in loaders.values())
    else:
        loader = DataLoader(feats, batch_size=spec.batch_size, shuffle=True, collate_fn=lambda b: collate(b, pad_id))
        steps_per_epoch = len(loader)

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=spec.lr, weight_decay=spec.weight_decay)
    total_steps = steps_per_epoch * spec.epochs
    sched = get_linear_schedule_with_warmup(optim, int(spec.warmup_ratio * total_steps), total_steps)
    use_amp = device.type == "cuda" and spec.method != "qlora"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def step(batch, head=None):
        ids, mask, labels = (batch[k].to(device) for k in ("input_ids", "attention_mask", "labels"))
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            if spec.multi_head:
                logits = model(ids, mask, head)
            else:
                logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits.float().view(-1, logits.size(-1)), labels.view(-1))
        optim.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optim)
        scaler.update()
        sched.step()
        return loss.item()

    history, best_f1, best_state = [], -1.0, None
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(spec.epochs):
        model.train()
        losses = []
        if spec.multi_head:
            iters = {h: iter(dl) for h, dl in loaders.items()}
            schedule = [h for h, dl in loaders.items() for _ in range(len(dl))]
            random.Random(spec.seed + epoch).shuffle(schedule)
            for h in schedule:
                losses.append(step(next(iters[h]), h))
        else:
            for batch in loader:
                losses.append(step(batch))
        dev_preds = predict_records(model, tokenizer, dev_recs, spec.max_length, device, spec.multi_head)
        f1 = quick_f1(dev_recs, dev_preds)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "dev_f1": round(f1, 4)})
        print(f"[{spec.run_name}] epoch {epoch + 1} loss {np.mean(losses):.4f} dev F1 {f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                          if v.dtype.is_floating_point}
    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    pred_dir = Path(out_dir) / "predictions"
    n_sents, t_pred = 0, 0.0
    for ts in TEST_SETS:
        recs = load_split(f"test_{ts}")[: spec.test_limit]
        t1 = time.time()
        preds = predict_records(model, tokenizer, recs, spec.max_length, device, spec.multi_head)
        t_pred += time.time() - t1
        n_sents += len(recs)
        write_jsonl(({"id": r["id"], "pred": p} for r, p in zip(recs, preds)), pred_dir / f"{spec.run_name}__{ts}.jsonl")
        if spec.multi_head:
            routed = predict_records(model, tokenizer, recs, spec.max_length, device, True, head=ROUTE_HEAD[ts])
            write_jsonl(({"id": r["id"], "pred": p} for r, p in zip(recs, routed)),
                        pred_dir / f"{spec.run_name}-routed__{ts}.jsonl")

    meta = {
        "spec": asdict(spec),
        "level": 4,
        "family": "transformer",
        "n_train_sentences": len(train_recs),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "train_time_sec": round(train_time, 1),
        "throughput_sents_per_sec": round(n_sents / t_pred, 1) if t_pred else None,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
        "best_dev_f1": round(best_f1, 4),
        "history": history,
    }
    (pred_dir / f"{spec.run_name}__meta.json").write_text(json.dumps(meta, indent=2))
    if spec.multi_head:
        (pred_dir / f"{spec.run_name}-routed__meta.json").write_text(json.dumps({**meta, "routing": ROUTE_HEAD}, indent=2))

    if spec.save_model and not spec.multi_head:
        save_dir = Path(out_dir) / "models" / spec.run_name
        if spec.method in ("lora", "qlora"):
            model.save_pretrained(save_dir)
        else:
            model.half().save_pretrained(save_dir, safe_serialization=True)
        tokenizer.save_pretrained(save_dir)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


# --------------------------------------------------------------------------- local inference

class TransformerNER:
    """Inference wrapper for a saved token-classification model directory."""

    def __init__(self, model_dir: str | Path, device: str | None = None, max_length: int = 256):
        from transformers import AutoModelForTokenClassification

        self.tokenizer = load_tokenizer(str(model_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(model_dir), dtype=torch.float32)
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.max_length = max_length
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        recs = [{"tokens": t} for t in batch]
        return predict_records(self.model, self.tokenizer, recs, self.max_length, self.device)

    def predict_with_probs(self, batch: list[list[str]]):
        recs = [{"tokens": t} for t in batch]
        return predict_records(self.model, self.tokenizer, recs, self.max_length, self.device, return_probs=True)

    @torch.no_grad()
    def word_logits(self, batch: list[list[str]], batch_size: int = 64) -> list[np.ndarray]:
        """First-subword logits per word, shape (n_words, n_labels); truncated words get uniform logits."""
        feats = encode([{"tokens": t} for t in batch], self.tokenizer, self.max_length, with_labels=False)
        out = []
        for i in range(0, len(feats), batch_size):
            chunk = feats[i:i + batch_size]
            b = collate(chunk, self.tokenizer.pad_token_id or 0)
            logits = self.model(input_ids=b["input_ids"].to(self.device),
                                attention_mask=b["attention_mask"].to(self.device)).logits.float().cpu().numpy()
            for j, f in enumerate(chunk):
                n = len(batch[i + j])
                arr = np.zeros((n, logits.shape[-1]), dtype=np.float32)
                seen = set()
                for pos, w in enumerate(f["word_ids"]):
                    if w is None or w in seen or w >= n:
                        continue
                    seen.add(w)
                    arr[w] = logits[j, pos]
                out.append(arr)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="JSON TrainSpec")
    ap.add_argument("--out", default=os.environ.get("NER_OUT", "outputs"))
    args = ap.parse_args()
    s = TrainSpec(**json.loads(args.spec))
    print(json.dumps(train(s, args.out), indent=2)[:2000])
