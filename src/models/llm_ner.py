"""Level 5 - Large language models for clinical NER.

Four settings, all with Qwen2.5-7B-Instruct loaded in 4-bit (NF4) so it fits a 16 GB T4:

* ``zeroshot``   - instructions + type definitions, JSON output.
* ``fewshot``    - same prompt plus 5 worked examples as chat turns.
* ``tuned``      - QLoRA instruction tuning on training sentences (loss on the answer only).
* ``tuned-sc``   - the tuned model with *self-consistency*: sample 5 answers and keep the spans
  that at least 3 of them agree on (Wang et al., 2023, adapted to span extraction).

The LLM returns entity *strings*; we align them back to tokens by exact (case-insensitive)
sub-sequence matching, which is where most LLM-NER errors come from (see docs/05).
Also: ``generate_notes`` writes free-text synthetic clinical notes for the data-llm-synth step.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

from ..config import ENTITY_TYPES, SOURCE_ENTITY_TYPES, TEST_SETS, set_seed
from ..io_utils import load_split, write_jsonl
from ..tagging import spans_from_tags, tags_from_spans, tokenize

DEFINITIONS = {
    "DISEASE": "a diagnosed disease, disorder, syndrome or injury (e.g. influenza, type 2 diabetes)",
    "MEDICATION": "a drug or chemical substance given or taken (e.g. ibuprofen, metformin)",
    "DOSAGE": "the amount or strength of a medication (e.g. 400 mg, 2 puffs)",
    "SYMPTOM": "a sign or symptom the patient experiences or shows (e.g. fever, chest pain)",
    "PATIENT": "the name of the patient (e.g. John Doe)",
}
SYSTEM = "You are a careful clinical named-entity recognition system. You answer with JSON only."


def build_prompt(tokens: list[str], types: list[str]) -> str:
    defs = "\n".join(f"- {t}: {DEFINITIONS[t]}" for t in types)
    return (f"Extract all entities of these types from the sentence.\n{defs}\n"
            "Copy each entity exactly as it appears in the sentence. Return "
            '{"entities": [{"text": "...", "type": "..."}]} and an empty list if there are none.\n\n'
            f"Sentence: {' '.join(tokens)}")


def answer_json(tokens: list[str], tags: list[str], types: list[str]) -> str:
    ents = [{"text": " ".join(tokens[s:e]), "type": t} for s, e, t in spans_from_tags(tags) if t in types]
    return json.dumps({"entities": ents})


def parse_answer(text: str) -> list[tuple[str, str]]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return [(a, b) for a, b in re.findall(r'"text"\s*:\s*"([^"]+)"\s*,\s*"type"\s*:\s*"([A-Z]+)"', text)]
    out = []
    for e in data.get("entities", []) if isinstance(data, dict) else []:
        if isinstance(e, dict) and isinstance(e.get("text"), str) and str(e.get("type", "")).upper() in ENTITY_TYPES:
            out.append((e["text"], str(e["type"]).upper()))
    return out


def align(tokens: list[str], ents: list[tuple[str, str]]) -> list[tuple[int, int, str]]:
    """Map entity strings to token spans (first unused exact match, case-insensitive)."""
    low = [t.lower() for t in tokens]
    used, spans = [False] * len(tokens), []
    for text, typ in sorted(ents, key=lambda x: -len(x[0])):
        piece = [p[0].lower() for p in tokenize(text)]
        n = len(piece)
        if not n:
            continue
        for s in range(len(tokens) - n + 1):
            if low[s:s + n] == piece and not any(used[s:s + n]):
                spans.append((s, s + n, typ))
                for i in range(s, s + n):
                    used[i] = True
                break
    return spans


def few_shot_examples(k: int = 5, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    train = load_split("train")
    pool = [r for r in train if r["source"] in ("maccrobat", "synthetic") and 4 <= len(r["tokens"]) <= 30
            and len({t for _, _, t in spans_from_tags(r["tags"])}) >= 2]
    return rng.sample(pool, k)


class LLMNER:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", adapter: str | None = None, shots: int = 0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map={"": 0},
                                                          dtype=torch.float16)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.shots = few_shot_examples(shots) if shots else []

    def messages(self, tokens: list[str], types: list[str]) -> list[dict]:
        msgs = [{"role": "system", "content": SYSTEM}]
        for ex in self.shots:
            msgs.append({"role": "user", "content": build_prompt(ex["tokens"], types)})
            msgs.append({"role": "assistant", "content": answer_json(ex["tokens"], ex["tags"], types)})
        msgs.append({"role": "user", "content": build_prompt(tokens, types)})
        return msgs

    def generate(self, prompts: list[str], max_new_tokens: int = 256, sample: bool = False, n: int = 1,
                 batch_size: int = 8) -> list[list[str]]:
        import torch

        outs: list[list[str]] = []
        for i in range(0, len(prompts), batch_size):
            enc = self.tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=sample,
                                          temperature=0.7 if sample else None, top_p=0.95 if sample else None,
                                          num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            outs.extend(texts[j * n:(j + 1) * n] for j in range(len(texts) // n))
        return outs

    def predict(self, batch: list[list[str]], types: list[str] | None = None, self_consistency: int = 0,
                batch_size: int = 8) -> list[list[str]]:
        types = types or ENTITY_TYPES
        prompts = [self.tok.apply_chat_template(self.messages(t, types), add_generation_prompt=True, tokenize=False)
                   for t in batch]
        if self_consistency:
            samples = self.generate(prompts, sample=True, n=self_consistency, batch_size=max(1, batch_size // 2))
        else:
            samples = self.generate(prompts, batch_size=batch_size)
        preds = []
        for toks, outs in zip(batch, samples):
            votes = Counter(s for o in outs for s in set(align(toks, [e for e in parse_answer(o) if e[1] in types])))
            need = (len(outs) // 2) + 1
            spans = [s for s, c in votes.items() if c >= need]
            spans.sort(key=lambda s: (-votes[s], s[0]))
            taken, keep = set(), []
            for s, e, t in spans:
                if not taken & set(range(s, e)):
                    keep.append((s, e, t))
                    taken |= set(range(s, e))
            preds.append(tags_from_spans(len(toks), keep))
        return preds


def qlora_tune(model_name: str, out_dir: str, n_train: int = 3000, epochs: int = 1, seed: int = 13) -> str:
    """QLoRA instruction tuning; the loss is computed on the JSON answer tokens only."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map={"": 0},
                                                 dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    rng = random.Random(seed)
    train = [r for r in load_split("train") if 3 <= len(r["tokens"]) <= 60]
    by_src: dict[str, list[dict]] = {}
    for r in train:
        by_src.setdefault(r["source"], []).append(r)
    per = n_train // len(by_src)
    data = [r for rs in by_src.values() for r in rng.sample(rs, min(per, len(rs)))]
    rng.shuffle(data)

    examples = []
    for r in data:
        types = SOURCE_ENTITY_TYPES[r["source"]]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(r["tokens"], types)}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        answer = answer_json(r["tokens"], r["tags"], types) + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(answer, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[:512]
        labels = ([-100] * len(p_ids) + a_ids)[:512]
        examples.append((ids, labels))

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    bs, accum = 4, 4
    total = epochs * (len(examples) // (bs * accum))
    sched = get_cosine_schedule_with_warmup(optim, int(0.05 * total), total)
    model.train()
    step, t0 = 0, time.time()
    for _ in range(epochs):
        for i in range(0, len(examples) - bs + 1, bs):
            chunk = examples[i:i + bs]
            L = max(len(x[0]) for x in chunk)
            ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in chunk]).cuda()
            lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in chunk]).cuda()
            att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in chunk]).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / accum
            loss.backward()
            if (i // bs + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(f"step {step}/{total} loss {loss.item() * accum:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


def eval_subset(ts: str, n: int) -> list[dict]:
    recs = [r for r in load_split(f"test_{ts}") if r["tokens"]]
    return recs if len(recs) <= n else random.Random(0).sample(recs, n)


def run_eval(run_name: str, ner: LLMNER, out_dir: str, n_per_set: int, self_consistency: int = 0, extra: dict | None = None):
    pred_dir = Path(out_dir) / "predictions"
    n, tt = 0, 0.0
    for ts in TEST_SETS:
        recs = eval_subset(ts, n_per_set)
        t0 = time.time()
        preds = ner.predict([r["tokens"] for r in recs], SOURCE_ENTITY_TYPES[ts], self_consistency)
        tt += time.time() - t0
        n += len(recs)
        write_jsonl(({"id": r["id"], "pred": p} for r, p in zip(recs, preds)), pred_dir / f"{run_name}__{ts}.jsonl")
        print(f"[{run_name}] {ts}: {len(recs)} sentences in {time.time() - t0:.0f}s", flush=True)
    meta = {"level": 5, "family": "llm", "n_per_set": n_per_set, "self_consistency": self_consistency,
            "throughput_sents_per_sec": round(n / tt, 2), **(extra or {})}
    (pred_dir / f"{run_name}__meta.json").write_text(json.dumps(meta, indent=2))


NOTE_PROMPT = ("Write a realistic, de-identified-style {kind} for a fictional patient named {name}. "
               "Mention {n_dx} diagnosis(es), {n_sx} symptom(s) and {n_rx} medication(s) with dose and frequency. "
               "Use natural clinical style ({style}). 3 to 6 sentences. Output only the note.")


def generate_notes(model_name: str, n_notes: int, out_path: str, seed: int = 0):
    from faker import Faker

    fake = Faker()
    Faker.seed(seed)
    rng = random.Random(seed)
    ner = LLMNER(model_name)
    kinds = ["discharge summary", "clinic progress note", "emergency department note", "telehealth note",
             "medication reconciliation note", "referral letter"]
    styles = ["full sentences", "terse with common abbreviations", "SOAP format", "narrative"]
    prompts, metas = [], []
    for i in range(n_notes):
        meta = {"kind": rng.choice(kinds), "name": fake.name(), "n_dx": rng.randint(1, 2), "n_sx": rng.randint(1, 3),
                "n_rx": rng.randint(1, 3), "style": rng.choice(styles)}
        msgs = [{"role": "user", "content": NOTE_PROMPT.format(**meta)}]
        prompts.append(ner.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
        metas.append(meta)
    outs = ner.generate(prompts, max_new_tokens=320, sample=True, batch_size=16)
    write_jsonl(({"id": f"llmnote-{i}", "text": o[0].strip(), **m} for i, (o, m) in enumerate(zip(outs, metas))), out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["zeroshot", "fewshot", "tune", "tuned", "notes"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n-per-set", type=int, default=200)
    ap.add_argument("--self-consistency", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--n-notes", type=int, default=400)
    ap.add_argument("--out", default=os.environ.get("NER_OUT", "outputs"))
    a = ap.parse_args()
    if a.mode == "tune":
        qlora_tune(a.model, a.adapter)
    elif a.mode == "notes":
        generate_notes(a.model, a.n_notes, os.path.join(a.out, "llm_notes_raw.jsonl"))
    else:
        shots = 5 if a.mode == "fewshot" else 0
        ner = LLMNER(a.model, a.adapter if a.mode == "tuned" else None, shots)
        run_eval(a.run_name, ner, a.out, a.n_per_set, a.self_consistency,
                 {"model": a.model, "mode": a.mode, "shots": shots})
