"""Expert data step: turn LLM-written clinical notes into silver-standard NER training data.

Pipeline (in the spirit of *Data-Constrained Synthesis of Training Data for De-Identification*, ACL 2025):

1. ``src.models.llm_ner notes`` (on Kaggle) asks Qwen2.5-7B-Instruct for varied notes - discharge
   summaries, ED notes, SOAP notes, terse abbreviated notes - about a fictional patient with a Faker name.
2. Each note is sentence-split and tokenised, then **auto-annotated by two different encoders**
   (PubMedBERT and BioClinical ModernBERT).
3. **Quality filters**:
   * *agreement*  - keep a sentence only if both encoders produce exactly the same spans;
   * *confidence* - every predicted entity token must have probability >= 0.9 under PubMedBERT;
   * *known-name repair* - we know the patient name we put in the prompt, so its occurrences are
     labelled PATIENT even if the encoders missed them (weak supervision from the generation prompt);
   * de-duplication of identical sentences and removal of sentences with no entities.
4. The survivors go to ``kaggle/extra_data/llm_synthetic.jsonl`` with ``source = "llm_synthetic"`` and are
   added to training through ``TrainSpec.extra_train_file``.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import MODELS_DIR, RESULTS_DIR, ROOT
from ..io_utils import read_jsonl, write_jsonl
from ..tagging import spans_from_tags, tags_from_spans, tokenize

RAW = ROOT / "kaggle" / "_outputs" / "ner-l5-llm" / "llm_notes_raw.jsonl"
OUT = ROOT / "kaggle" / "extra_data" / "llm_synthetic.jsonl"


def note_sentences(text: str) -> list[list[str]]:
    from ..context.structured_output import split_sentences

    out = []
    for s, e in split_sentences(text):
        toks = [t for t, _, _ in tokenize(text[s:e])]
        if 3 <= len(toks) <= 80:
            out.append(toks)
    return out


def name_spans(tokens: list[str], name: str) -> list[tuple[int, int, str]]:
    parts = [t for t, _, _ in tokenize(name)]
    spans = []
    for n in (len(parts), 1):
        for i in range(len(tokens) - n + 1):
            window = tokens[i:i + n]
            if n == len(parts) and window == parts:
                spans.append((i, i + n, "PATIENT"))
            elif n == 1 and len(parts) > 1 and window[0] in (parts[0], parts[-1]) and window[0][:1].isupper():
                spans.append((i, i + 1, "PATIENT"))
    keep, taken = [], set()
    for s, e, t in sorted(spans, key=lambda x: x[0] - x[1]):
        if not taken & set(range(s, e)):
            keep.append((s, e, t))
            taken |= set(range(s, e))
    return keep


def build(raw_path: Path = RAW, out_path: Path = OUT, min_conf: float = 0.9) -> dict:
    from ..models.transformer_ner import TransformerNER

    notes = list(read_jsonl(raw_path))
    a = TransformerNER(MODELS_DIR / "L4-pubmedbert-full-s13")
    b = TransformerNER(MODELS_DIR / "L4-bioclinical-modernbert-full-s13")
    stats = {"notes": len(notes), "sentences": 0, "agree": 0, "confident": 0, "name_repairs": 0, "kept": 0}
    seen, kept = set(), []
    for note in notes:
        sents = note_sentences(note["text"])
        if not sents:
            continue
        tags_a, probs_a = a.predict_with_probs(sents)
        tags_b = b.predict(sents)
        for si, (toks, ta, pa, tb) in enumerate(zip(sents, tags_a, probs_a, tags_b)):
            stats["sentences"] += 1
            if ta != tb:
                continue
            stats["agree"] += 1
            if any(t != "O" and p < min_conf for t, p in zip(ta, pa)):
                continue
            stats["confident"] += 1
            spans = [s for s in spans_from_tags(ta) if s[2] != "PATIENT"]
            names = name_spans(toks, note["name"])
            model_names = {(s, e) for s, e, t in spans_from_tags(ta) if t == "PATIENT"}
            if {(s, e) for s, e, _ in names} != model_names:
                stats["name_repairs"] += 1
            taken = {i for s, e, _ in names for i in range(s, e)}
            spans = [s for s in spans if not taken & set(range(s[0], s[1]))] + names
            if not spans:
                continue
            key = " ".join(toks).lower()
            if key in seen:
                continue
            seen.add(key)
            kept.append({"id": f"{note['id']}-{si}", "source": "llm_synthetic", "doc_id": note["id"], "tokens": toks,
                         "tags": tags_from_spans(len(toks), spans), "relations": [], "context": []})
    stats["kept"] = len(kept)
    counts: dict[str, int] = {}
    for r in kept:
        for _, _, t in spans_from_tags(r["tags"]):
            counts[t] = counts.get(t, 0) + 1
    stats["entity_counts"] = counts
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(kept, out_path)
    (RESULTS_DIR / "llm_synthetic_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
