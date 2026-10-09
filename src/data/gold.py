"""Gold test set: parsing, Label Studio round-trip and inter-annotator agreement.

Annotation files use inline markup, e.g.::

    [John Doe](PATIENT) was given {[ibuprofen](MEDICATION) [400 mg](DOSAGE)}.
    Pt denies [chest pain](SYMPTOM|neg).

Annotator A's file ships with the project. A second annotator either edits a copy of the raw
text in the same markup (``gold_annotations_B.txt``) or labels the Label Studio tasks produced
by :func:`export_label_studio` and converts the export with :func:`import_label_studio`.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from ..config import DATA_DIR
from ..tagging import spans_from_tags, tokenize

GOLD_DIR = DATA_DIR / "gold"
_ENT_RE = re.compile(r"\[([^\]]+)\]\(([A-Z]+)(?:\|(neg|fam|hyp))?\)")
_CTX = {"neg": "negated", "fam": "family", "hyp": "hypothetical"}


def parse_line(line: str) -> tuple[str, list[tuple[int, int, str, str | None]]]:
    """Return plain text and character-level entities ``(start, end, type, context)``."""
    line = line.replace("{", "").replace("}", "")
    text, ents, pos = "", [], 0
    for m in _ENT_RE.finditer(line):
        text += line[pos:m.start()]
        start = len(text)
        text += m.group(1)
        ents.append((start, len(text), m.group(2), _CTX.get(m.group(3))))
        pos = m.end()
    text += line[pos:]
    return text, ents


def line_to_record(line: str, idx: int, annotator: str = "A") -> dict:
    text, ents = parse_line(line)
    toks = tokenize(text)
    tags = ["O"] * len(toks)
    spans, context = [], []
    for cs, ce, etype, ctx in ents:
        idx_tok = [i for i, (_, ts, te) in enumerate(toks) if ts < ce and te > cs]
        if not idx_tok:
            continue
        s, e = idx_tok[0], idx_tok[-1] + 1
        tags[s] = f"B-{etype}"
        for i in range(s + 1, e):
            tags[i] = f"I-{etype}"
        spans.append((s, e, etype, cs, ce))
        if ctx:
            context.append([s, e, ctx])

    relations = []
    ordered = sorted(spans, key=lambda x: x[0])
    for a, b in zip(ordered, ordered[1:]):
        between = text[a[4]:b[3]].strip().lower()
        if {a[2], b[2]} == {"DOSAGE", "MEDICATION"} and between in ("", "of"):
            dose, med = (a, b) if a[2] == "DOSAGE" else (b, a)
            relations.append([[dose[0], dose[1]], [med[0], med[1]]])

    return {
        "id": f"gold-{idx}",
        "source": "gold",
        "doc_id": f"gold-{idx}",
        "text": text,
        "tokens": [t for t, _, _ in toks],
        "tags": tags,
        "context": context,
        "relations": relations,
        "annotator": annotator,
    }


def load_gold(path: Path = GOLD_DIR / "gold_annotations_A.txt", annotator: str = "A") -> list[dict]:
    """Notes after the ``# ---- hard subset`` marker get ``subset="hard"``, the rest ``"core"``."""
    records, subset = [], "core"
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln.startswith("# ---- hard subset"):
            subset = "hard"
        if not ln or ln.startswith("#"):
            continue
        rec = line_to_record(ln, len(records), annotator)
        rec["subset"] = subset
        records.append(rec)
    return records


# --------------------------------------------------------------------------- Label Studio

LABEL_STUDIO_CONFIG = """<View>
  <Labels name="label" toName="text">
    <Label value="DISEASE" background="#e6550d"/>
    <Label value="MEDICATION" background="#3182bd"/>
    <Label value="DOSAGE" background="#31a354"/>
    <Label value="SYMPTOM" background="#756bb1"/>
    <Label value="PATIENT" background="#de2d26"/>
  </Labels>
  <Choices name="context" toName="text" perRegion="true" choice="single">
    <Choice value="affirmed"/>
    <Choice value="negated"/>
    <Choice value="family"/>
    <Choice value="hypothetical"/>
  </Choices>
  <Text name="text" value="$text"/>
</View>
"""


def export_label_studio(records: list[dict], out_dir: Path = GOLD_DIR / "label_studio") -> Path:
    """Write unlabelled tasks + labelling config so a second annotator can work blind."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "labeling_config.xml").write_text(LABEL_STUDIO_CONFIG)
    tasks = [{"data": {"text": r["text"], "gold_id": r["id"]}} for r in records]
    path = out_dir / "tasks.json"
    path.write_text(json.dumps(tasks, indent=2))
    return path


def import_label_studio(export_path: Path, annotator: str = "B") -> list[dict]:
    """Convert a Label Studio JSON export back into gold records."""
    tasks = json.loads(Path(export_path).read_text())
    records = []
    for i, task in enumerate(sorted(tasks, key=lambda t: t["data"]["gold_id"])):
        text = task["data"]["text"]
        regions = [res for ann in task.get("annotations", [])[:1] for res in ann["result"] if res["type"] == "labels"]
        markup, pos = "", 0
        for res in sorted(regions, key=lambda r: r["value"]["start"]):
            s, e = res["value"]["start"], res["value"]["end"]
            markup += text[pos:s] + f"[{text[s:e]}]({res['value']['labels'][0]})"
            pos = e
        markup += text[pos:]
        records.append(line_to_record(markup, i, annotator))
    return records


# --------------------------------------------------------------------------- Agreement

def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agreement(records_a: list[dict], records_b: list[dict]) -> dict:
    """Token-level Cohen's kappa and entity-level pairwise F1 between two annotators."""
    by_tokens = {tuple(r["tokens"]): r for r in records_b}
    toks_a, toks_b, tp, n_a, n_b, n_notes = [], [], 0, 0, 0, 0
    per_type, ctx_a, ctx_b = {}, [], []
    for ra in records_a:
        rb = by_tokens.get(tuple(ra["tokens"]))
        if rb is None:
            continue
        n_notes += 1
        toks_a.extend(t[2:] if t != "O" else "O" for t in ra["tags"])
        toks_b.extend(t[2:] if t != "O" else "O" for t in rb["tags"])
        sa, sb = set(spans_from_tags(ra["tags"])), set(spans_from_tags(rb["tags"]))
        tp += len(sa & sb)
        n_a += len(sa)
        n_b += len(sb)
        for s in sa | sb:
            c = per_type.setdefault(s[2], [0, 0, 0])
            c[0] += s in sa and s in sb
            c[1] += s in sa
            c[2] += s in sb
        ca = {(s, e): c for s, e, c in ra["context"]}
        cb = {(s, e): c for s, e, c in rb["context"]}
        for s in sa & sb:
            ctx_a.append(ca.get((s[0], s[1]), "affirmed"))
            ctx_b.append(cb.get((s[0], s[1]), "affirmed"))

    def f1(t, a, b):
        return round(2 * t / (a + b), 4) if a + b else 0.0

    return {
        "n_notes": n_notes,
        "n_tokens": len(toks_a),
        "token_kappa": round(cohen_kappa(toks_a, toks_b), 4),
        "entity_f1": f1(tp, n_a, n_b),
        "per_type_f1": {k: f1(*v) for k, v in sorted(per_type.items())},
        "n_entities_a": n_a, "n_entities_b": n_b,
        "context_kappa_on_matched": round(cohen_kappa(ctx_a, ctx_b), 4),
        "context_agreement_on_matched": round(sum(x == y for x, y in zip(ctx_a, ctx_b)) / len(ctx_a), 4) if ctx_a else 0.0,
    }


def write_iaa_subset(n_core: int = 40, n_hard: int = 20, seed: int = 0) -> Path:
    """Raw (unannotated) text of the doubly-annotated overlap subset, for the second (human) annotator."""
    import random
    recs = load_gold()
    rng = random.Random(seed)
    core = [r for r in recs if r["subset"] == "core"]
    hard = [r for r in recs if r["subset"] == "hard"]
    chosen = rng.sample(core, n_core) + rng.sample(hard, n_hard)
    out = GOLD_DIR / "iaa_subset_raw.txt"
    out.write_text("\n".join(r["text"] for r in chosen) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    recs = load_gold()
    print(len(recs), "gold notes")
    counts = Counter(t[2:] for r in recs for t in r["tags"] if t.startswith("B-"))
    print(dict(counts), "context:", Counter(c[2] for r in recs for c in r["context"]),
          "relations:", sum(len(r["relations"]) for r in recs))
    print("Label Studio tasks:", export_label_studio(recs))
    print("IAA subset (raw text for the second human annotator):", write_iaa_subset())
    b_path = GOLD_DIR / "gold_annotations_B.txt"
    if b_path.exists():
        from ..config import RESULTS_DIR
        iaa = agreement(recs, load_gold(b_path, "B"))
        (RESULTS_DIR / "iaa.json").write_text(json.dumps(iaa, indent=2))
        print("IAA:", iaa)
