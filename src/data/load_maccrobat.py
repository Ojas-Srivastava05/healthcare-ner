"""Load MACCROBAT2020 (Caufield 2019, CC BY 4.0) from its original brat files.

We use the figshare brat release rather than a pre-tokenised mirror because it keeps the
relation annotations, which we need for medication-dosage linking. Each ``.txt`` file has
one sentence per line.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from ..config import RAW_DIR
from ..tagging import char_spans_to_token_spans, tags_from_spans, tokenize
from .label_mapping import MACCROBAT_MAP

FIGSHARE_URL = "https://ndownloader.figshare.com/files/21489405"
MACCROBAT_DIR = RAW_DIR / "maccrobat2020"


def download(target: Path = MACCROBAT_DIR) -> Path:
    if target.exists() and any(target.glob("*.ann")):
        return target
    target.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(FIGSHARE_URL) as resp:
        zipfile.ZipFile(io.BytesIO(resp.read())).extractall(target)
    return target


POLARITY_TO_CONTEXT = {"NEG": "negated", "UNCERTAIN": "hypothetical", "MAYBE_POS": "hypothetical",
                       "MAYBE_NEG": "hypothetical"}


def parse_ann(path: Path, attributes: dict | None = None) -> tuple[dict, list[tuple[str, str, str]]]:
    """Return text-bound entities ``{T_id: (type, start, end, text)}`` and relations.

    If ``attributes`` is given it is filled with ``{T_id: context_label}`` from POLARITY attributes.
    """
    entities: dict[str, tuple[str, int, int, str]] = {}
    events: dict[str, str] = {}
    relations: list[tuple[str, str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        ann_id = parts[0]
        if ann_id.startswith("T"):
            etype, *offsets = parts[1].split(" ")
            # Discontinuous spans ("10 20;25 30") keep the first fragment only.
            first = " ".join(offsets).split(";")[0].split()
            entities[ann_id] = (etype, int(first[0]), int(first[1]), parts[2] if len(parts) > 2 else "")
        elif ann_id.startswith("E"):
            trigger = parts[1].split()[0]
            events[ann_id] = trigger.split(":")[1]
        elif ann_id.startswith("R"):
            rtype, a1, a2 = parts[1].split()[:3]
            relations.append((rtype, a1.split(":")[1], a2.split(":")[1]))
        elif ann_id.startswith("A") and attributes is not None:
            fields = parts[1].split()
            if len(fields) == 3 and fields[0] == "POLARITY" and fields[2] in POLARITY_TO_CONTEXT:
                attributes[fields[1]] = POLARITY_TO_CONTEXT[fields[2]]
    if attributes is not None:
        for k in list(attributes):
            if k in events:
                attributes[events[k]] = attributes.pop(k)
    resolved = [(r, events.get(a, a), events.get(b, b)) for r, a, b in relations]
    return entities, resolved


def load_documents(directory: Path = MACCROBAT_DIR) -> list[dict]:
    directory = download(directory)
    records: list[dict] = []
    for txt_path in sorted(directory.glob("*.txt")):
        doc_id = txt_path.stem
        text = txt_path.read_text(encoding="utf-8")
        attributes: dict[str, str] = {}
        entities, relations = parse_ann(txt_path.with_suffix(".ann"), attributes)

        # Dosage -> Medication links (annotated as MODIFY in either direction).
        dose_to_med = []
        for rtype, a, b in relations:
            if rtype != "MODIFY" or a not in entities or b not in entities:
                continue
            ta, tb = entities[a][0], entities[b][0]
            if ta == "Dosage" and tb == "Medication":
                dose_to_med.append((a, b))
            elif tb == "Dosage" and ta == "Medication":
                dose_to_med.append((b, a))

        offset = 0
        for sent_idx, line in enumerate(text.split("\n")):
            start, end = offset, offset + len(line)
            offset = end + 1
            if not line.strip():
                continue
            toks = [(t, s + start, e + start) for t, s, e in tokenize(line)]
            in_sent = {
                tid: ent for tid, ent in entities.items()
                if ent[0] in MACCROBAT_MAP and ent[1] >= start and ent[2] <= end
            }
            char_spans = [(s, e, MACCROBAT_MAP[t]) for t, s, e, _ in in_sent.values()]
            token_spans = char_spans_to_token_spans(toks, char_spans)

            def token_span_of(tid: str):
                _, s, e, _ = in_sent[tid]
                idx = [i for i, (_, ts, te) in enumerate(toks) if ts < e and te > s]
                return [idx[0], idx[-1] + 1] if idx else None

            rels = []
            for d, m in dose_to_med:
                if d in in_sent and m in in_sent:
                    ds, ms = token_span_of(d), token_span_of(m)
                    if ds and ms:
                        rels.append([ds, ms])

            context = []
            for tid, label in attributes.items():
                if tid in in_sent:
                    sp = token_span_of(tid)
                    if sp and [sp[0], sp[1]] in [[a, b] for a, b, _ in token_spans]:
                        context.append([sp[0], sp[1], label])

            records.append({
                "id": f"maccrobat-{doc_id}-{sent_idx}",
                "source": "maccrobat",
                "doc_id": doc_id,
                "tokens": [t for t, _, _ in toks],
                "tags": tags_from_spans(len(toks), token_spans),
                "relations": rels,
                "context": context,
            })
    return records


def type_counts(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in records:
        for t in r["tags"]:
            if t.startswith("B-"):
                counts[t[2:]] += 1
    return dict(counts)


if __name__ == "__main__":
    recs = load_documents()
    print(len(recs), "sentences from", len({r["doc_id"] for r in recs}), "documents")
    print(type_counts(recs))
    print(sum(len(r["relations"]) for r in recs), "dosage-medication links")
