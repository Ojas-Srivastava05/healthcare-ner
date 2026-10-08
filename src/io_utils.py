"""Reading and writing the unified record format.

Every sentence is a record::

    {"id": "maccrobat-15939911-3", "source": "maccrobat", "doc_id": "15939911",
     "tokens": [...], "tags": [...], "relations": [[dosage_span, medication_span], ...],
     "negated": [[start, end], ...]}

Spans are ``[start_token, end_token_exclusive]``. ``relations`` and ``negated`` are optional.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from .config import PROCESSED_DIR


def write_jsonl(records: Iterable[dict], path: Path | str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: Path | str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_conll(records: Iterable[dict], path: Path) -> None:
    """CoNLL export: one ``token<TAB>tag`` per line, blank line between sentences."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(f"# id = {r['id']}\n")
            for tok, tag in zip(r["tokens"], r["tags"]):
                f.write(f"{tok}\t{tag}\n")
            f.write("\n")


def load_split(name: str, processed_dir: Path = PROCESSED_DIR) -> list[dict]:
    """Load ``train``, ``dev`` or ``test_<source>`` from ``data/processed``."""
    return read_jsonl(processed_dir / f"{name}.jsonl")
