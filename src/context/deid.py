"""De-identification (PHI masking) before notes are stored or shared.

Methods (basic to expert):

* ``presidio`` - Microsoft Presidio: spaCy NER for PERSON plus regex/checksum recognisers for dates,
  phone numbers, emails, IDs, locations.
* ``ner``      - our own clinical NER model's PATIENT spans.
* ``obi``      - ``obi/deid_roberta_i2b2``, a RoBERTa model fine-tuned on the i2b2 2014 de-id corpus
  (Kailas et al., 2022), which knows clinical PHI categories (PATIENT, STAFF, HOSP, DATE, ...).
* ``obi+ner``  - the two clinical models together (high recall without Presidio's over-masking).
* ``union``    - mask anything any method flags (the usual high-recall choice for PHI).

``evaluate()`` measures, on the gold and synthetic test notes:
  * **name recall** - fraction of patient-name tokens that get masked (a missed token is a leak);
  * **clinical over-masking** - fraction of DISEASE/MEDICATION/SYMPTOM/DOSAGE tokens wrongly masked
    (e.g. "Parkinson" or "Graves" read as a person), which destroys clinical utility.
"""
from __future__ import annotations

import json
from functools import lru_cache

from ..config import RESULTS_DIR
from ..io_utils import load_split
from ..tagging import spans_from_tags, tokenize

PRESIDIO_ENTITIES = ["PERSON", "DATE_TIME", "PHONE_NUMBER", "EMAIL_ADDRESS", "LOCATION", "US_SSN", "MEDICAL_LICENSE",
                     "IP_ADDRESS", "URL"]


@lru_cache(maxsize=1)
def _presidio():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    provider = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
                                                    "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]})
    return AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])


@lru_cache(maxsize=1)
def _obi():
    from transformers import pipeline

    return pipeline("token-classification", model="obi/deid_roberta_i2b2", aggregation_strategy="simple")


def phi_spans(text: str, method: str = "presidio", ner_model=None, threshold: float = 0.4) -> list[tuple[int, int, str]]:
    """Character spans ``(start, end, PHI_TYPE)``."""
    spans: list[tuple[int, int, str]] = []
    if method in ("presidio", "union"):
        for r in _presidio().analyze(text=text, language="en", entities=PRESIDIO_ENTITIES, score_threshold=threshold):
            spans.append((r.start, r.end, "NAME" if r.entity_type == "PERSON" else r.entity_type.split("_")[0]))
    if method in ("obi", "obi+ner", "union"):
        for r in _obi()(text):
            if r["score"] >= threshold:
                label = r["entity_group"]
                spans.append((int(r["start"]), int(r["end"]), "NAME" if label in ("PATIENT", "STAFF") else label))
    if method in ("ner", "obi+ner", "union") and ner_model is not None:
        toks = tokenize(text)
        tags = ner_model.predict([[t for t, _, _ in toks]])[0]
        for s, e, t in spans_from_tags(tags):
            if t == "PATIENT":
                spans.append((toks[s][1], toks[e - 1][2], "NAME"))
    return spans


def mask(text: str, spans: list[tuple[int, int, str]]) -> str:
    merged: list[list] = []
    for s, e, t in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e, t])
    out, pos = [], 0
    for s, e, t in merged:
        out.append(text[pos:s])
        out.append(f"[{t}]")
        pos = e
    out.append(text[pos:])
    return "".join(out)


def deidentify(text: str, method: str = "presidio", ner_model=None) -> dict:
    spans = phi_spans(text, method, ner_model)
    return {"text": mask(text, spans), "phi": [{"start": s, "end": e, "type": t, "text": text[s:e]} for s, e, t in spans]}


def evaluate(methods=("presidio", "obi", "ner", "obi+ner", "union"), ner_model=None) -> dict:
    report = {}
    for split in ("test_gold", "test_synthetic"):
        recs = load_split(split)
        report[split] = {}
        for method in methods:
            if method in ("ner", "obi+ner", "union") and ner_model is None:
                continue
            name_tok = name_hit = clin_tok = clin_hit = 0
            for r in recs:
                text = " ".join(r["tokens"])
                offs, pos = [], 0
                for t in r["tokens"]:
                    offs.append((pos, pos + len(t)))
                    pos += len(t) + 1
                masked = [False] * len(r["tokens"])
                for s, e, _ in phi_spans(text, method, ner_model):
                    for i, (a, b) in enumerate(offs):
                        if a < e and b > s:
                            masked[i] = True
                for s, e, t in spans_from_tags(r["tags"]):
                    for i in range(s, e):
                        if t == "PATIENT":
                            name_tok += 1
                            name_hit += masked[i]
                        else:
                            clin_tok += 1
                            clin_hit += masked[i]
            report[split][method] = {"name_token_recall": round(name_hit / max(1, name_tok), 3),
                                     "clinical_overmask_rate": round(clin_hit / max(1, clin_tok), 4),
                                     "name_tokens": name_tok}
            print(split, method, report[split][method], flush=True)
    (RESULTS_DIR / "deid_eval.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    from ..config import MODELS_DIR
    from ..models.transformer_ner import TransformerNER

    model_dir = MODELS_DIR / "L4-pubmedbert-full-s13"
    evaluate(ner_model=TransformerNER(model_dir) if model_dir.exists() else None)
