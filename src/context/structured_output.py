"""End-to-end clinical NLP pipeline: free text in, structured JSON out.

    text -> sentences -> tokens -> NER (any level's model) -> assertion (negated/family/hypothetical)
         -> abbreviation expansion -> UMLS/MeSH linking -> medication-dosage relations
         -> frequency/route attributes -> optional de-identification -> JSON

Used by the Streamlit app, the FastAPI service and the notebooks.
"""
from __future__ import annotations

import re
import time
from functools import lru_cache

from ..config import MODELS_DIR
from ..data.lexicons import FREQUENCIES, ROUTES
from ..tagging import spans_from_tags, tokenize

MODEL_CHOICES = {
    "pubmedbert": "L4 - PubMedBERT (fine-tuned)",
    "bioclinical-modernbert": "L4 - BioClinical ModernBERT (fine-tuned)",
    "biobert": "L4 - BioBERT (fine-tuned)",
    "bert-base": "L4 - BERT-base (fine-tuned)",
    "gliner": "L5 - GLiNER-BioMed (few-shot)",
    "bilstm": "L3 - BiLSTM-CRF",
    "crf": "L2 - CRF",
    "rules": "L1 - Rules + dictionaries",
    "scispacy": "L1 - scispaCy en_ner_bc5cdr_md",
}

FREQ_RE = re.compile(r"\b(" + "|".join(map(re.escape, sorted(FREQUENCIES, key=len, reverse=True)))
                     + r"|q\.?\s?\d+\s?h(?:ours?)?|b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?i\.?d\.?|q\.?d\.?|prn|qhs|qam|nightly)\b", re.I)
ROUTE_RE = re.compile(r"\b(" + "|".join(map(re.escape, sorted(ROUTES, key=len, reverse=True)))
                      + r"|p\.?o\.?|i\.?v\.?|s\.?c\.?|i\.?m\.?|topically|inhaled|sublingual(?:ly)?)\b", re.I)


@lru_cache(maxsize=4)
def load_ner(name: str):
    if name in ("pubmedbert", "bioclinical-modernbert", "biobert", "bert-base"):
        from ..models.transformer_ner import TransformerNER

        return TransformerNER(MODELS_DIR / f"L4-{name}-full-s13")
    if name == "gliner":
        from ..models.gliner_ner import GLiNERNER

        ft = sorted(MODELS_DIR.glob("gliner-k100-*"))
        return GLiNERNER(str(ft[0]) if ft else "Ihor/gliner-biomed-base-v1.0")
    if name == "bilstm":
        from ..models.bilstm_crf import BiLSTMNER

        return BiLSTMNER(MODELS_DIR / "L3-bilstm-pubmed_w2v-s13")
    if name == "crf":
        from ..models.crf_model import CRFNER

        return CRFNER.load(MODELS_DIR / "crf" / "crf.pkl")
    if name == "rules":
        from ..io_utils import load_split
        from ..models.rules import RuleNER

        return RuleNER(use_train_dict=True, train_records=load_split("train"))
    if name == "scispacy":
        from ..models.toolkits import SciSpacyNER

        return SciSpacyNER()
    raise ValueError(f"unknown model {name}")


def available_models() -> dict[str, str]:
    ok = {}
    for k, v in MODEL_CHOICES.items():
        if k in ("rules", "gliner"):
            ok[k] = v
        elif k == "scispacy":
            import spacy

            if spacy.util.is_package("en_ner_bc5cdr_md"):
                ok[k] = v
        elif k == "crf" and (MODELS_DIR / "crf" / "crf.pkl").exists():
            ok[k] = v
        elif k == "bilstm" and (MODELS_DIR / "L3-bilstm-pubmed_w2v-s13").exists():
            ok[k] = v
        elif (MODELS_DIR / f"L4-{k}-full-s13").exists():
            ok[k] = v
    return ok


def split_sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])|\n+", text):
        if text[start:m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


@lru_cache(maxsize=1)
def _assertion():
    from .negation import ConTextAnnotator, LearnedAssertion

    path = MODELS_DIR / "assertion_lr.pkl"
    return LearnedAssertion.load(path) if path.exists() else ConTextAnnotator(extended=True)


@lru_cache(maxsize=1)
def _linker_rel():
    from .relations import LearnedLinker, rule_link

    path = MODELS_DIR / "relation_gbm.pkl"
    return LearnedLinker.load(path) if path.exists() else rule_link


def analyze(text: str, model: str = "pubmedbert", link_umls: bool = True, deid: str | None = None,
            ner=None) -> dict:
    from .abbreviations import defined_abbreviations, expand
    from .negation import CONTEXT_TYPES

    t0 = time.time()
    ner = ner or load_ner(model)
    sents = split_sentences(text)
    tok_sents = []
    for s, e in sents:
        toks = [(w, a + s, b + s) for w, a, b in tokenize(text[s:e])]
        tok_sents.append(toks)
    batch = [[w for w, _, _ in toks] for toks in tok_sents]
    all_tags = ner.predict(batch) if batch else []
    t_ner = time.time() - t0

    defined = defined_abbreviations(text) if text.strip() else {}
    assertion, rel = _assertion(), _linker_rel()
    entities, medications = [], []
    for si, (toks, tags) in enumerate(zip(tok_sents, all_tags)):
        words = [w for w, _, _ in toks]
        spans = spans_from_tags(tags)
        ctx_spans = [sp for sp in spans if sp[2] in CONTEXT_TYPES]
        ctx = dict(zip([(s, e) for s, e, _ in ctx_spans], assertion(words, ctx_spans))) if ctx_spans else {}
        ids = {}
        for s, e, typ in spans:
            start, end = toks[s][1], toks[e - 1][2]
            mention = text[start:end]
            ent = {"id": f"T{len(entities) + 1}", "text": mention, "type": typ, "start": start, "end": end,
                   "sentence": si, "assertion": ctx.get((s, e)) or ("present" if typ in CONTEXT_TYPES else None)}
            ab = expand(mention, defined)
            if ab:
                ent["abbreviation"] = {"expansion": ab[0], "source": ab[1]}
            if link_umls and typ in ("DISEASE", "SYMPTOM", "MEDICATION"):
                from .entity_linking import link

                hits = link(ab[0] if ab else mention, typ, k=1)
                ent["umls"] = hits[0] if hits else None
            ids[(s, e)] = ent["id"]
            entities.append(ent)
        dose_of = {m: d for d, m in rel(words, spans)}
        for s, e, typ in spans:
            if typ != "MEDICATION":
                continue
            ent = next(x for x in entities if x["id"] == ids[(s, e)])
            sent_tail = text[ent["end"]: min(len(text), sents[si][1], ent["end"] + 80)]
            d = dose_of.get((s, e))
            freq, route = FREQ_RE.search(sent_tail), ROUTE_RE.search(sent_tail)
            medications.append({
                "medication": ent["text"], "entity_id": ent["id"],
                "dosage": text[toks[d[0]][1]:toks[d[1] - 1][2]] if d else None,
                "frequency": freq.group(0) if freq else None, "route": route.group(0) if route else None,
                "assertion": ent["assertion"], "umls": ent.get("umls"),
            })

    def names(typ, status="present"):
        return sorted({e["text"] for e in entities if e["type"] == typ and e["assertion"] == status})

    result = {
        "model": model,
        "entities": entities,
        "medications": medications,
        "patients": sorted({e["text"] for e in entities if e["type"] == "PATIENT"}),
        "summary": {
            "diseases": names("DISEASE"), "symptoms": names("SYMPTOM"),
            "negated": sorted({e["text"] for e in entities if e["assertion"] == "negated"}),
            "family_history": sorted({e["text"] for e in entities if e["assertion"] == "family"}),
            "hypothetical": sorted({e["text"] for e in entities if e["assertion"] == "hypothetical"}),
        },
        "abbreviations_defined_in_text": defined,
        "timing_ms": {"ner": round(t_ner * 1000, 1), "total": None},
    }
    if deid:
        from .deid import deidentify

        result["deidentified"] = deidentify(text, deid, ner_model=ner)
    result["timing_ms"]["total"] = round((time.time() - t0) * 1000, 1)
    return result


EXAMPLE_NOTE = (
    "John Doe, a 54-year-old male with a history of type 2 diabetes mellitus and HTN, presented with fever, "
    "productive cough and shortness of breath for 3 days. He denies chest pain. Mother had breast cancer. "
    "Rapid test was positive for influenza A. He was started on oseltamivir 75 mg twice daily orally and "
    "ibuprofen 400 mg every 6 hours as needed for fever. Continue metformin 500 mg twice daily. "
    "Return if symptoms of pneumonia develop."
)

if __name__ == "__main__":
    import json

    print(json.dumps(analyze(EXAMPLE_NOTE, "pubmedbert", deid="obi+ner"), indent=1)[:5000])
