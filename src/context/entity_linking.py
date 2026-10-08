"""Entity linking: map a mention ("heart attack", "Tylenol") to a UMLS concept (CUI) via MeSH.

This re-implements scispaCy's linker (Neumann et al., 2019) without the ``nmslib`` dependency:

1. Knowledge base: scispaCy's ``umls_mesh_2022.jsonl`` (457k UMLS concepts that have a MeSH entry,
   with canonical names, aliases and semantic types).
2. Every alias is embedded as a TF-IDF vector over character 3-grams, so spelling variants and
   word-order changes still match ("diabetes mellitus type 2" ~ "type 2 diabetes mellitus").
3. Nearest neighbours by cosine similarity; candidates are restricted to the UMLS semantic types that
   fit the entity type (a DISEASE mention should not link to a drug), which removes many errors.
"""
from __future__ import annotations

import json
import urllib.request
from functools import lru_cache

import numpy as np

from ..config import RAW_DIR

KB_URL = "https://ai2-s2-scispacy.s3-us-west-2.amazonaws.com/data/kbs/2023-04-23/umls_mesh_2022.jsonl"
KB_DIR = RAW_DIR / "kb"
KB_PATH = KB_DIR / "umls_mesh_2022.jsonl"

SEMANTIC_TYPES = {
    "DISEASE": {"T047", "T191", "T046", "T048", "T037", "T019", "T190", "T049", "T050", "T020", "T184"},
    "SYMPTOM": {"T184", "T033", "T047", "T046", "T048"},
    "MEDICATION": {"T121", "T200", "T195", "T125", "T129", "T127", "T109", "T197", "T123"},
}


def _download():
    if not KB_PATH.exists():
        KB_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(KB_URL, KB_PATH)


class MeshLinker:
    def __init__(self, entity_type: str):
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer

        cache = KB_DIR / f"index_{entity_type.lower()}.joblib"
        if cache.exists():
            self.vec, self.X, self.alias_cui, self.aliases, self.concepts = joblib.load(cache)
            return
        _download()
        allowed = SEMANTIC_TYPES[entity_type]
        aliases, alias_cui, concepts = [], [], {}
        with open(KB_PATH) as f:
            for line in f:
                c = json.loads(line)
                if not allowed & set(c.get("types", [])):
                    continue
                if entity_type == "MEDICATION" and "T109" in c["types"] and not {"T121", "T200", "T195"} & set(c["types"]):
                    continue    # skip the long tail of research chemicals
                concepts[c["concept_id"]] = {"name": c["canonical_name"], "types": c["types"]}
                for a in {c["canonical_name"], *c.get("aliases", [])}:
                    if len(a) <= 80:
                        aliases.append(a.lower())
                        alias_cui.append(c["concept_id"])
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2, dtype=np.float32)
        self.X = self.vec.fit_transform(aliases)
        self.alias_cui = np.array(alias_cui)
        self.aliases = np.array(aliases)
        self.concepts = concepts
        joblib.dump((self.vec, self.X, self.alias_cui, self.aliases, self.concepts), cache)

    def link(self, mention: str, k: int = 3, threshold: float = 0.55) -> list[dict]:
        q = self.vec.transform([mention.lower()])
        sims = (self.X @ q.T).toarray().ravel()
        order = np.argpartition(-sims, min(50, len(sims) - 1))[:50]
        order = order[np.argsort(-sims[order])]
        out, seen = [], set()
        for i in order:
            cui = self.alias_cui[i]
            if cui in seen or sims[i] < threshold:
                continue
            seen.add(cui)
            out.append({"cui": cui, "name": self.concepts[cui]["name"], "matched_alias": str(self.aliases[i]),
                        "score": round(float(sims[i]), 3), "types": self.concepts[cui]["types"]})
            if len(out) == k:
                break
        return out


@lru_cache(maxsize=3)
def get_linker(entity_type: str) -> MeshLinker:
    return MeshLinker(entity_type)


def link(mention: str, entity_type: str, k: int = 1) -> list[dict]:
    if entity_type not in SEMANTIC_TYPES:
        return []
    return get_linker(entity_type).link(mention, k=k)


def evaluate_lexicon() -> dict:
    """Sanity check on the project lexicons: coverage and how often the top hit is an exact alias match."""
    from ..data.lexicons import DISEASES, DRUGS, SYMPTOMS

    def norm(s):
        return "".join(ch for ch in s.lower() if ch.isalnum())

    drug_names = [d[0] if isinstance(d, (tuple, list)) else d for d in DRUGS]
    report = {}
    for etype, terms in (("DISEASE", DISEASES), ("SYMPTOM", SYMPTOMS), ("MEDICATION", drug_names)):
        hits = linked = 0
        examples = []
        for t in terms:
            res = link(t, etype)
            if res:
                linked += 1
                hits += norm(res[0]["matched_alias"]) == norm(t)
                if len(examples) < 5:
                    examples.append((t, res[0]["cui"], res[0]["matched_alias"], res[0]["score"]))
        report[etype] = {"n": len(terms), "linked": round(linked / len(terms), 3),
                         "exact_alias_top1": round(hits / len(terms), 3), "examples": examples}
    return report


if __name__ == "__main__":
    for m, t in [("influenza", "DISEASE"), ("heart attack", "DISEASE"), ("ibuprofen", "MEDICATION"),
                 ("Tylenol", "MEDICATION"), ("chest pain", "SYMPTOM"), ("SOB", "SYMPTOM")]:
        print(m, t, link(m, t, k=2))
    rep = evaluate_lexicon()
    (RAW_DIR.parent.parent / "results" / "linking_eval.json").write_text(json.dumps(rep, indent=1))
    print({k: (v["linked"], v["exact_alias_top1"]) for k, v in rep.items()})
