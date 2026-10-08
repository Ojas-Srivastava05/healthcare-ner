"""Write a model card (Mitchell et al., 2019) for every released model into report/model_cards/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import METRICS_DIR, MODELS_DIR, RESULTS_DIR  # noqa: E402

OUT = ROOT / "report" / "model_cards"
TESTS = ["maccrobat", "bc5cdr", "ncbi", "synthetic", "gold"]

CARDS = {
    "pubmedbert-ner": {
        "title": "PubMedBERT clinical NER (recommended default)", "run": "L4-pubmedbert-full-s13",
        "path": "models/L4-pubmedbert-full-s13",
        "base": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "method": "Full fine-tuning, token classification (11 BIO labels), 3 epochs, lr 3e-5, batch 32, fp16, best dev epoch.",
        "strengths": "Best single model on every real corpus; uncased, so immune to casing changes; 740 sentences/s on a T4.",
        "limits": "Over-confident on out-of-domain clinical text (use T = 1.2 temperature scaling); 3-6 F1 points lost to typos / missing punctuation.",
    },
    "bioclinical-modernbert-ner": {
        "title": "BioClinical ModernBERT clinical NER", "run": "L4-bioclinical-modernbert-full-s13",
        "path": "models/L4-bioclinical-modernbert-full-s13", "base": "thomas-sounack/BioClinical-ModernBERT-base",
        "method": "Full fine-tuning, token classification, 3 epochs, lr 5e-5.",
        "strengths": "Clinical-note pre-training, 8k context window; useful ensemble member.",
        "limits": "Cased: F1 drops by half on ALL-CAPS text; most over-confident model (fitted temperature 1.7).",
    },
    "crf-ner": {
        "title": "CRF clinical NER (CPU baseline)", "run": "L2-crf", "path": "models/crf/crf.pkl", "base": "-",
        "method": "sklearn-crfsuite linear-chain CRF, L-BFGS, c1 = c2 = 0.05, handcrafted features (shape, affixes, drug/disease suffixes, lexicons, +/-2 window).",
        "strengths": "Interpretable feature weights, 4,400 sentences/s on CPU, 0.3 MB model.",
        "limits": "Plateaus at ~0.47 F1 on real clinical text; weak on unseen mentions and on uppercase text.",
    },
    "bilstm-crf-ner": {
        "title": "BiLSTM-CRF with character CNN", "run": "L3-bilstm-pubmed_w2v-s13", "path": "models/L3-bilstm-pubmed_w2v-s13",
        "base": "word2vec embeddings trained on PubMed RCT abstracts",
        "method": "Char-CNN (30-dim chars, 50 filters) + 100-dim word embeddings + single-layer BiLSTM (100 per direction) + CRF; Adam, 15 epochs.",
        "strengths": "Small (a few million parameters), fast on CPU, handles unseen words through characters.",
        "limits": "Below fine-tuned transformers on every real corpus.",
    },
    "gliner-biomed-100shot": {
        "title": "GLiNER-BioMed fine-tuned on 100 sentences", "run": "L5-gliner-biomed-base-k100",
        "path": "models/gliner-k100-s13", "base": "Ihor/gliner-biomed-base-v1.0",
        "method": "Span-level open-vocabulary NER; 250 steps, lr 5e-6 (encoder) / 1e-5 (others), batch 8, threshold 0.4; label prompts: disease, drug, dosage, symptom, patient name.",
        "strengths": "Best choice with very little labelled data; new entity types can be requested by name at inference.",
        "limits": "Below supervised encoders once >1k labelled sentences exist; slower (span enumeration).",
    },
    "assertion-classifier": {
        "title": "Assertion status classifier (negated / family / hypothetical)", "run": None, "path": "models/assertion_lr.pkl",
        "base": "-", "method": "Logistic regression over context-window words + medspaCy ConText and NegEx decisions; trained on MACCROBAT POLARITY labels + synthetic notes.",
        "strengths": "Negation F1 0.78 on real MACCROBAT test sentences vs 0.70 for ConText rules.",
        "limits": "MACCROBAT has no family-history labels; trained on case reports, not EHR notes.",
    },
    "relation-classifier": {
        "title": "Medication-dosage relation classifier", "run": None, "path": "models/relation_gbm.pkl", "base": "-",
        "method": "Gradient-boosted trees over (dosage, medication) pair features: distance, order, intervening tokens, rank.",
        "strengths": "F1 0.92 on MACCROBAT links (rule baseline 0.89), 1.00 on gold.",
        "limits": "Sentence-level only; assumes NER found both entities.",
    },
}


def metric_rows(run: str) -> str:
    p = METRICS_DIR / f"{run}.json"
    if not p.exists():
        return "_Metrics not available._\n"
    m = json.loads(p.read_text())
    lines = ["| Test set | Precision | Recall | Strict F1 (95% CI) | Partial F1 | Unseen-mention recall |", "|---|---|---|---|---|---|"]
    for ts in TESTS:
        r = m["results"].get(ts)
        if not r:
            continue
        s = r["strict"]
        ci = s.get("f1_ci95")
        ci_s = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
        unseen = r.get("seen_unseen_recall", {}).get("unseen", {}).get("recall")
        lines.append(f"| {ts} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f}{ci_s} | {r['partial']['f1']:.3f} | "
                     f"{unseen if unseen is not None else '-'} |")
    extra = []
    for k, label in (("total_params", "Parameters"), ("trainable_params", "Trainable"), ("train_time_sec", "Training time (s, T4)"),
                     ("throughput_sents_per_sec", "Throughput (sent/s)"), ("peak_gpu_mem_gb", "Peak GPU memory (GB)")):
        if m.get(k) is not None:
            extra.append(f"{label}: {m[k]:,}" if isinstance(m[k], int) else f"{label}: {m[k]}")
    return "\n".join(lines) + "\n\n" + " | ".join(extra) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = json.loads((RESULTS_DIR / "context_eval.json").read_text()) if (RESULTS_DIR / "context_eval.json").exists() else {}
    for slug, c in CARDS.items():
        if not (ROOT / c["path"]).exists():
            continue
        body = [f"# Model card: {c['title']}\n",
                f"**Artefact:** `{c['path']}`  \n**Base model:** `{c['base']}`  \n**Project:** Named Entity Recognition for Healthcare - basic to expert\n",
                "## Intended use\nResearch and teaching: extracting DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT mentions (or their "
                "context) from English clinical-style text, as part of the pipeline in `src/context/structured_output.py`. "
                "**Not a medical device.** Outputs must not drive clinical decisions without human review.\n",
                f"## Training\n{c['method']}\n\nTraining data: MACCROBAT2020 (CC BY 4.0, 200 real case reports, split by document), "
                "BC5CDR (Chemical -> MEDICATION), and 3,000 template-generated synthetic notes (the only source of PATIENT labels). "
                "NCBI-disease and the 150-note gold set are test-only.\n",
                "## Evaluation\n"]
        if c["run"]:
            body.append(metric_rows(c["run"]))
        elif slug == "assertion-classifier" and ctx:
            r = ctx["learned_vs_rules"]
            body.append("| Test set | Learned macro-F1 | Learned negation F1 | ConText+ macro-F1 |\n|---|---|---|---|")
            for ts, v in r.items():
                body.append(f"| {ts} | {v['learned_lr']['macro_f1']} | {v['learned_lr']['negated']['f1']} | {v['context+']['macro_f1']} |")
            body.append("")
        elif slug == "relation-classifier" and (RESULTS_DIR / "relation_eval.json").exists():
            r = json.loads((RESULTS_DIR / "relation_eval.json").read_text())
            body.append("| Test set | Learned P / R / F1 | Rule F1 |\n|---|---|---|")
            for ts, v in r.items():
                lg = v["learned_gbm"]
                body.append(f"| {ts} | {lg['precision']} / {lg['recall']} / {lg['f1']} | {v['rule']['f1']} |")
            body.append("")
        body += [f"## Strengths\n{c['strengths']}\n", f"## Limitations and risks\n{c['limits']}\n",
                 "General: trained largely on case reports, abstracts and synthetic notes, not EHR notes from a hospital; performance on "
                 "real notes from a new site will be lower (see the cross-corpus study). Chemicals in BC5CDR include non-drug substances, "
                 "so MEDICATION predictions can include toxins or lab reagents. Synthetic names are Faker-generated and may not reflect the "
                 "name distribution of any real population.\n",
                 "## Ethical considerations\nPatient-name detection is evaluated for de-identification, but no automatic method guarantees "
                 "removal of all PHI; human review is required before sharing data.\n"]
        (OUT / f"{slug}.md").write_text("\n".join(body))
        print("wrote", slug)


if __name__ == "__main__":
    main()
