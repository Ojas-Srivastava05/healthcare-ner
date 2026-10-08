"""Generate and execute the learning-track notebooks (one per level + the context layer).

    .venv/bin/python scripts/build_notebooks.py            # build + execute
    .venv/bin/python scripts/build_notebooks.py --no-exec  # build only

Heavy training runs on Kaggle (see kaggle/); the notebooks load saved models and result files so they
execute in a few minutes on a laptop.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = """import os, sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from IPython.display import Image, Markdown, display
from src.io_utils import load_split
from src.tagging import spans_from_tags

def show(tokens, tags):
    out = []
    for s, e, t in spans_from_tags(tags):
        out.append(f"{' '.join(tokens[s:e])} [{t}]")
    return out

def metrics_table(names, tests=("maccrobat", "bc5cdr", "ncbi", "synthetic", "gold")):
    rows = []
    for n in names:
        p = ROOT / "results" / "metrics" / f"{n}.json"
        if p.exists():
            m = json.loads(p.read_text())
            rows.append({"model": n, **{t: m["results"][t]["strict"]["f1"] for t in tests if t in m["results"]}})
    return pd.DataFrame(rows).set_index("model").round(3) if rows else pd.DataFrame()

def fig(name):
    p = ROOT / "results" / "figures" / name
    return Image(str(p)) if p.exists() else Markdown(f"_{name} not generated yet_")
"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


NOTEBOOKS = {
    "L1_rules.ipynb": [
        md("""# Level 1 - Rules, dictionaries and off-the-shelf toolkits
Companion to [docs/01_rules_and_toolkits.md](../docs/01_rules_and_toolkits.md). We run the dictionary + regex
system on example sentences, evaluate it, and compare with scispaCy and Presidio."""),
        code(SETUP),
        md("## 1. A rule-based tagger in a few lines\n`RuleNER` = spaCy EntityRuler phrase patterns from `src/data/lexicons.py`, a dosage token pattern and a patient-name heuristic."),
        code("""from src.models.rules import RuleNER
rules = RuleNER()
for s in ["Mr. John Doe was given ibuprofen 400 mg for fever .",
          "Pt started on Tylenol 500mg and lisinopril for HTN .",
          "denies cp , sob . hx of t2dm on metformin"]:
    toks = s.split()
    print(s, "\\n   ->", show(toks, rules.predict([toks])[0]))"""),
        md("Brand names (*Tylenol*), glued doses (*500mg*) and lowercase abbreviations are exactly where dictionaries break."),
        md("## 2. Evaluate on the gold notes (core vs hard subset)"),
        code("""from src.evaluate import evaluate, _train_mentions
gold = load_split("test_gold")
res = evaluate(gold, rules.predict([r["tokens"] for r in gold]), "gold", _train_mentions(), n_boot=200)
print("overall", res["strict"]["f1"], "| core", res["subsets"]["core"]["strict"]["f1"], "| hard", res["subsets"]["hard"]["strict"]["f1"])
pd.DataFrame(res["per_type"]).T.round(3)"""),
        md("## 3. Level-1 results on every test set"),
        code("""metrics_table(["L1-rules-lexicon", "L1-rules-traindict", "L1-scispacy-bc5cdr", "L1-hunflair2", "L1-toolkit-combo", "L1-presidio"])"""),
        md("""**Takeaways.** Rules look strong on text that matches the dictionary (core gold notes) and collapse on real
clinical case reports and on the hard subset. scispaCy is excellent on BC5CDR (its training corpus) and weak on
clinical text. **Exercise:** add 5 brand names to the lexicon and measure the change on the hard subset."""),
    ],
    "L2_crf.ipynb": [
        md("# Level 2 - Conditional Random Fields\nCompanion to [docs/02_crf.md](../docs/02_crf.md)."),
        code(SETUP),
        md("## 1. Features of one token"),
        code("""from src.models.crf_model import token_features, CRFNER
toks = "Started metoprolol 25 mg twice daily".split()
feats = token_features(toks, 1)
{k: v for k, v in list(feats.items())[:25]}"""),
        md("## 2. Load the trained CRF and tag a sentence"),
        code("""crf_path = ROOT / "models" / "crf" / "crf.pkl"
if crf_path.exists():
    crf = CRFNER.load(crf_path)
    for s in ["Patient was started on atorvastatin 40 mg for hyperlipidemia .",
              "She reports chest tightness but denies fever ."]:
        t = s.split(); print(show(t, crf.predict([t])[0]))
else:
    print(f"CRF weights not available at {crf_path}")"""),
        md("## 3. What did it learn? Strongest features and transitions"),
        code("""feat = json.loads((ROOT / "results" / "crf_features.json").read_text())
pd.DataFrame({t: [f"{n} ({w:.2f})" for n, w in v[:8]] for t, v in feat["top_state_features"].items()})"""),
        code("""fig("crf_feature_importance.png")"""),
        md("## 4. Results and data efficiency"),
        code("""metrics_table(["L6-data-crf-f1", "L6-data-crf-f10", "L6-data-crf-f50", "L2-crf"])"""),
        md("The CRF doubles lexicon F1 on MACCROBAT and runs at >4,000 sentences/s on CPU, but plateaus after ~50% of the data. **Exercise:** remove lexicon features and retrain (`python -m src.models.crf_model`)."),
    ],
    "L3_bilstm.ipynb": [
        md("""# Level 3 - BiLSTM-CRF with a character CNN
Companion to [docs/03_bilstm_crf.md](../docs/03_bilstm_crf.md). Training runs on Kaggle (`kaggle/train_bilstm.py`);
here we inspect the architecture, load the saved model and compare embedding initialisations."""),
        code(SETUP),
        code("""from src.models.bilstm_crf import BiLSTMCRF
m = BiLSTMCRF(n_words=20000, n_chars=100, n_tags=11)
print(m)
print(f"{sum(p.numel() for p in m.parameters())/1e6:.2f}M parameters")"""),
        code("""from pathlib import Path
d = ROOT / "models" / "L3-bilstm-pubmed_w2v-s13"
wt = d / "model.pt"
if wt.exists():
    from src.models.bilstm_crf import BiLSTMNER
    bl = BiLSTMNER(d)
    for s in ["Mr. Arjun Mehta was given amoxicillin 500 mg for otitis media .", "No evidence of DVT ."]:
        t = s.split(); print(show(t, bl.predict([t])[0]))
else:
    print(f"BiLSTM weights not available at {wt}; metrics below still load from results/")"""),
        md("## Embedding ablation and seeds"),
        code("""metrics_table([f"L3-bilstm-{e}-s13" for e in ["random", "word2vec", "fasttext", "glove", "pubmed_w2v"]] +
              ["L3-bilstm-pubmed_w2v-s21", "L3-bilstm-pubmed_w2v-s42", "L3-bilstm-random-s21", "L3-bilstm-random-s42"])"""),
        code("""fig("embedding_ablation.png")"""),
        md("**Exercise:** freeze the embeddings instead of fine-tuning them. Which initialisation suffers most?"),
    ],
    "L4_transformers.ipynb": [
        md("# Level 4 - Biomedical transformers, LoRA and QLoRA\nCompanion to [docs/04_transformers.md](../docs/04_transformers.md)."),
        code(SETUP),
        md("## 1. Sub-word alignment: only the first piece of each word carries the label"),
        code("""from src.models.transformer_ner import load_tokenizer, encode
pb = ROOT / "models" / "L4-pubmedbert-full-s13"
if (pb / "model.safetensors").exists() or (pb / "pytorch_model.bin").exists() or (pb / "tokenizer.json").exists():
    tok = load_tokenizer(str(pb))
    rec = {"tokens": ["Hydroxychloroquine", "200", "mg", "for", "lupus"], "tags": ["B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "O", "B-DISEASE"]}
    f = encode([rec], tok, 64)[0]
    display(pd.DataFrame({"piece": tok.convert_ids_to_tokens(f["input_ids"]), "word_id": f["word_ids"], "label_id": f["labels"]}).T)
else:
    print(f"PubMedBERT tokenizer/weights not available at {pb}")"""),
        md("## 2. Inference with the fine-tuned PubMedBERT"),
        code("""from src.models.transformer_ner import TransformerNER
pb = ROOT / "models" / "L4-pubmedbert-full-s13"
if (pb / "model.safetensors").exists() or (pb / "pytorch_model.bin").exists():
    ner = TransformerNER(pb)
    sents = ["Mrs. Lakshmi Iyer , 71 , with CKD and atrial fibrillation was started on apixaban 2.5 mg twice daily .",
             "pt c/o HA and photophobia , given ketorolac 30 mg IV ."]
    for s in sents:
        t = s.split(); tags, probs = ner.predict_with_probs([t])
        print([(x, round(p, 2)) for x, p in zip(show(t, tags[0]), [min(probs[0][a:b]) for a, b, _ in spans_from_tags(tags[0])])])
else:
    print(f"PubMedBERT weights not available at {pb}; metrics cells below still work from results/")"""),
        md("## 3. Backbones (3 seeds) and PEFT"),
        code("""rows = []
for b in ["bert-base", "biobert", "pubmedbert", "bioclinical-modernbert"]:
    t = metrics_table([f"L4-{b}-full-s{s}" for s in (13, 21, 42)])
    rows.append(t.mean().rename(b).round(3))
pd.DataFrame(rows)"""),
        code("""metrics_table(["L4-pubmedbert-full-s13", "L4-pubmedbert-lora-r4-f100", "L4-pubmedbert-lora-r8-f100", "L4-pubmedbert-lora-r16-f100",
               "L4-pubmedbert-qlora-r8-f100", "L4-pubmedbert-multihead", "L4-pubmedbert-multihead-routed"])"""),
        code("""fig("peft_comparison.png")"""),
        md("**Exercise:** label every sub-token instead of the first one and compare strict F1."),
    ],
    "L5_gliner_llm.ipynb": [
        md("# Level 5 - Open-vocabulary NER (GLiNER-BioMed) and LLMs\nCompanion to [docs/05_gliner_and_llms.md](../docs/05_gliner_and_llms.md)."),
        code(SETUP),
        md("## 1. GLiNER: entity types are just strings\nWe can ask for a type the model was never fine-tuned on - here *lab test* and *procedure*."),
        code("""from gliner import GLiNER
g = GLiNER.from_pretrained("Ihor/gliner-biomed-base-v1.0")
text = "John Doe had an elevated troponin and underwent coronary angiography; started aspirin 81 mg for NSTEMI."
for e in g.predict_entities(text, ["patient name", "disease", "drug", "dosage", "lab test", "procedure"], threshold=0.4):
    print(f"{e['text']:28s} {e['label']:14s} {e['score']:.2f}")"""),
        md("## 2. Zero-shot vs few-shot"),
        code("""metrics_table(["L5-gliner-biomed-base-zeroshot", "L5-gliner-biomed-bi-base-zeroshot", "L5-gliner-biomed-large-zeroshot",
               "L5-gliner-biomed-base-k10", "L5-gliner-biomed-base-k50", "L5-gliner-biomed-base-k100",
               "L5-gliner-biomed-bi-base-k100", "L4-pubmedbert-full-s13"])"""),
        md("## 3. LLMs: prompt, parse, align\nThe LLM returns strings; aligning them back to tokens is where many errors come from."),
        code("""from src.models.llm_ner import build_prompt, parse_answer, align
toks = "Started metformin 500 mg BD for T2DM ; denies polyuria .".split()
print(build_prompt(toks, ["DISEASE", "MEDICATION", "DOSAGE", "SYMPTOM"]))
answer = '{"entities": [{"text": "metformin", "type": "MEDICATION"}, {"text": "500mg", "type": "DOSAGE"}, {"text": "T2DM", "type": "DISEASE"}, {"text": "polyuria", "type": "SYMPTOM"}]}'
print(align(toks, parse_answer(answer)))   # "500mg" cannot be aligned to "500 mg" -> a lost entity"""),
        code("""p = ROOT / "results" / "llm_subset_table.md"
display(Markdown(p.read_text()) if p.exists() else Markdown("_LLM results not available yet_"))"""),
    ],
    "L6_research.ipynb": [
        md("# Level 6 - Research experiments\nCompanion to [docs/06_research_experiments.md](../docs/06_research_experiments.md)."),
        code(SETUP),
        md("## Main comparison table"),
        code("""display(Markdown((ROOT / "results" / "main_table.md").read_text()))"""),
        md("## Data efficiency, synthetic mix, cross-corpus transfer"),
        code("""display(fig("data_efficiency.png"), fig("synthetic_mix.png"), fig("cross_corpus.png"))"""),
        md("## Robustness, calibration, speed"),
        code("""display(fig("robustness.png"), fig("calibration.png"), fig("speed_accuracy.png"))"""),
        code("""r = json.loads((ROOT / "results" / "robustness.json").read_text())
pd.DataFrame(r["maccrobat"]).T"""),
        md("## Seen vs unseen mentions, per-type F1, error analysis"),
        code("""display(fig("seen_unseen.png"), fig("per_type.png"))
display(Markdown((ROOT / "results" / "error_analysis.md").read_text()[:3000]))"""),
        md("## Ensembles by span voting"),
        code("""metrics_table([f"L6-ensemble-{n}-k{k}" for n, ks in [("pubmedbert-seeds", (1, 2, 3)), ("encoders", (1, 2, 3, 4)), ("diverse", (2, 3, 4))] for k in ks])"""),
    ],
    "context_layer.ipynb": [
        md("# The clinical context layer\nCompanion to [docs/07_clinical_context.md](../docs/07_clinical_context.md): negation, abbreviations, UMLS linking, medication-dosage relations, de-identification and structured JSON."),
        code(SETUP),
        md("## 1. Assertion status"),
        code("""from src.context.negation import ConTextAnnotator, negex_window
ctx = ConTextAnnotator(extended=True)
toks = "Mother had breast cancer . Pt denies fever but reports cough . Rule out pneumonia .".split()
spans = [(2, 4, "DISEASE"), (7, 8, "SYMPTOM"), (10, 11, "SYMPTOM"), (14, 15, "DISEASE")]
list(zip([" ".join(toks[s:e]) for s, e, _ in spans], ctx(toks, spans), negex_window(toks, spans)))"""),
        code("""c = json.loads((ROOT / "results" / "context_eval.json").read_text())
pd.DataFrame({k: {m: v["macro_f1"] for m, v in d.items()} for k, d in c["learned_vs_rules"].items()})"""),
        md("## 2. Abbreviations and UMLS linking"),
        code("""from src.context.abbreviations import find_abbreviations
from src.context.entity_linking import link
print(find_abbreviations("Chronic kidney disease (CKD) with HTN; CKD stage 3. Complains of SOB."))
for m, t in [("heart attack", "DISEASE"), ("shortness of breath", "SYMPTOM"), ("Tylenol", "MEDICATION")]:
    print(m, "->", link(m, t)[0])"""),
        md("## 3. Medication-dosage relations"),
        code("""from src.context.relations import rule_link
toks = "aspirin 81 mg daily and 40 mg of atorvastatin at night".split()
spans = [(0, 1, "MEDICATION"), (1, 3, "DOSAGE"), (5, 7, "DOSAGE"), (8, 9, "MEDICATION")]
[(" ".join(toks[d[0]:d[1]]), " ".join(toks[m[0]:m[1]])) for d, m in rule_link(toks, spans)]"""),
        code("""pd.DataFrame(json.loads((ROOT / "results" / "relation_eval.json").read_text())).T"""),
        md("## 4. The full pipeline -> structured JSON (with de-identification)"),
        code("""from src.context.structured_output import analyze, EXAMPLE_NOTE
pb = ROOT / "models" / "L4-pubmedbert-full-s13"
if (pb / "model.safetensors").exists() or (pb / "pytorch_model.bin").exists():
    res = analyze(EXAMPLE_NOTE, "pubmedbert", deid="obi+ner")
    print(json.dumps(res["summary"], indent=1)); print(res["deidentified"]["text"])
    display(pd.DataFrame(res["medications"])[["medication", "dosage", "frequency", "route", "assertion"]])
else:
    print(f"PubMedBERT weights missing at {pb}; skipping live analyze() demo")"""),
        code("""pd.DataFrame(json.loads((ROOT / "results" / "deid_eval.json").read_text())["test_synthetic"]).T"""),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        if a.only and a.only not in name:
            continue
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "healthcare-ner", "display_name": "Python (healthcare-ner)", "language": "python"}
        path = NB_DIR / name
        if not a.no_exec:
            from nbconvert.preprocessors import ExecutePreprocessor

            ep = ExecutePreprocessor(timeout=1200, kernel_name="healthcare-ner", allow_errors=True)
            ep.preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
        nbf.write(nb, path)
        errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
        print(f"{name}: {'executed' if not a.no_exec else 'built'}; errors: {len(errors)}")
        for e in errors[:3]:
            print("   ", e.get("ename"), e.get("evalue", "")[:200])


if __name__ == "__main__":
    main()
