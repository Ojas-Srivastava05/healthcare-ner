"""Build report/slides.pptx from the results tables and figures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
OUT = ROOT / "report" / "slides.pptx"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x55, 0x55)
ACCENT = RGBColor(0xD9, 0x5F, 0x0E)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def _text(slide, text, left, top, width, height, size=18, bold=False, color=GREY):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.space_after = Pt(6)
    return tb


def slide(title, bullets=None, image=None, notes=None, img_left=True):
    s = prs.slides.add_slide(BLANK)
    _text(s, title, Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9), size=30, bold=True, color=NAVY)
    if image and Path(image).exists():
        if bullets:
            s.shapes.add_picture(str(image), Inches(6.4) if not img_left else Inches(0.5), Inches(1.3), width=Inches(6.4))
            _text(s, [f"• {b}" for b in bullets], Inches(0.5) if not img_left else Inches(7.1), Inches(1.4),
                  Inches(5.7), Inches(5.5), size=17)
        else:
            pic = s.shapes.add_picture(str(image), Inches(0.9), Inches(1.2), height=Inches(6.0))
            if pic.width > Inches(11.5):
                ratio = Inches(11.5) / pic.width
                pic.width, pic.height = Inches(11.5), Emu(int(pic.height * ratio))
    elif bullets:
        _text(s, [f"• {b}" for b in bullets], Inches(0.7), Inches(1.4), Inches(12), Inches(5.6), size=20)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def table_slide(title, header, rows, col_widths=None, note=None, highlight_col=None):
    s = prs.slides.add_slide(BLANK)
    _text(s, title, Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9), size=30, bold=True, color=NAVY)
    n_rows, n_cols = len(rows) + 1, len(header)
    height = Inches(min(5.6, 0.38 * n_rows))
    tbl = s.shapes.add_table(n_rows, n_cols, Inches(0.5), Inches(1.3), Inches(12.3), height).table
    for j, h in enumerate(header):
        c = tbl.cell(0, j)
        c.text = h
        c.text_frame.paragraphs[0].font.size = Pt(13)
        c.text_frame.paragraphs[0].font.bold = True
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            c = tbl.cell(i, j)
            bold = v.startswith("**")
            c.text = v.replace("**", "")
            p = c.text_frame.paragraphs[0]
            p.font.size = Pt(12)
            p.font.bold = bold
            if bold:
                p.font.color.rgb = ACCENT
    if col_widths:
        for j, w in enumerate(col_widths):
            tbl.columns[j].width = Inches(w)
    if note:
        _text(s, note, Inches(0.5), Inches(1.4) + height, Inches(12.3), Inches(0.8), size=12)
    return s


def md_table(path: Path):
    rows = [ln.strip().strip("|").split("|") for ln in path.read_text().splitlines() if ln.startswith("|")]
    header, body = [c.strip() for c in rows[0]], [[c.strip() for c in r] for r in rows[2:]]
    return header, body


def main():
    # 1 Title
    s = prs.slides.add_slide(BLANK)
    _text(s, "Named Entity Recognition for Healthcare", Inches(0.8), Inches(2.2), Inches(11.7), Inches(1.2), size=44, bold=True, color=NAVY)
    _text(s, "Basic to expert: rules -> CRF -> BiLSTM-CRF -> transformers -> GLiNER & LLMs -> research",
          Inches(0.8), Inches(3.4), Inches(11.7), Inches(0.8), size=22)
    _text(s, "Entities: DISEASE · MEDICATION · DOSAGE · SYMPTOM · PATIENT   |   + negation, UMLS linking, dose relations, de-identification",
          Inches(0.8), Inches(4.3), Inches(11.7), Inches(0.8), size=16, color=ACCENT)

    slide("Why clinical NER?", [
        "Most clinical facts live in free text: notes, discharge summaries, case reports",
        "\"Pt denies chest pain; started amlodipine 5 mg for HTN\" -> SYMPTOM (negated), MEDICATION + DOSAGE, DISEASE (UMLS C0020538)",
        "Hard: abbreviations, brand names, typos, vague boundaries, context (negation, family history), privacy, domain shift",
        "Goal: compare every method family fairly, explain each level, study what drives performance, ship a usable system",
    ])

    slide("Related systems and what we add", [
        "scispaCy, HunFlair2, BERN2: biomedical NER on abstracts (Chemical/Disease) - no symptoms, dosages or patients",
        "medspaCy (ConText), MedCAT: clinical context and linking - we add a learned assertion model evaluated on real labels",
        "Presidio, obi/deid_roberta: de-identification - we measure clinical over-masking and combine with our NER",
        "GLiNER-BioMed, UniversalNER, NERLlama3.1: open-vocabulary / LLM NER - we put them on the same clinical benchmark",
        "Typical GitHub projects fine-tune one BERT on one corpus; we use 5 sources, 6 method levels, seeds + CIs, research studies, app + API",
    ])

    audit = json.loads((RES / "dataset_audit.json").read_text())["overlap"] if (RES / "dataset_audit.json").exists() else {}
    seen = {k.replace("test_", ""): f"{v['seen_mention_ratio']:.0%}" for k, v in audit.items()}
    table_slide("Data: one schema, five sources", ["Source", "Text", "Labels used", "Role", "Test mentions seen in train"], [
        ["MACCROBAT2020", "200 real clinical case reports", "DISEASE, SYMPTOM, MEDICATION, DOSAGE, negation", "train/dev/test (split by document)", seen.get("maccrobat", "-")],
        ["BC5CDR", "1,500 PubMed abstracts", "Chemical->MEDICATION, DISEASE", "train/dev/test", seen.get("bc5cdr", "-")],
        ["NCBI-disease", "793 abstracts", "DISEASE", "test only (unseen diseases)", seen.get("ncbi", "-")],
        ["Template synthetic", "3,000 notes (Faker)", "all 5 + context", "train/dev/test; only PATIENT source", seen.get("synthetic", "-")],
        ["Gold notes", "150 hand-written (50 hard)", "all 5 + context + dose links", "test only", "-"],
    ], col_widths=[2.0, 2.6, 3.1, 2.8, 1.8], note="Each test set is scored only on the entity types it annotates.")

    slide("Six levels, one evaluation", [
        "L1 Rules & toolkits: regex + dictionaries, scispaCy, HunFlair2, Presidio",
        "L2 CRF: handcrafted features + structured prediction",
        "L3 BiLSTM-CRF + char-CNN: embedding ablation (random, word2vec, fastText, GloVe, PubMed)",
        "L4 Transformers: BERT, BioBERT, PubMedBERT, BioClinical ModernBERT; LoRA / QLoRA; multi-head",
        "L5 GLiNER-BioMed (zero/few-shot) and Qwen2.5-7B (prompting, QLoRA, self-consistency)",
        "L6 Research: data efficiency, synthetic mix, cross-corpus, robustness, calibration, ensembles",
        "Same metrics everywhere: strict + partial F1, per type, seen/unseen recall, bootstrap 95% CI, 3 seeds, speed",
    ])

    if (RES / "main_table.md").exists():
        header, body = md_table(RES / "main_table.md")
        keep = ("Rules (+train", "CRF", "BiLSTM-CRF (PubMed", "BERT-base", "PubMedBERT |", "PubMedBERT", "QLoRA", "ModernBERT",
                "GLiNER-BioMed-bi zero", "GLiNER-BioMed 100", "Qwen", "3 seeds", "diverse")
        rows = [r for r in body if any(k in r[0] for k in keep) and "merged" not in r[0] and "routed" not in r[0]]
        cols = [0, 1, 2, 3, 5, 6, 9]
        table_slide("Main results (strict F1)", [header[c] for c in cols], [[r[c] for c in cols] for r in rows][:16],
                    col_widths=[3.9, 1.5, 1.5, 1.5, 1.5, 1.4, 1.0],
                    note="± = std over 3 seeds. Bold = best. LLM rows use 200-sentence subsets per test set.")

    slide("Speed vs accuracy", ["Rules and CRF: thousands of sentences/s on CPU", "Transformers: 345-742 sent/s on a T4",
                                "GLiNER: 3-5x slower (scores every span)", "7B LLM: orders of magnitude slower",
                                "PubMedBERT = best accuracy per unit of compute"], image=FIG / "speed_accuracy.png")
    slide("Data efficiency: who wins with little data?", ["~100 labelled sentences: GLiNER 0.48 vs PubMedBERT 0.18 vs CRF 0.21",
                                                         ">= 1k sentences: fine-tuned encoder wins and keeps improving",
                                                         "CRF plateaus at 50% of the data"], image=FIG / "data_efficiency.png")
    slide("Synthetic-to-real mix", ["Fixed 4,000-sentence budget", "20% synthetic: gold notes 0.63 -> 0.92 (patients + clinical phrasing)",
                                    "Cost on real corpora ~1.4 points", "100% synthetic collapses on real text (0.30)"],
          image=FIG / "synthetic_mix.png")
    slide("Cross-corpus transfer", ["Abstracts -> case reports: 0.31", "Case reports -> abstracts: 0.59",
                                    "In-domain specialist beats mixed model on its own corpus (0.68 vs 0.65)",
                                    "Multi-head with routing keeps the mix without label conflicts"], image=FIG / "cross_corpus.png")
    slide("Robustness", ["ALL-CAPS: BERT-base 0.59 -> 0.00, ModernBERT 0.63 -> 0.31", "Uncased PubMedBERT: unaffected",
                         "15% typos / no punctuation: -3 to -6 points"], image=FIG / "robustness.png")
    slide("Calibration and ensembles", ["All models over-confident, most out of domain",
                                        "Temperature scaling: ECE 0.154 -> 0.114 (PubMedBERT, MACCROBAT)",
                                        "Top-80% most confident entities: precision 0.72 -> flag the rest for review",
                                        "3-seed majority vote: +1.8 F1 on MACCROBAT; diverse 5-model vote: best BC5CDR and gold"],
          image=FIG / "calibration.png")

    ctx = json.loads((RES / "context_eval.json").read_text())["learned_vs_rules"]["test_maccrobat"] if (RES / "context_eval.json").exists() else None
    rel = json.loads((RES / "relation_eval.json").read_text()) if (RES / "relation_eval.json").exists() else None
    deid = json.loads((RES / "deid_eval.json").read_text()) if (RES / "deid_eval.json").exists() else None
    rows = []
    if ctx:
        rows.append(["Negation (real MACCROBAT labels)", f"ConText+ rules {ctx['context+']['negated']['f1']}", f"**Learned LR {ctx['learned_lr']['negated']['f1']}"])
    if rel:
        r = rel["test_maccrobat"]
        rows.append(["Medication-dosage relations (MACCROBAT)", f"Rules {r['rule']['f1']}", f"**Gradient boosting {r['learned_gbm']['f1']}"])
    if deid:
        g = deid["test_gold"]
        rows.append(["De-identification, name recall (gold)", f"Presidio {g['presidio']['name_token_recall']} (over-masks {g['presidio']['clinical_overmask_rate']:.0%})",
                     f"**obi + NER {g['obi+ner']['name_token_recall']} (over-masks {g['obi+ner']['clinical_overmask_rate']:.0%})"])
    rows.append(["UMLS linking (lexicon terms)", "TF-IDF char 3-grams over UMLS-MeSH", "**Exact top-1: 96.8% diseases, 98.0% drugs"])
    table_slide("Clinical context layer", ["Component", "Baseline", "Ours"], rows, col_widths=[4.0, 4.1, 4.2])

    slide("Error analysis (PubMedBERT, MACCROBAT)", [
        "38% missed: vague/procedural mentions (\"general anaesthesia\", \"nerve involvement\")",
        "28% false positives: often plausible but un-annotated mentions",
        "16% boundaries: \"0.5 μg / kg\" vs \"μg / kg\"; partial F1 is 8 points above strict",
        "14% type confusion: all SYMPTOM <-> DISEASE",
        "Gold notes: boundaries dominate (\"DM\" vs \"DM 2\"), plus brand names (Glycomet, Creon)",
    ], image=FIG / "per_type.png", img_left=False)

    slide("Demo: Streamlit app + REST API", ["Compare up to 3 models side by side", "Negated = strike-through, family = underline, hypothetical = italic",
                                             "UMLS concept per entity, medication table, de-identified note, JSON download",
                                             "FastAPI: POST /extract; Dockerfile included"], image=FIG / "app_screenshot.png")

    slide("Limitations and ethics", [
        "No hospital EHR notes (MIMIC/i2b2 need data-use agreements) - expect lower real-world scores",
        "BC5CDR Chemical ≠ Medication; PATIENT labels only from synthetic notes",
        "Gold set is small (150 notes): ±2.5 F1 confidence intervals",
        "De-identification is a prototype - human review required; not a medical device",
    ])
    slide("Conclusions", [
        "PubMedBERT fine-tuned on mixed real + synthetic data: best accuracy-cost trade-off",
        "QLoRA matches it with 0.3% of the parameters; GLiNER-BioMed wins with little or no labelled data",
        "Reliability matters as much as the model: routing, casing, calibration, seed ensembles, learned context",
        "Future: MIMIC/n2c2 evaluation, more entity types, SapBERT linking, distilling the ensemble",
    ])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print("wrote", OUT, len(prs.slides), "slides")


if __name__ == "__main__":
    sys.exit(main())
