"""Healthcare NER demo: run any level's model on a clinical note and inspect the structured output.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402
from src.context.structured_output import EXAMPLE_NOTE, analyze, available_models, load_ner  # noqa: E402

COLORS = {"DISEASE": "#ef9a9a", "MEDICATION": "#90caf9", "DOSAGE": "#ce93d8", "SYMPTOM": "#ffcc80", "PATIENT": "#a5d6a7"}
EXAMPLES = {
    "Influenza admission": EXAMPLE_NOTE,
    "Cardiology follow-up": (
        "Mrs. Priya Raman is a 67-year-old woman with atrial fibrillation and CKD stage 3 seen for follow-up. "
        "She reports palpitations and mild ankle swelling but no syncope. Apixaban 5 mg twice daily was continued "
        "and furosemide 40 mg every morning was added. Her brother died of a myocardial infarction at 58. "
        "Rule out heart failure with an echocardiogram."),
    "Terse ED note": (
        "pt maria gonzalez 34F c/o HA x2d, n/v, photophobia. denies fever or neck stiffness. hx migraine. "
        "given ketorolac 30 mg IV and metoclopramide 10 mg IV. d/c on sumatriptan 50mg prn."),
    "Case report (MACCROBAT style)": (
        "A 45-year-old man presented with progressive dyspnea and hemoptysis. Chest CT revealed bilateral pulmonary "
        "nodules. Biopsy confirmed granulomatosis with polyangiitis. He was treated with methylprednisolone 1 g daily "
        "for 3 days followed by rituximab 375 mg/m2 weekly. There was no evidence of renal involvement."),
}
ASSERTION_STYLE = {"negated": "text-decoration: line-through;", "family": "border-bottom: 2px dotted #333;",
                   "hypothetical": "font-style: italic; opacity: 0.75;"}

st.set_page_config(page_title="Healthcare NER - basic to expert", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_model(name: str):
    return load_ner(name)


def highlight(text: str, entities: list[dict]) -> str:
    out, pos = [], 0
    for e in sorted(entities, key=lambda x: x["start"]):
        if e["start"] < pos:
            continue
        out.append(html.escape(text[pos:e["start"]]))
        style = f"background:{COLORS.get(e['type'], '#eee')}; padding:1px 4px; border-radius:4px; " \
                + ASSERTION_STYLE.get(e.get("assertion") or "", "")
        tip = [e["type"]]
        if e.get("assertion") and e["assertion"] != "present":
            tip.append(e["assertion"])
        if e.get("umls"):
            tip.append(f"{e['umls']['cui']} {e['umls']['matched_alias']}")
        if e.get("abbreviation"):
            tip.append(f"= {e['abbreviation']['expansion']}")
        label = f"<sub style='font-size:0.6em; font-weight:600'>{e['type'][:3]}</sub>"
        body = f"<span title='{html.escape(' | '.join(tip))}' style='{style}'>{html.escape(text[e['start']:e['end']])}{label}</span>"
        if e.get("umls"):
            body = (f"<a href='https://uts.nlm.nih.gov/uts/umls/concept/{e['umls']['cui']}' target='_blank' "
                    f"style='text-decoration:none; color:inherit'>{body}</a>")
        out.append(body)
        pos = e["end"]
    out.append(html.escape(text[pos:]))
    return "<div style='line-height:2.1; font-size:1.02em'>" + "".join(out).replace("\n", "<br>") + "</div>"


def legend() -> str:
    chips = " ".join(f"<span style='background:{c}; padding:2px 6px; border-radius:4px; margin-right:4px'>{t}</span>"
                     for t, c in COLORS.items())
    return (chips + " &nbsp; <s>negated</s> &nbsp; <span style='border-bottom:2px dotted #333'>family history</span>"
            " &nbsp; <i>hypothetical</i> &nbsp; (hover for UMLS concept, click to open)")


models = available_models()
with st.sidebar:
    st.header("Settings")
    chosen = st.multiselect("Models (pick 1-3 to compare)", list(models), default=[list(models)[0]],
                            format_func=lambda k: models[k], max_selections=3)
    link_umls = st.toggle("Link to UMLS / MeSH", value=True)
    deid = st.selectbox("De-identification", ["off", "obi+ner", "presidio", "obi", "ner", "union"], index=0)
    st.caption("Assertion status uses the learned classifier trained on MACCROBAT + synthetic notes; "
               "dosage links use the learned pairwise model.")

tab_demo, tab_results, tab_about = st.tabs(["Demo", "Results", "About"])

with tab_demo:
    st.title("Named Entity Recognition for Healthcare")
    ex = st.selectbox("Example note", list(EXAMPLES))
    text = st.text_area("Clinical text", EXAMPLES[ex], height=160)
    st.markdown(legend(), unsafe_allow_html=True)
    if st.button("Extract entities", type="primary") and text.strip() and chosen:
        cols = st.columns(len(chosen))
        results = {}
        for col, name in zip(cols, chosen):
            with col:
                st.subheader(models[name])
                with st.spinner("Running..."):
                    res = analyze(text, name, link_umls=link_umls, deid=None if deid == "off" else deid,
                                  ner=get_model(name))
                results[name] = res
                st.markdown(highlight(text, res["entities"]), unsafe_allow_html=True)
                st.caption(f"{len(res['entities'])} entities - NER {res['timing_ms']['ner']:.0f} ms, "
                           f"total {res['timing_ms']['total']:.0f} ms")
                if res["medications"]:
                    st.markdown("**Medications**")
                    st.dataframe([{k: m[k] for k in ("medication", "dosage", "frequency", "route", "assertion")}
                                  for m in res["medications"]], hide_index=True, width="stretch")
                s = res["summary"]
                st.markdown(f"**Diagnoses:** {', '.join(s['diseases']) or '-'}  \n"
                            f"**Symptoms:** {', '.join(s['symptoms']) or '-'}  \n"
                            f"**Negated:** {', '.join(s['negated']) or '-'}  \n"
                            f"**Family history:** {', '.join(s['family_history']) or '-'}  \n"
                            f"**Hypothetical:** {', '.join(s['hypothetical']) or '-'}")
                if res.get("deidentified"):
                    st.markdown("**De-identified text**")
                    st.code(res["deidentified"]["text"], language=None)
                with st.expander("Entities table"):
                    st.dataframe([{"text": e["text"], "type": e["type"], "assertion": e.get("assertion"),
                                   "CUI": (e.get("umls") or {}).get("cui"),
                                   "concept": (e.get("umls") or {}).get("matched_alias"),
                                   "expansion": (e.get("abbreviation") or {}).get("expansion")}
                                  for e in res["entities"]], hide_index=True, width="stretch")
        payload = results[chosen[0]] if len(chosen) == 1 else results
        st.download_button("Download JSON", json.dumps(payload, indent=2), file_name="clinical_ner.json",
                           mime="application/json")
        with st.expander("Structured JSON"):
            st.json(payload)

with tab_results:
    st.header("Benchmark results")
    table = RESULTS_DIR / "main_table.md"
    if table.exists():
        st.markdown(table.read_text())
    for fig, caption in [("data_efficiency.png", "Data efficiency"), ("cross_corpus.png", "Cross-corpus transfer"),
                         ("synthetic_mix.png", "Synthetic-to-real mix"), ("speed_accuracy.png", "Speed vs accuracy"),
                         ("peft_comparison.png", "Full FT vs LoRA vs QLoRA"), ("seen_unseen.png", "Seen vs unseen"),
                         ("per_type.png", "Per-type F1"), ("robustness.png", "Robustness"),
                         ("calibration.png", "Calibration")]:
        p = FIGURES_DIR / fig
        if p.exists():
            st.image(str(p), caption=caption)

with tab_about:
    st.markdown((ROOT / "README.md").read_text() if (ROOT / "README.md").exists() else "")
    st.warning("Research prototype. Not a medical device; do not use for clinical decisions.")
