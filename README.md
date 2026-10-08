# Named Entity Recognition for Healthcare - Basic to Expert

Extract **DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT** entities from clinical text, and learn every major
NER method along the way: rules -> CRF -> BiLSTM-CRF -> biomedical transformers (full / LoRA / QLoRA / multi-head)
-> GLiNER and LLMs -> research experiments. A clinical context layer adds negation, family history, UMLS linking,
medication-dosage relations and de-identification. Everything is served in a Streamlit app and a REST API.

![Streamlit demo](results/figures/app_screenshot.png)

## Headline results

Strict entity-level F1 (exact span and type). ± = std over 3 seeds. Full table: [`results/main_table.md`](results/main_table.md).

| Model | MACCROBAT (real case reports) | BC5CDR (abstracts) | NCBI (unseen diseases) | Gold notes | Params | Sent/s (T4) |
|---|---|---|---|---|---|---|
| L1 Rules + dictionary | 0.389 | 0.628 | 0.177 | 0.856 | - | 3,276 |
| L2 CRF | 0.470 | 0.790 | 0.417 | 0.855 | 0.1M | 4,428 (CPU) |
| L3 BiLSTM-CRF (PubMed word2vec) | 0.559 ± 0.009 | 0.823 ± 0.004 | 0.439 ± 0.025 | 0.838 ± 0.031 | 9.6M | 659 |
| L4 PubMedBERT (full fine-tuning) | **0.656 ± 0.006** | 0.879 ± 0.001 | 0.702 ± 0.003 | 0.922 ± 0.006 | 109M | 742 |
| L4 PubMedBERT QLoRA r8 | 0.638 | 0.863 | 0.699 | 0.934 | 0.3M trainable | 547 |
| L5 GLiNER-BioMed-bi zero-shot | 0.423 | 0.675 | 0.666 | 0.930 | 242M | 132 |
| L5 Qwen2.5-7B QLoRA (200-sentence subsets) | 0.642 | 0.766 | 0.608 | 0.943 | 7.6B | 0.72 |
| L6 Ensemble (3 PubMedBERT seeds, 2/3 votes) | **0.674** | 0.886 | **0.717** | 0.926 | - | - |

Findings from the research studies ([`docs/06_research_experiments.md`](docs/06_research_experiments.md)):

* With **~100 labelled sentences**, few-shot GLiNER (0.48) beats a fine-tuned transformer (0.18) and a CRF (0.21).
* **20% synthetic notes** lift the clinical gold notes from 0.63 to 0.92; 100% synthetic collapses on real text (0.30).
* **Abstracts do not transfer** to case reports (BC5CDR -> MACCROBAT 0.31).
* **Cased models fail on ALL-CAPS** text (BERT-base 0.59 -> 0.00); uncased PubMedBERT is immune.
* Every model is **over-confident**; temperature scaling cuts calibration error by 25-45%.
* A **learned assertion classifier** beats medspaCy ConText rules on real negations (0.78 vs 0.70 F1).

## Repository layout

```
configs/experiments.yaml     every experiment, its settings and output names
data/                        raw downloads, processed JSONL splits, CoNLL files, gold notes (data/gold/)
docs/                        the basic-to-expert learning track (00_foundations ... 07_clinical_context)
notebooks/                   executed notebooks, one per level + context layer
src/data/                    loaders (MACCROBAT, BC5CDR, NCBI), synthetic generators, gold set + IAA, audit
src/models/                  rules, toolkits, CRF, BiLSTM-CRF, transformers (+LoRA/QLoRA/multi-head), GLiNER, LLM
src/context/                 negation/assertion, abbreviations, UMLS linking, relations, de-id, structured JSON
src/research/                ensembles, calibration, robustness, comparison tables and figures
src/evaluate.py              strict/partial F1, per type, seen/unseen, bootstrap CIs, speed
kaggle/                      GPU job scripts run on Kaggle (T4 x2)
scripts/                     Kaggle runner, notebook builder, model-card generator, slides builder
app/streamlit_app.py         interactive demo        api/main.py   FastAPI service
report/                      report.md, slides.pptx, model_cards/
results/                     metrics/, predictions/, figures/, tables and JSON summaries
tests/                       pytest suite
```

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz \
            https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
python -m spacy download en_core_web_sm        # used by Presidio
python -m ipykernel install --sys-prefix --name healthcare-ner   # kernel used by the notebooks

python -m src.data.build_splits     # download + map + split all corpora, write the audit
pytest                              # 22 tests
```

### Run the demo and API

```bash
streamlit run app/streamlit_app.py                 # http://localhost:8501
uvicorn api.main:app --port 8000                   # http://localhost:8000/docs
curl -X POST localhost:8000/extract -H 'Content-Type: application/json' \
     -d '{"text": "Pt denies chest pain. Started amlodipine 5 mg for HTN.", "model": "pubmedbert", "link_umls": true}'
docker build -t healthcare-ner . && docker run -p 8501:8501 healthcare-ner   # Docker (needs the models/ folder)
```

The app needs trained models in `models/` (produced by the Kaggle jobs; the CRF and rules work on CPU without them).

### Reproduce the experiments

| Step | Command | Where |
|---|---|---|
| Rules, toolkits, CRF | `python -m src.models.rules`, `python -m src.models.toolkits`, `python -m src.models.crf_model` | CPU |
| BiLSTM-CRF, transformers, GLiNER, LLM | `python scripts/kaggle_run.py run kaggle/train_<x>.py --slug <name>` (uploads code, runs on Kaggle GPU, downloads predictions) | Kaggle T4 |
| Score everything | `python -m src.evaluate score-dir` | CPU |
| Context layer | `python -m src.context.negation`, `.relations`, `.deid`, `.entity_linking` | CPU |
| Research | `python -m src.research.ensemble`, `.calibration`, `.robustness`, `.compare` | CPU |
| Notebooks / cards / slides | `python scripts/build_notebooks.py`, `scripts/make_model_cards.py`, `scripts/make_slides.py` | CPU |

Kaggle jobs need `~/.kaggle/kaggle.json`; see `scripts/kaggle_run.py --help`. Kaggle allows two GPU sessions at once.

## Learning track

| Level | Doc | Notebook | Idea in one line |
|---|---|---|---|
| 0 | [Foundations](docs/00_foundations.md) | - | BIO tagging, strict vs partial F1, data splits |
| 1 | [Rules and toolkits](docs/01_rules_and_toolkits.md) | `L1_rules.ipynb` | dictionaries and regex; scispaCy, HunFlair2, Presidio |
| 2 | [CRF](docs/02_crf.md) | `L2_crf.ipynb` | handcrafted features + structured prediction |
| 3 | [BiLSTM-CRF](docs/03_bilstm_crf.md) | `L3_bilstm.ipynb` | learned features; embedding ablation |
| 4 | [Transformers](docs/04_transformers.md) | `L4_transformers.ipynb` | domain pre-training, LoRA/QLoRA, multi-head |
| 5 | [GLiNER and LLMs](docs/05_gliner_and_llms.md) | `L5_gliner_llm.ipynb` | open-vocabulary and generative NER |
| 6 | [Research experiments](docs/06_research_experiments.md) | `L6_research.ipynb` | data efficiency, synthetic data, transfer, robustness, calibration |
| + | [Clinical context](docs/07_clinical_context.md) | `context_layer.ipynb` | negation, linking, relations, de-identification |

Annotation guidelines for the gold set: [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md).

## Data and licences

MACCROBAT2020 (CC BY 4.0), BC5CDR and NCBI-disease (public research corpora, via BigBio), template synthetic notes
and the gold notes (written for this project, no real patients). UMLS-MeSH aliases come from the scispaCy KB release.
No real patient data is used anywhere.

## Limitations

Not a medical device. Trained on case reports, abstracts and synthetic notes, not hospital EHR notes; BC5CDR
"Chemical" is broader than "Medication"; PATIENT labels come only from synthetic notes; the gold set is small
(150 notes). The reported gold-set agreement (token kappa 0.996) is **AI-vs-author**, not human IAA, and is
inflated — see [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md). See [the report](report/report.md)
Section 10 and the [model cards](report/model_cards/).

## Deliverables

* Report: [`report/report.md`](report/report.md) - literature and related-repo review, methods, results, ethics
* Slides: [`report/slides.pptx`](report/slides.pptx)
* Model cards: [`report/model_cards/`](report/model_cards/)
