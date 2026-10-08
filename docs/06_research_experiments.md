# 06 - Level 6 (research): what actually drives clinical NER performance?

> Notebook: `notebooks/L6_research.ipynb`. Code: `src/research/`, `kaggle/train_peft_research.py`.
> Figures: `results/figures/`.

Levels 1-5 ask *which model is best*. Level 6 asks *why*, and *how much data / which data / how reliable*.
Every number is strict entity-level F1 unless stated otherwise.

## 1. Data efficiency

How does F1 grow with training data? (MACCROBAT test; `data_efficiency.png`)

| Training data | CRF | BiLSTM-CRF | PubMedBERT full FT | PubMedBERT LoRA | PubMedBERT QLoRA | GLiNER-BioMed |
|---|---|---|---|---|---|---|
| 0 sentences | - | - | - | - | - | 0.349 (zero-shot) |
| 10 / 50 / 100 sentences | - | - | - | - | - | 0.393 / 0.447 / 0.478 |
| 1% (113) | 0.211 | 0.263 | 0.184 | - | - | - |
| 10% (1,134) | 0.326 | 0.416 | 0.544 | 0.488 | 0.551 | - |
| 50% (5,670) | 0.467 | 0.528 | 0.630 | 0.593 | 0.595 | - |
| 100% (11,340) | 0.470 | 0.562 | 0.651 | 0.615 | 0.638 | - |

* With ~100 labelled sentences, **GLiNER (0.478) beats a fully fine-tuned PubMedBERT (0.184) and a CRF
  (0.211) by a wide margin** - open-vocabulary pre-training is the right tool for the low-data regime.
* Between 1k and 11k sentences the fine-tuned encoder overtakes everything and keeps improving; the CRF
  plateaus at 50%.
* On the gold notes the zero-shot GLiNER (0.893) is already as good as a supervised transformer trained on
  1k sentences.

## 2. Synthetic-to-real mix

Fixed budget of 4,000 training sentences, varying the synthetic share (`synthetic_mix.png`):

| % synthetic | 0 | 20 | 40 | 60 | 80 | 100 |
|---|---|---|---|---|---|---|
| MACCROBAT | **0.634** | 0.620 | 0.606 | 0.600 | 0.599 | 0.299 |
| BC5CDR | **0.863** | 0.853 | 0.851 | 0.852 | 0.819 | 0.570 |
| Gold | 0.627 | 0.915 | 0.918 | **0.926** | 0.910 | 0.928 |
| Synthetic | 0.710 | 0.965 | 0.977 | 0.976 | 0.979 | 0.965 |

* **Just 20% synthetic** lifts the clinical-style gold notes from 0.63 to 0.92 (it is the only source of
  PATIENT labels and clinical phrasing) at a cost of ~1.4 points on real corpora.
* 20-60% is the sweet spot, matching the 2026 *Genomics & Informatics* finding; 100% synthetic collapses on
  real text (0.30 on MACCROBAT): templates do not teach real clinical language.

**LLM-generated silver notes** (848 sentences from Qwen2.5-7B, dual-encoder filtered): adding them to the
usual real+template mix raises PubMedBERT to 0.663 / 0.881 / 0.716 / 0.942 (MACCROBAT / BC5CDR / NCBI /
gold) vs 0.651 / 0.879 / 0.700 / 0.923 without them. Using LLM notes *instead of* templates keeps real
corpora similar but drops gold to 0.857 - keep templates and add LLM silver.

## 3. Cross-corpus transfer

Train on one corpus, test on all (`cross_corpus.png`):

| Train \ Test | MACCROBAT | BC5CDR | NCBI | Synthetic | Gold |
|---|---|---|---|---|---|
| MACCROBAT only | **0.679** | 0.594 | 0.503 | 0.790 | 0.680 |
| BC5CDR only | 0.312 | **0.888** | 0.692 | 0.541 | 0.461 |
| Synthetic only | 0.312 | 0.583 | 0.356 | **0.970** | 0.925 |
| All, single head | 0.651 | 0.879 | 0.700 | 0.965 | 0.923 |
| All, multi-head (routed) | 0.634 | 0.862 | 0.702 | 0.981 | 0.924 |

* **Abstracts do not transfer to clinical text** (BC5CDR -> MACCROBAT: 0.31), even though both are
  "biomedical". Clinical case reports transfer better to abstracts (0.59) than the reverse.
* Mixing everything gives the best *average*, but the in-domain specialist still wins on its own corpus
  (MACCROBAT-only 0.679 vs mixed 0.651): label-definition conflicts between corpora cost a few points.

## 4. Robustness (`robustness.png`, `results/robustness.json`)

| Model | Clean | lowercase | UPPERCASE | 15% typos | no punctuation |
|---|---|---|---|---|---|
| Rules + dict | 0.389 | 0.389 | 0.389 | 0.363 | 0.394 |
| CRF | 0.470 | 0.463 | 0.328 | 0.438 | 0.427 |
| BiLSTM-CRF (PubMed w2v) | 0.562 | 0.555 | 0.300 | 0.462 | 0.492 |
| PubMedBERT (uncased) | **0.651** | **0.651** | **0.651** | **0.614** | **0.611** |
| BioBERT | 0.634 | 0.634 | 0.634 | 0.576 | 0.571 |
| BioClinical ModernBERT (cased) | 0.627 | 0.604 | 0.311 | 0.590 | 0.551 |
| BERT-base (cased) | 0.589 | 0.574 | **0.000** | 0.549 | 0.539 |
| GLiNER 100-shot | 0.478 | 0.472 | 0.363 | 0.436 | 0.434 |

(MACCROBAT test.) Casing is the biggest hidden risk: cased models trained on normally-cased text fail
completely on ALL-CAPS exports, while uncased models are immune (BioBERT's released tokenizer also lowercases).
Typos and missing punctuation cost transformers 3-6 points.

## 5. Ensembling (`src/research/ensemble.py`)

Span-level voting over saved predictions (k = minimum votes):

| Ensemble | MACCROBAT | BC5CDR | NCBI | Gold |
|---|---|---|---|---|
| Best single (PubMedBERT, mean of 3 seeds) | 0.656 | 0.879 | 0.702 | 0.922 |
| PubMedBERT 3 seeds, 2/3 | **0.674** | 0.886 | **0.717** | 0.926 |
| 4 encoders, 2/4 | 0.672 | 0.882 | 0.691 | 0.932 |
| Diverse 5 (PubMedBERT, ModernBERT, BioBERT, GLiNER, CRF), 3/5 | 0.670 | **0.893** | 0.690 | **0.939** |

Majority voting adds 1.5-2 points; union (k = 1) raises recall but loses precision; unanimity (k = n) is
too strict. Seed ensembles are the cheapest win.

## 6. Calibration and selective prediction (`calibration.png`)

Entity-level ECE before / after temperature scaling (T fitted on dev):

| Model | T | MACCROBAT ECE raw -> scaled | Gold | BC5CDR | Precision of top 80% (MACCROBAT) |
|---|---|---|---|---|---|
| PubMedBERT | 1.2 | 0.154 -> 0.114 | 0.046 -> 0.027 | 0.072 -> 0.050 | 0.722 |
| BioClinical ModernBERT | 1.7 | 0.238 -> 0.137 | 0.061 -> 0.035 | 0.104 -> 0.058 | 0.686 |
| BERT-base | 1.2 | 0.194 -> 0.151 | 0.084 -> 0.061 | 0.096 -> 0.070 | 0.668 |

All models are **over-confident**, most of all on out-of-domain clinical text. A single temperature removes
25-45% of the calibration error without changing predictions. Keeping only the 80% most confident entities
raises precision, which supports a "flag low-confidence spans for human review" workflow.

## 7. Statistics

* Three seeds for every Level-4 backbone; mean ± std in the main table.
* Bootstrap 95% CIs on every metric file (`f1_ci95`). Example: PubMedBERT on gold 0.923 [0.896, 0.947]
  vs BioBERT 0.900 - overlapping intervals, so on the 150-note gold set the two are not clearly different,
  while on MACCROBAT/NCBI the gap exceeds seed noise.

## Exercises

1. Re-run the synthetic-mix experiment with LLM-generated notes instead of templates
   (`src/data/generate_llm_synthetic.py`). Does the real-corpus cost disappear?
2. Fit temperature per entity type. Does DOSAGE need a different T than SYMPTOM?
3. Build a selective-prediction curve (precision vs coverage) and choose the threshold that gives 90%
   precision on dev. What recall do you keep on test?

## Further reading

Guo et al. (2017) *On calibration of modern neural networks*; Dietterich (2000) *Ensemble methods*;
Efron & Tibshirani (1993) *An introduction to the bootstrap*; Genomics & Informatics (2026) on synthetic-to-real
drift; Ribeiro et al. (2020) *CheckList* for behavioural robustness testing.
