# Named Entity Recognition for Healthcare: From Rules to Large Language Models

**Project report** - extraction of DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT entities from clinical text,
climbing six levels of methods and adding a clinical-context layer.

All numbers in this report are produced by the code in this repository and can be regenerated with
`python -m src.research.compare` (tables and figures) and `python -m src.evaluate score-dir` (metrics).
Strict entity-level F1 (seqeval, exact span and type) is the headline metric unless stated otherwise.

---

## Abstract

Clinical text hides the facts that matter - what the patient has, which drug at which dose, which symptoms - inside
free text. We build and compare a full ladder of named-entity-recognition (NER) methods for five clinical entity
types on one unified schema across real clinical case reports (MACCROBAT2020), biomedical abstracts (BC5CDR,
NCBI-disease), template-generated synthetic notes and a 150-note hand-annotated gold set. The ladder runs from
regular expressions and dictionaries, through a CRF and a BiLSTM-CRF, to fine-tuned biomedical transformers
(full fine-tuning, LoRA, QLoRA, multi-head training), open-vocabulary GLiNER-BioMed and a QLoRA-tuned 7B LLM.
A fine-tuned PubMedBERT is the best single model (0.656 strict F1 on real case reports, 0.879 on BC5CDR, 0.922 on
the gold notes; mean of 3 seeds), and a 3-seed majority-vote ensemble adds about 2 points. Below roughly 100
labelled sentences, GLiNER-BioMed wins by a wide margin. Five research studies show that abstracts barely
transfer to clinical text (0.31 F1), that 20% synthetic data is enough to teach clinical phrasing and patient
names, that cased models collapse on ALL-CAPS text, and that all models are over-confident out of domain. A
clinical context layer adds negation / family / hypothetical status (a learned classifier beats medspaCy ConText
rules on real text, 0.78 vs 0.70 negation F1), UMLS linking, medication-dosage relations (0.92 F1) and
de-identification (100% name recall on gold notes with no clinical over-masking). Everything is served through a
Streamlit app and a FastAPI endpoint.

---

## 1. Introduction and motivation

Electronic health records, discharge summaries and case reports are mostly unstructured. Turning *"Pt denies
chest pain; started on amlodipine 5 mg for HTN"* into structured facts - SYMPTOM *chest pain* (negated),
MEDICATION *amlodipine* with DOSAGE *5 mg*, DISEASE *HTN* (hypertension, UMLS C0020538) - powers cohort
selection, pharmacovigilance, clinical decision support, billing and de-identification.

Clinical NER is hard for reasons that generic NER is not:

* **Vocabulary**: abbreviations (*HTN, DM2, SOB*), brand vs generic names (*Glycomet* = metformin), misspellings.
* **Ambiguous boundaries and types**: is *hypertension* a disease or a sign? is *nerve injury* or *injury* the span?
* **Context changes meaning**: *"no evidence of pneumonia"*, *"mother had breast cancer"*, *"rule out meningitis"*.
* **Data scarcity and privacy**: real notes cannot be shared; public corpora are small and use different schemas.
* **Distribution shift**: models trained on abstracts or one hospital degrade on another source.

**Goals.** (1) Build every major family of NER methods on the same data and evaluation so that they can be
compared fairly; (2) explain each level from basic to expert (the `docs/` learning track and `notebooks/`);
(3) go beyond leaderboard numbers with research studies on data efficiency, synthetic data, transfer,
robustness and calibration; (4) ship a usable system with clinical context, linking and de-identification.

**Contributions.**
1. One unified clinical schema across five sources, with per-source scoring restricted to the types each source
   annotates (so a corpus without SYMPTOM labels does not penalise SYMPTOM predictions).
2. A six-level method ladder evaluated identically: strict and partial F1, per type, seen vs unseen mentions,
   bootstrap 95% confidence intervals, 3 seeds, speed and size.
3. A 150-note gold set (100 core + 50 deliberately hard notes) with annotation guidelines and agreement analysis.
4. Five research studies (data efficiency, synthetic-to-real mix, cross-corpus transfer, robustness,
   calibration) plus ensembling and an LLM-generated synthetic-data experiment.
5. A clinical context layer with learned and rule-based components, evaluated on real annotations.
6. A deployable app and REST API, model cards, notebooks and tests.

---

## 2. Literature review (following the six levels)

**Level 1 - rules and dictionaries.** Early clinical NLP systems such as MedLEE (Friedman et al., 1994), MetaMap
(Aronson, 2001) and cTAKES (Savova et al., 2010) matched text against curated vocabularies (UMLS) with
hand-written rules. NegEx (Chapman et al., 2001) and ConText (Harkema et al., 2009) added trigger-based negation,
experiencer and temporality. Rules are transparent and need no labels, but recall is bounded by the lexicon.
Off-the-shelf toolkits now package trained models: scispaCy (Neumann et al., 2019), HunFlair/HunFlair2
(Weber et al., 2021; Sänger et al., 2024), and Microsoft Presidio for PII.

**Level 2 - feature-based sequence labelling.** Conditional random fields (Lafferty et al., 2001) model the
whole tag sequence with handcrafted features (word shape, affixes, gazetteers). CRFs dominated the i2b2 2010
concept-extraction challenge (Uzuner et al., 2011) and remain strong, fast baselines.

**Level 3 - neural sequence labelling.** Huang et al. (2015) and Lample et al. (2016) combined a BiLSTM encoder
with a CRF output layer; Ma & Hovy (2016) added character CNNs to handle rare words. Pre-trained word embeddings
(word2vec, GloVe, fastText; and domain-specific PubMed embeddings, Chiu et al., 2016) became key.

**Level 4 - pre-trained transformers.** BERT (Devlin et al., 2019) made fine-tuning a single pre-trained encoder
the default. Domain pre-training matters: BioBERT (Lee et al., 2020) continued BERT on PubMed; PubMedBERT
(Gu et al., 2021) trained from scratch on PubMed with an in-domain vocabulary and set the BLURB benchmark;
ClinicalBERT (Alsentzer et al., 2019) used MIMIC notes; BioClinical ModernBERT (Sounack et al., 2025,
arXiv:2506.10896) brings ModernBERT's long context and efficiency to biomedical and clinical text.
Parameter-efficient fine-tuning - LoRA (Hu et al., 2022) and QLoRA (Dettmers et al., 2023) - trains <1% of
the parameters. Multi-corpus training with dataset-specific heads addresses conflicting label definitions
(Crichton et al., 2017; Wang et al., 2019).

**Level 5 - open-vocabulary NER and LLMs.** GLiNER (Zaratiana et al., 2024) matches span representations
against label-name embeddings, so new entity types can be requested at inference; GLiNER-BioMed
(Yazdani et al., *Bioinformatics* 2026) distils biomedical knowledge into GLiNER and reports state-of-the-art
zero-shot biomedical NER. Generative LLMs can do NER by prompting (Wang et al., GPT-NER, 2023), instruction
tuning (UniversalNER, Zhou et al., ICLR 2024) or QLoRA tuning; NERLlama3.1 (J. Biomed. Inform. 2025) combined
QLoRA-tuned Llama 3.1 8B with self-consistency for clinical NER. Recent analyses warn that LLMs struggle with
exact token-level boundaries in clinical NER (*LLMs Struggle in Token-Level Clinical NER*, 2025) and that unified
LLM-based BioNER still trails supervised encoders on several corpora (arXiv:2510.08902).

**Level 6 - research themes.** Synthetic clinical data is attractive for privacy, but recent work shows
synthetic-to-real drift in PHI de-identification (*Genomics & Informatics*, 2026) and that data-constrained
synthesis needs care (*ACL 2025*). Calibration (Guo et al., 2017), behavioural robustness testing (CheckList,
Ribeiro et al., 2020) and ensembling (Dietterich, 2000) are standard tools for reliability.

**Clinical context, linking and de-identification.** medspaCy (Eyre et al., 2021) implements ConText in spaCy;
MedCAT (Kraljevic et al., 2021) adds UMLS/SNOMED linking with learned meta-annotations (negation, experiencer);
BERN2 (Sung et al., 2022) combines biomedical NER and normalisation; abbreviation detection follows Schwartz &
Hearst (2003); transformer de-identification models such as `obi/deid_roberta_i2b2` are trained on the i2b2 2014
corpus (Stubbs & Uzuner, 2015).

---

## 3. Related open-source systems

| System | What it does | Entity types | Context / linking | What this project adds |
|---|---|---|---|---|
| scispaCy (`allenai/scispacy`) | spaCy models for biomedical text; UMLS/MeSH linker; abbreviation detector | Chemical, Disease (bc5cdr model) | Linker, abbreviations | Clinical types (SYMPTOM, DOSAGE, PATIENT); we reuse its abbreviation detector and KB |
| medspaCy (`medspacy/medspacy`) | Clinical spaCy pipeline: ConText, sectioning, rule-based NER | User-defined | Negation, family, hypothetical | Learned assertion classifier that beats ConText on real text; evaluation on MACCROBAT polarity labels |
| MedCAT (`CogStack/MedCAT`) | Concept annotation and linking to UMLS/SNOMED, meta-annotations | Concepts | Linking + learned meta-annotations | Lightweight TF-IDF linker over UMLS-MeSH with type filtering; open evaluation |
| BERN2 (`dmis-lab/BERN2`) | Biomedical NER + normalisation server | 9 biomedical types | Normalisation | Clinical-note focus, dosage relations, de-identification |
| HunFlair2 (`flairNLP/flair`) | Flair taggers trained on 30+ corpora | Chemical, Disease, Gene, Species, Cell line | Normalisation (separate) | Head-to-head clinical evaluation |
| Presidio (`microsoft/presidio`) | PII detection and anonymisation | Names, phones, IDs, ... | - | Measured over-masking of clinical terms; combined with a de-id transformer + our NER |
| GLiNER / GLiNER-BioMed (`urchade/GLiNER`, `ds4dh/GLiNER-biomed`) | Open-vocabulary span NER | Any label text | - | Zero-/few-shot curve vs supervised models on clinical text |
| UniversalNER (`universal-ner/universal-ner`) | Instruction-tuned LLM for open NER | Any | - | QLoRA LLM baseline with self-consistency on our schema |

GitHub student projects we reviewed (e.g. `aevnum/medical-named-entity-recognition`, `VanshikaGurbani/Multi-BIONER`,
`oguzhantanrikulu/biomedical-abbreviation-ner`, `AselaSathsara/NLP-pipeline-for-the-disease-entity-recognition-task-`,
`ChigurupatiVenkatSaiKiran/Efficient-Reproducible-Biomedical-NER-...`) typically fine-tune one BERT variant on one
corpus and report a single F1. This project differs in using several sources under one schema, scoring per source,
comparing six method families with seeds and confidence intervals, and adding context, linking, de-identification
and deployment.

---

## 4. Data

### 4.1 Sources and the unified schema

| Source | Type of text | Licence | Original labels -> our schema | Role |
|---|---|---|---|---|
| MACCROBAT2020 (Caufield et al., 2019) | 200 real clinical case reports | CC BY 4.0 | Disease_disorder -> DISEASE, Sign_symptom -> SYMPTOM, Medication -> MEDICATION, Dosage -> DOSAGE; POLARITY -> negation | Main clinical source; train/dev/test split **by document** (30 test reports) |
| BC5CDR (Li et al., 2016) | 1,500 PubMed abstracts | public | Chemical -> MEDICATION, Disease -> DISEASE | Train/dev/test |
| NCBI-disease (Doğan et al., 2014) | 793 PubMed abstracts | public | Disease -> DISEASE | **Test only** (out-of-distribution disease test) |
| Template synthetic notes | 3,000 clinical-style notes (Faker names, drug/dose/disease/symptom lexicons) | ours | all five types + context | Only source of PATIENT labels; train/dev/test |
| Gold notes | 150 hand-written clinical notes (100 core + 50 hard) | ours | all five types + negated / family / hypothetical + dose-drug links | **Test only** |

The hard gold subset deliberately contains out-of-lexicon diseases, brand names (*Glycomet, Creon*), typos,
lower-case text and Indian, Western and other names.

### 4.2 Dataset audit (`results/dataset_audit.json`, `figures/label_distribution.png`, `figures/mention_overlap.png`)

| Test set | Mentions | Seen in training (mentions) | Notes |
|---|---|---|---|
| MACCROBAT | 955 | 52.7% | DOSAGE only 18% seen - dosages are mostly novel strings |
| BC5CDR | 9,809 | 65.3% | many repeated chemical names |
| NCBI | 960 | 15.8% | almost entirely unseen diseases - a true generalisation test |
| Synthetic | 1,609 | 76.8% | templates reuse lexicons |
| Gold | 448 entities | - | written independently of the lexicons |

Because seen/unseen ratios differ so much between test sets, we report recall separately for seen and unseen
mentions; unseen recall is the honest measure of generalisation.

### 4.3 Gold set and inter-annotator agreement

60 notes (40 core + 20 hard) were doubly annotated. Annotator A is the guideline author; annotator B is an
independent AI annotator working blind from `docs/annotation_guidelines.md`. Agreement
(`results/iaa.json`): token kappa **0.996**, entity F1 **0.997**, context kappa on matched entities
**0.896**. **This is AI-vs-author agreement, not human IAA**, and is inflated (short notes, same author as
the guidelines, similar model). A human second annotation via Label Studio is future work. Guideline
ambiguities B reported (locations on symptoms, severity words, negated/planned drugs, *likely X*,
*erythema nodosum*, dosage context inheritance, *two tablets*) and the proposed rules are listed in
`docs/annotation_guidelines.md`.

### 4.4 LLM-generated synthetic notes

Qwen2.5-7B-Instruct wrote 400 free-text clinical notes (`llm_notes_raw.jsonl`). Dual-encoder filtering
(PubMedBERT + BioClinical ModernBERT agreement, token confidence >= 0.9, patient-name repair) kept
**848** sentences (`kaggle/extra_data/llm_synthetic.jsonl`; `results/llm_synthetic_stats.json`):
2,701 candidate sentences -> 2,027 agreed -> 1,756 confident; entity counts PATIENT 285, SYMPTOM 626,
DISEASE 447, MEDICATION 260, DOSAGE 229.

---

## 5. Methods

All models share `src/tagging.py` (tokenisation, BIO conversion) and `src/evaluate.py` (scoring). Neural models are
trained on a Kaggle T4 x2 GPU; seeds 13, 21 and 42.

| Level | Method | Key settings |
|---|---|---|
| 1 | Regex + dictionary (spaCy EntityRuler); + training-set dictionary; scispaCy `en_ner_bc5cdr_md`; HunFlair2; toolkit combo; Presidio (PATIENT) | No training (dictionary variant reads training mentions) |
| 2 | CRF (sklearn-crfsuite) | Shape, affix, suffix-class and lexicon features in a +/-2 window; L-BFGS, c1 = c2 = 0.05 |
| 3 | BiLSTM-CRF + char-CNN | 100-d word embeddings (random / word2vec / fastText / GloVe / PubMed word2vec), 50 char filters, BiLSTM 2x100, CRF; Adam 1e-3, 15 epochs |
| 4 | BERT-base, BioBERT, PubMedBERT, BioClinical ModernBERT | Token classification on first sub-word, 3 epochs, lr 3e-5 (5e-5 ModernBERT), batch 32, fp16, best dev epoch |
| 4 | LoRA / QLoRA (PubMedBERT) | Ranks 4/8/16 on attention projections; QLoRA with 4-bit NF4 base |
| 4 | Multi-head | Shared PubMedBERT, one classification head per corpus; merged or routed decoding |
| 5 | GLiNER-BioMed (base, bi-base, large) | Zero-shot with label prompts *disease, drug, dosage, symptom, patient name*; few-shot fine-tuning on 10/50/100 sentences |
| 5 | Qwen2.5-7B-Instruct | Zero-shot and 5-shot JSON prompting; QLoRA tuning (r16, 3,000 sentences); self-consistency (5 samples, majority vote) |
| 6 | Ensembles, calibration, robustness, data studies | See Section 7 |

**Context layer** (`src/context/`): NegEx window baseline, medspaCy ConText with 25 extra rules, and a learned
logistic-regression assertion classifier; Schwartz-Hearst abbreviation detection plus a clinical abbreviation
dictionary; a character 3-gram TF-IDF linker over the UMLS concepts that have a MeSH entry (457k concepts),
filtered by semantic type; medication-dosage linking by rules and by gradient-boosted trees; de-identification by
Presidio, `obi/deid_roberta_i2b2`, our NER, and combinations. `structured_output.analyze()` turns a note into JSON.

---

## 6. Results

### 6.1 Main comparison (`results/main_table.md`)

Full table: [`results/main_table.md`](../results/main_table.md). Headline rows (strict F1):

| Model | MACCROBAT | BC5CDR | NCBI | Gold | Params | Sent/s |
|---|---|---|---|---|---|---|
| L1 Rules + dictionary | 0.389 | 0.628 | 0.177 | 0.856 | - | 3,276 |
| L1 HunFlair2 | 0.310 | 0.875* | 0.949* | 0.469 | - | 67 |
| L2 CRF | 0.470 | 0.790 | 0.417 | 0.855 | 0.1M | 4,428 |
| L3 BiLSTM-CRF (PubMed w2v) | 0.559 ± 0.009 | 0.823 ± 0.004 | 0.439 ± 0.025 | 0.838 ± 0.031 | 9.6M | 659 |
| L4 PubMedBERT (full FT) | **0.656 ± 0.006** | 0.879 ± 0.001 | 0.702 ± 0.003 | 0.922 ± 0.006 | 109M | 742 |
| L4 PubMedBERT LoRA r8 | 0.615 | 0.857 | 0.700 | 0.920 | 0.30M trainable | 644 |
| L4 PubMedBERT QLoRA r8 | 0.638 | 0.863 | 0.699 | 0.934 | 0.30M trainable | 547 |
| L5 GLiNER-BioMed-bi zero-shot | 0.423 | 0.675 | 0.666 | 0.930 | 242M | 132 |
| L6 Ensemble (PubMedBERT 3 seeds, 2/3) | **0.674** | 0.886 | 0.717 | 0.926 | - | - |

\* BC5CDR and NCBI-disease are among HunFlair2's training corpora, so these two scores are most likely not
held-out; they are excluded from comparisons. Best held-out NCBI score: the PubMedBERT ensemble (0.717).

Key observations:

* **Each level helps on real clinical text**: rules 0.39 -> CRF 0.47 -> BiLSTM-CRF 0.56 -> PubMedBERT 0.66
  on MACCROBAT; the ensemble reaches 0.67.
* **Domain pre-training matters**: PubMedBERT beats BERT-base by 6.8 points on MACCROBAT and 12.7 on NCBI,
  well beyond seed noise (std <= 0.016). BioClinical ModernBERT, despite clinical pre-training, trails PubMedBERT
  on these corpora.
* **QLoRA r8 keeps 97-99% of full fine-tuning** while training 0.30M parameters with 1.7 GB peak GPU memory, and
  is even slightly better on the gold notes (0.934 vs 0.922).
* **Multi-head training needs routing**: merging heads by confidence collapses MACCROBAT to 0.317 (BC5CDR's head
  confidently labels symptoms as O); routing each source to its own head recovers 0.634 and gives the best
  synthetic score (0.981).
* **Toolkits are corpus-bound**: scispaCy reaches 0.84 on BC5CDR, its own training corpus, but 0.28 on case reports;
  HunFlair2 likewise scores 0.88 / 0.95 on BC5CDR / NCBI (both in its training data) but 0.31 on case reports and
  0.47 on the gold notes.
* **GLiNER is the best zero-shot model**: the bi-encoder reaches 0.930 on the gold notes and 0.904 on the hard
  subset without any training - better than every supervised model on the hard subset - but only 0.42 on
  MACCROBAT, whose annotation conventions differ from the label-name semantics.
* **LLMs** (200-sentence subsets; see `results/llm_subset_table.md`): Qwen2.5-7B zero-shot is weak on real
  corpora (MACCROBAT 0.334); 5-shot lifts gold to 0.905; QLoRA reaches 0.642 / 0.766 / 0.608 / 0.943
  (MACCROBAT / BC5CDR / NCBI / gold) vs PubMedBERT 0.686 / 0.879 / 0.739 / 0.923 on the same sentences.
  Self-consistency (SC5) helps NCBI and gold slightly. Encoders remain the better accuracy-cost trade-off.

### 6.2 Speed vs accuracy (`figures/speed_accuracy.png`)

Rules (3-11k sent/s) and the CRF (4.4k sent/s, CPU) are 6-30x faster than transformers (345-742 sent/s on a T4);
GLiNER is 3-5x slower again (44-149 sent/s) because it scores every candidate span; the 7B LLM is orders of
magnitude slower (~0.3-0.9 sent/s; ~1,000x slower than PubMedBERT). PubMedBERT gives the best accuracy per unit of compute.

### 6.3 Per-type and seen/unseen (`figures/per_type.png`, `figures/seen_unseen.png`)

DOSAGE and MEDICATION are the easiest types on clean text (regular surface forms); SYMPTOM is the hardest on
MACCROBAT (long, vague spans such as *"nerve involvement"*) and is often confused with DISEASE. Unseen-mention
recall separates the levels most clearly: PubMedBERT keeps 0.51 unseen recall on MACCROBAT and 0.62 on NCBI,
whereas dictionaries find almost no unseen mentions by construction.

---

## 7. Research studies (Level 6)

Full details are in `docs/06_research_experiments.md`.

### 7.1 Data efficiency (`figures/data_efficiency.png`)

| Training data (MACCROBAT test) | CRF | BiLSTM-CRF | PubMedBERT full FT | PubMedBERT LoRA | PubMedBERT QLoRA | GLiNER-BioMed |
|---|---|---|---|---|---|---|
| 0 sentences | - | - | - | - | - | 0.349 |
| 10 / 50 / 100 sentences | - | - | - | - | - | 0.393 / 0.447 / 0.478 |
| 1% (113 sentences) | 0.211 | 0.263 | 0.184 | - | - | - |
| 10% (1,134) | 0.326 | 0.416 | 0.544 | 0.488 | 0.551 | - |
| 50% (5,670) | 0.467 | 0.528 | 0.630 | 0.593 | 0.595 | - |
| 100% (11,340) | 0.470 | 0.562 | 0.651 | 0.615 | 0.638 | - |

With about 100 labelled sentences GLiNER more than doubles a fine-tuned transformer; from about 1,000 sentences
the supervised encoder wins and keeps improving, while the CRF plateaus at 50% of the data.

### 7.2 Synthetic-to-real mix (`figures/synthetic_mix.png`)

With a fixed budget of 4,000 sentences, 20% template-synthetic data lifts the gold notes from 0.627 to 0.915 for a
1.4-point cost on MACCROBAT; 100% synthetic collapses on real text (0.299). 20-60% synthetic is the sweet spot.

Adding the 848 LLM-silver sentences on top of the usual real+template mix lifts PubMedBERT from
0.651 / 0.879 / 0.700 / 0.923 to **0.663 / 0.881 / 0.716 / 0.942** (MACCROBAT / BC5CDR / NCBI / gold) -
a clear gold-notes gain with a small real-corpus lift. Replacing template notes with LLM notes alone
(no templates) keeps real-corpus F1 similar (0.656 / 0.876 / 0.705) but drops gold to 0.857 and
synthetic to 0.891: templates remain useful for PATIENT coverage and clinical phrasing, while LLM
notes are best as an *additive* silver source.

### 7.3 Cross-corpus transfer (`figures/cross_corpus.png`)

Training on BC5CDR abstracts alone gives only 0.312 on MACCROBAT case reports; MACCROBAT alone gives 0.594 on
BC5CDR. The in-domain specialist (MACCROBAT-only, 0.679) beats the all-data model on its own corpus (0.651),
which shows the cost of conflicting label definitions - and motivates multi-head training.

### 7.4 Robustness (`figures/robustness.png`)

| Model (MACCROBAT) | Clean | lowercase | UPPERCASE | 15% typos | no punctuation |
|---|---|---|---|---|---|
| Rules + dict | 0.389 | 0.389 | 0.389 | 0.363 | 0.394 |
| CRF | 0.470 | 0.463 | 0.328 | 0.438 | 0.427 |
| BiLSTM-CRF (PubMed w2v) | 0.562 | 0.555 | 0.300 | 0.462 | 0.492 |
| PubMedBERT (uncased) | **0.651** | **0.651** | **0.651** | **0.614** | **0.611** |
| BioBERT | 0.634 | 0.634 | 0.634 | 0.576 | 0.571 |
| BioClinical ModernBERT (cased) | 0.627 | 0.604 | 0.311 | 0.590 | 0.551 |
| BERT-base (cased) | 0.589 | 0.574 | **0.000** | 0.549 | 0.539 |
| GLiNER 100-shot | 0.478 | 0.472 | 0.363 | 0.436 | 0.434 |

Casing is the biggest hidden risk: cased models trained on normally-cased text collapse on ALL-CAPS exports
(BERT-base 0.589 -> 0.000), while uncased PubMedBERT is unaffected. Typos and missing punctuation cost 3-6 points.

### 7.5 Ensembling

Span-level majority voting over 3 PubMedBERT seeds raises MACCROBAT from 0.656 to 0.674 and NCBI from 0.702 to
0.717; a diverse 5-model ensemble (PubMedBERT, ModernBERT, BioBERT, GLiNER, CRF; 3 of 5 votes) gives the best
BC5CDR (0.893) and gold (0.939) scores.

### 7.6 Calibration and selective prediction (`figures/calibration.png`)

All models are over-confident, most of all out of domain. Temperature scaling (PubMedBERT T = 1.2, ModernBERT
T = 1.7) cuts entity-level expected calibration error by 25-45% (PubMedBERT on MACCROBAT 0.154 -> 0.114) without
changing predictions. Keeping the 80% most confident entities raises precision to 0.72, supporting a
"flag low-confidence spans for review" workflow.

---

## 8. Clinical context layer (`docs/07_clinical_context.md`)

| Component | Test | Result |
|---|---|---|
| Assertion (negation) | MACCROBAT POLARITY labels (real, test documents) | ConText+ 0.70, **learned LR 0.78** negation F1 |
| Assertion (all statuses) | gold notes | ConText+ macro-F1 0.98, learned 0.97 |
| Medication-dosage relations | MACCROBAT links | rules 0.89, **gradient boosting 0.92** F1; gold 1.00 |
| UMLS linking | lexicon names -> UMLS-MeSH | exact top-1 alias 96.8% (diseases), 98.0% (drugs) |
| De-identification (names) | gold / synthetic | **obi + our NER: recall 1.00 / 0.995**, 0 clinical terms masked; Presidio over-masks ~4% of clinical entities |

Rules are near-perfect on the clean, short gold notes but lose 8 points of negation F1 on real case reports, where
a small learned model trained on MACCROBAT polarity labels generalises better. The structured-output pipeline
returns entities with assertion status, abbreviation expansion and UMLS concept, a medication list with dose,
frequency and route, and a de-identified note.

---

## 9. Error analysis (`results/error_analysis.md`)

For PubMedBERT on MACCROBAT (494 errors vs 609 correct entities):

* **Missed entities (38%)**: vague or procedural mentions (*general anaesthesia* as MEDICATION,
  *nerve involvement* as SYMPTOM) that annotators labelled inconsistently.
* **False positives (28%)**: often plausible but un-annotated mentions (*achalasia* in a device description),
  i.e. partly annotation incompleteness.
* **Boundaries (16%)**: dosages split at sub-word symbols (*0.5 μg / kg* predicted as *μg / kg*) and modifiers
  (*nerve injury* vs *injury*). Partial F1 (0.731) is 8 points above strict F1, so most of these are near-misses.
* **Type confusion (14%)**: almost entirely SYMPTOM <-> DISEASE (87 of 87 confusions), which is also where
  annotation guidelines disagree between corpora.

On the gold notes the dominant error is boundaries (58% of 40 errors: *DM* vs *DM 2*, *swelling* vs
*leg swelling*), followed by brand names and unusual dosage formats (*Glycomet 500*, *Creon*).

---

## 10. Limitations and ethics

* **Synthetic and abstract data bias.** PATIENT labels come only from template notes with Faker names, so name
  coverage reflects Faker's locales; BC5CDR's abstracts differ from clinical notes, as the transfer study shows.
* **Chemical vs Medication mismatch.** BC5CDR "Chemical" includes toxins and illicit substances; mapping it to
  MEDICATION teaches the model to tag e.g. *cocaine* as a medication. We score per source to keep this visible.
* **Small gold set.** 150 notes give wide confidence intervals (about +/-2.5 F1); differences of 1-2 points on gold
  are not significant. The reported "IAA" is AI-vs-author agreement (token kappa 0.996), not human IAA, so it
  does not validate the gold labels the way a second human annotator would.
* **No real EHR notes.** MIMIC and i2b2 require data-use agreements we did not have; results on real hospital notes
  will be lower.
* **Privacy.** No real patient data is used. The de-identification component is a research prototype: no automatic
  method guarantees removal of all PHI.
* **Clinical safety.** This is not a medical device. Missed negations or wrong doses could cause harm if outputs were
  used without review; calibrated confidence and selective prediction are provided to support human-in-the-loop use.
* **Compute.** All training fits a free Kaggle T4; the 7B LLM was evaluated on 200-sentence subsets per test set
  for cost reasons.

---

## 11. Conclusion and future work

A biomedical transformer fine-tuned on mixed real and synthetic data (PubMedBERT) is the best accuracy-cost
trade-off for clinical NER; QLoRA matches it with 0.3% of the trainable parameters; GLiNER-BioMed is the right
tool with little or no labelled data; and LLMs (even QLoRA-tuned) remain far slower than encoders for a small
accuracy trade-off on exact-match NER - better used as data generators than as online taggers. Reliability work
matters as much as model choice: route multi-corpus models, use uncased or case-augmented models, calibrate,
ensemble seeds, and add a learned context layer.

**Future work.** Evaluate on MIMIC / n2c2 notes under a data-use agreement; extend the schema with TEST,
PROCEDURE and temporal attributes; train the assertion classifier jointly with NER; replace the TF-IDF linker with
SapBERT embeddings; distil the ensemble into a single model; and repeat the synthetic-data study with LLM notes
at larger scale.

---

## References

* Alsentzer, E. et al. (2019). Publicly available clinical BERT embeddings. *ClinicalNLP*.
* Aronson, A. R. (2001). Effective mapping of biomedical text to the UMLS Metathesaurus: the MetaMap program. *AMIA*.
* Caufield, J. H. et al. (2019). A comprehensive typing system for information extraction from clinical narratives (MACCROBAT). *medRxiv*.
* Chapman, W. W. et al. (2001). A simple algorithm for identifying negated findings and diseases in discharge summaries. *J. Biomed. Inform.*
* Chiu, B. et al. (2016). How to train good word embeddings for biomedical NLP. *BioNLP*.
* Crichton, G. et al. (2017). A neural network multi-task learning approach to biomedical named entity recognition. *BMC Bioinformatics*.
* Dettmers, T. et al. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS*.
* Devlin, J. et al. (2019). BERT: Pre-training of deep bidirectional transformers. *NAACL*.
* Dietterich, T. G. (2000). Ensemble methods in machine learning. *MCS*.
* Doğan, R. I. et al. (2014). NCBI disease corpus. *J. Biomed. Inform.*
* Eyre, H. et al. (2021). Launching into clinical space with medspaCy. *AMIA*.
* Friedman, C. et al. (1994). A general natural-language text processor for clinical radiology (MedLEE). *JAMIA*.
* Gu, Y. et al. (2021). Domain-specific language model pretraining for biomedical NLP (PubMedBERT). *ACM HEALTH*.
* Guo, C. et al. (2017). On calibration of modern neural networks. *ICML*.
* Harkema, H. et al. (2009). ConText: an algorithm for determining negation, experiencer, and temporal status. *J. Biomed. Inform.*
* Hu, E. J. et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
* Huang, Z., Xu, W., Yu, K. (2015). Bidirectional LSTM-CRF models for sequence tagging. *arXiv:1508.01991*.
* Kraljevic, Z. et al. (2021). Multi-domain clinical NLP with MedCAT. *Artif. Intell. Med.*
* Lafferty, J., McCallum, A., Pereira, F. (2001). Conditional random fields. *ICML*.
* Lample, G. et al. (2016). Neural architectures for named entity recognition. *NAACL*.
* Lee, J. et al. (2020). BioBERT. *Bioinformatics*.
* Li, J. et al. (2016). BioCreative V CDR task corpus. *Database*.
* Ma, X., Hovy, E. (2016). End-to-end sequence labeling via bi-directional LSTM-CNNs-CRF. *ACL*.
* Neumann, M. et al. (2019). ScispaCy: fast and robust models for biomedical NLP. *BioNLP*.
* NERLlama3.1 (2025). QLoRA-tuned Llama 3.1 with self-consistency for clinical NER. *J. Biomed. Inform.*
* Ribeiro, M. T. et al. (2020). Beyond accuracy: behavioral testing of NLP models with CheckList. *ACL*.
* Sänger, M. et al. (2024). HunFlair2 in a cross-corpus evaluation of biomedical NER and normalization tools. *Bioinformatics*.
* Savova, G. K. et al. (2010). Mayo clinical Text Analysis and Knowledge Extraction System (cTAKES). *JAMIA*.
* Schwartz, A. S., Hearst, M. A. (2003). A simple algorithm for identifying abbreviation definitions in biomedical text. *PSB*.
* Sounack, T. et al. (2025). BioClinical ModernBERT. *arXiv:2506.10896*.
* Stubbs, A., Uzuner, Ö. (2015). Annotating longitudinal clinical narratives for de-identification: the 2014 i2b2/UTHealth corpus. *J. Biomed. Inform.*
* Sung, M. et al. (2022). BERN2: an advanced neural biomedical named entity recognition and normalization tool. *Bioinformatics*.
* Uzuner, Ö. et al. (2011). 2010 i2b2/VA challenge on concepts, assertions, and relations in clinical text. *JAMIA*.
* Wang, S. et al. (2023). GPT-NER: Named entity recognition via large language models. *arXiv:2304.10428*.
* Wang, X. et al. (2019). Cross-type biomedical named entity recognition with deep multi-task learning. *Bioinformatics*.
* Weber, L. et al. (2021). HunFlair: an easy-to-use tool for state-of-the-art biomedical NER. *Bioinformatics*.
* Yazdani, A. et al. (2026). GLiNER-BioMed: open-vocabulary biomedical NER. *Bioinformatics*.
* Zaratiana, U. et al. (2024). GLiNER: generalist model for NER using bidirectional transformer. *NAACL*.
* Zhou, W. et al. (2024). UniversalNER: targeted distillation from LLMs for open NER. *ICLR*.
* *LLMs struggle in token-level clinical NER* (2025); *Unified LLM-based biomedical NER* (arXiv:2510.08902);
  *Data-constrained synthesis for de-identification* (ACL 2025); *Synthetic-to-real drift in PHI de-identification*
  (*Genomics & Informatics*, 2026).

---

## Appendix A - Reproducing the results

```bash
python -m src.data.build_splits          # data
python -m src.models.rules && python -m src.models.crf_model    # Levels 1-2 (CPU)
python scripts/kaggle_run.py run kaggle/train_transformers.py   # Levels 3-5 on Kaggle (see README)
python -m src.evaluate score-dir          # metrics for all prediction files
python -m src.research.compare            # tables + figures
python -m src.context.negation && python -m src.context.relations && python -m src.context.deid
python scripts/build_notebooks.py         # executed notebooks
```

Model cards: `report/model_cards/`. Slides: `report/slides.pptx`.
