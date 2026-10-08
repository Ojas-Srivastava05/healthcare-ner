# Model card: BiLSTM-CRF with character CNN

**Artefact:** `models/L3-bilstm-pubmed_w2v-s13`  
**Base model:** `word2vec embeddings trained on PubMed RCT abstracts`  
**Project:** Named Entity Recognition for Healthcare - basic to expert

## Intended use
Research and teaching: extracting DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT mentions (or their context) from English clinical-style text, as part of the pipeline in `src/context/structured_output.py`. **Not a medical device.** Outputs must not drive clinical decisions without human review.

## Training
Char-CNN (30-dim chars, 50 filters) + 100-dim word embeddings + single-layer BiLSTM (100 per direction) + CRF; Adam, 15 epochs.

Training data: MACCROBAT2020 (CC BY 4.0, 200 real case reports, split by document), BC5CDR (Chemical -> MEDICATION), and 3,000 template-generated synthetic notes (the only source of PATIENT labels). NCBI-disease and the 150-note gold set are test-only.

## Evaluation

| Test set | Precision | Recall | Strict F1 (95% CI) | Partial F1 | Unseen-mention recall |
|---|---|---|---|---|---|
| maccrobat | 0.592 | 0.535 | 0.562 [0.525, 0.599] | 0.666 | 0.3296 |
| bc5cdr | 0.866 | 0.774 | 0.817 [0.809, 0.824] | 0.880 | 0.4875 |
| ncbi | 0.591 | 0.341 | 0.432 [0.398, 0.467] | 0.625 | 0.25 |
| synthetic | 0.942 | 0.847 | 0.892 [0.880, 0.904] | 0.915 | 0.4037 |
| gold | 0.863 | 0.757 | 0.806 [0.758, 0.851] | 0.880 | 0.4678 |

Parameters: 9,576,844 | Training time (s, T4): 644.2 | Throughput (sent/s): 658.8

## Strengths
Small (a few million parameters), fast on CPU, handles unseen words through characters.

## Limitations and risks
Below fine-tuned transformers on every real corpus.

General: trained largely on case reports, abstracts and synthetic notes, not EHR notes from a hospital; performance on real notes from a new site will be lower (see the cross-corpus study). Chemicals in BC5CDR include non-drug substances, so MEDICATION predictions can include toxins or lab reagents. Synthetic names are Faker-generated and may not reflect the name distribution of any real population.

## Ethical considerations
Patient-name detection is evaluated for de-identification, but no automatic method guarantees removal of all PHI; human review is required before sharing data.
