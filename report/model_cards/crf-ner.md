# Model card: CRF clinical NER (CPU baseline)

**Artefact:** `models/crf/crf.pkl`  
**Base model:** `-`  
**Project:** Named Entity Recognition for Healthcare - basic to expert

## Intended use
Research and teaching: extracting DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT mentions (or their context) from English clinical-style text, as part of the pipeline in `src/context/structured_output.py`. **Not a medical device.** Outputs must not drive clinical decisions without human review.

## Training
sklearn-crfsuite linear-chain CRF, L-BFGS, c1 = c2 = 0.05, handcrafted features (shape, affixes, drug/disease suffixes, lexicons, +/-2 window).

Training data: MACCROBAT2020 (CC BY 4.0, 200 real case reports, split by document), BC5CDR (Chemical -> MEDICATION), and 3,000 template-generated synthetic notes (the only source of PATIENT labels). NCBI-disease and the 150-note gold set are test-only.

## Evaluation

| Test set | Precision | Recall | Strict F1 (95% CI) | Partial F1 | Unseen-mention recall |
|---|---|---|---|---|---|
| maccrobat | 0.555 | 0.407 | 0.470 [0.433, 0.507] | 0.560 | 0.2168 |
| bc5cdr | 0.882 | 0.715 | 0.790 [0.782, 0.797] | 0.845 | 0.4382 |
| ncbi | 0.620 | 0.315 | 0.417 [0.381, 0.453] | 0.593 | 0.2339 |
| synthetic | 0.938 | 0.792 | 0.859 [0.844, 0.873] | 0.886 | 0.5241 |
| gold | 0.905 | 0.810 | 0.855 [0.813, 0.889] | 0.902 | 0.6725 |

Parameters: 66,702 | Throughput (sent/s): 4428.2

## Strengths
Interpretable feature weights, 4,400 sentences/s on CPU, 0.3 MB model.

## Limitations and risks
Plateaus at ~0.47 F1 on real clinical text; weak on unseen mentions and on uppercase text.

General: trained largely on case reports, abstracts and synthetic notes, not EHR notes from a hospital; performance on real notes from a new site will be lower (see the cross-corpus study). Chemicals in BC5CDR include non-drug substances, so MEDICATION predictions can include toxins or lab reagents. Synthetic names are Faker-generated and may not reflect the name distribution of any real population.

## Ethical considerations
Patient-name detection is evaluated for de-identification, but no automatic method guarantees removal of all PHI; human review is required before sharing data.
