# Model card: Medication-dosage relation classifier

**Artefact:** `models/relation_gbm.pkl`  
**Base model:** `-`  
**Project:** Named Entity Recognition for Healthcare - basic to expert

## Intended use
Research and teaching: extracting DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT mentions (or their context) from English clinical-style text, as part of the pipeline in `src/context/structured_output.py`. **Not a medical device.** Outputs must not drive clinical decisions without human review.

## Training
Gradient-boosted trees over (dosage, medication) pair features: distance, order, intervening tokens, rank.

Training data: MACCROBAT2020 (CC BY 4.0, 200 real case reports, split by document), BC5CDR (Chemical -> MEDICATION), and 3,000 template-generated synthetic notes (the only source of PATIENT labels). NCBI-disease and the 150-note gold set are test-only.

## Evaluation

| Test set | Learned P / R / F1 | Rule F1 |
|---|---|---|
| test_maccrobat | 0.91 / 0.924 / 0.917 | 0.887 |
| test_synthetic | 0.842 / 1.0 / 0.914 | 0.914 |
| test_gold | 1.0 / 1.0 / 1.0 | 0.986 |

## Strengths
F1 0.92 on MACCROBAT links (rule baseline 0.89), 1.00 on gold.

## Limitations and risks
Sentence-level only; assumes NER found both entities.

General: trained largely on case reports, abstracts and synthetic notes, not EHR notes from a hospital; performance on real notes from a new site will be lower (see the cross-corpus study). Chemicals in BC5CDR include non-drug substances, so MEDICATION predictions can include toxins or lab reagents. Synthetic names are Faker-generated and may not reflect the name distribution of any real population.

## Ethical considerations
Patient-name detection is evaluated for de-identification, but no automatic method guarantees removal of all PHI; human review is required before sharing data.
