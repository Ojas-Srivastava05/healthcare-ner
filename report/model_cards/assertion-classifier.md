# Model card: Assertion status classifier (negated / family / hypothetical)

**Artefact:** `models/assertion_lr.pkl`  
**Base model:** `-`  
**Project:** Named Entity Recognition for Healthcare - basic to expert

## Intended use
Research and teaching: extracting DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT mentions (or their context) from English clinical-style text, as part of the pipeline in `src/context/structured_output.py`. **Not a medical device.** Outputs must not drive clinical decisions without human review.

## Training
Logistic regression over context-window words + medspaCy ConText and NegEx decisions; trained on MACCROBAT POLARITY labels + synthetic notes.

Training data: MACCROBAT2020 (CC BY 4.0, 200 real case reports, split by document), BC5CDR (Chemical -> MEDICATION), and 3,000 template-generated synthetic notes (the only source of PATIENT labels). NCBI-disease and the 150-note gold set are test-only.

## Evaluation

| Test set | Learned macro-F1 | Learned negation F1 | ConText+ macro-F1 |
|---|---|---|---|
| test_maccrobat | 0.566 | 0.784 | 0.43 |
| test_gold | 0.967 | 0.978 | 0.984 |
| test_synthetic | 0.931 | 0.878 | 0.942 |

## Strengths
Negation F1 0.78 on real MACCROBAT test sentences vs 0.70 for ConText rules.

## Limitations and risks
MACCROBAT has no family-history labels; trained on case reports, not EHR notes.

General: trained largely on case reports, abstracts and synthetic notes, not EHR notes from a hospital; performance on real notes from a new site will be lower (see the cross-corpus study). Chemicals in BC5CDR include non-drug substances, so MEDICATION predictions can include toxins or lab reagents. Synthetic names are Faker-generated and may not reflect the name distribution of any real population.

## Ethical considerations
Patient-name detection is evaluated for de-identification, but no automatic method guarantees removal of all PHI; human review is required before sharing data.
