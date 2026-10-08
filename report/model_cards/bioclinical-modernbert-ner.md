# Model card: BioClinical ModernBERT clinical NER

**Artefact:** `models/L4-bioclinical-modernbert-full-s13`  
**Base model:** `thomas-sounack/BioClinical-ModernBERT-base`  
**Project:** Named Entity Recognition for Healthcare - basic to expert

## Intended use
Research and teaching: extracting DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT mentions (or their context) from English clinical-style text, as part of the pipeline in `src/context/structured_output.py`. **Not a medical device.** Outputs must not drive clinical decisions without human review.

## Training
Full fine-tuning, token classification, 3 epochs, lr 5e-5.

Training data: MACCROBAT2020 (CC BY 4.0, 200 real case reports, split by document), BC5CDR (Chemical -> MEDICATION), and 3,000 template-generated synthetic notes (the only source of PATIENT labels). NCBI-disease and the 150-note gold set are test-only.

## Evaluation

| Test set | Precision | Recall | Strict F1 (95% CI) | Partial F1 | Unseen-mention recall |
|---|---|---|---|---|---|
| maccrobat | 0.613 | 0.638 | 0.625 [0.591, 0.660] | 0.743 | 0.5066 |
| bc5cdr | 0.849 | 0.857 | 0.853 [0.846, 0.860] | 0.911 | 0.7427 |
| ncbi | 0.672 | 0.592 | 0.629 [0.595, 0.663] | 0.818 | 0.5483 |
| synthetic | 0.943 | 0.944 | 0.944 [0.931, 0.956] | 0.963 | 0.9064 |
| gold | 0.905 | 0.917 | 0.911 [0.879, 0.940] | 0.947 | 0.8713 |

Parameters: 149,613,323 | Trainable: 149,613,323 | Training time (s, T4): 316.6 | Throughput (sent/s): 344.9 | Peak GPU memory (GB): 6.68

## Strengths
Clinical-note pre-training, 8k context window; useful ensemble member.

## Limitations and risks
Cased: F1 drops by half on ALL-CAPS text; most over-confident model (fitted temperature 1.7).

General: trained largely on case reports, abstracts and synthetic notes, not EHR notes from a hospital; performance on real notes from a new site will be lower (see the cross-corpus study). Chemicals in BC5CDR include non-drug substances, so MEDICATION predictions can include toxins or lab reagents. Synthetic names are Faker-generated and may not reflect the name distribution of any real population.

## Ethical considerations
Patient-name detection is evaluated for de-identification, but no automatic method guarantees removal of all PHI; human review is required before sharing data.
