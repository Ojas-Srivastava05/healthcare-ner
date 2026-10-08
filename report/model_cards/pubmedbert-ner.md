# Model card: PubMedBERT clinical NER (recommended default)

**Artefact:** `models/L4-pubmedbert-full-s13`  
**Base model:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`  
**Project:** Named Entity Recognition for Healthcare - basic to expert

## Intended use
Research and teaching: extracting DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT mentions (or their context) from English clinical-style text, as part of the pipeline in `src/context/structured_output.py`. **Not a medical device.** Outputs must not drive clinical decisions without human review.

## Training
Full fine-tuning, token classification (11 BIO labels), 3 epochs, lr 3e-5, batch 32, fp16, best dev epoch.

Training data: MACCROBAT2020 (CC BY 4.0, 200 real case reports, split by document), BC5CDR (Chemical -> MEDICATION), and 3,000 template-generated synthetic notes (the only source of PATIENT labels). NCBI-disease and the 150-note gold set are test-only.

## Evaluation

| Test set | Precision | Recall | Strict F1 (95% CI) | Partial F1 | Unseen-mention recall |
|---|---|---|---|---|---|
| maccrobat | 0.666 | 0.638 | 0.651 [0.614, 0.685] | 0.731 | 0.5088 |
| bc5cdr | 0.868 | 0.891 | 0.879 [0.873, 0.885] | 0.924 | 0.8153 |
| ncbi | 0.758 | 0.650 | 0.700 [0.671, 0.729] | 0.859 | 0.62 |
| synthetic | 0.957 | 0.973 | 0.965 [0.955, 0.973] | 0.976 | 0.9599 |
| gold | 0.920 | 0.926 | 0.923 [0.896, 0.947] | 0.968 | 0.8947 |

Parameters: 108,900,107 | Trainable: 108,900,107 | Training time (s, T4): 162.1 | Throughput (sent/s): 742.1 | Peak GPU memory (GB): 4.42

## Strengths
Best single model on every real corpus; uncased, so immune to casing changes; 740 sentences/s on a T4.

## Limitations and risks
Over-confident on out-of-domain clinical text (use T = 1.2 temperature scaling); 3-6 F1 points lost to typos / missing punctuation.

General: trained largely on case reports, abstracts and synthetic notes, not EHR notes from a hospital; performance on real notes from a new site will be lower (see the cross-corpus study). Chemicals in BC5CDR include non-drug substances, so MEDICATION predictions can include toxins or lab reagents. Synthetic names are Faker-generated and may not reflect the name distribution of any real population.

## Ethical considerations
Patient-name detection is evaluated for de-identification, but no automatic method guarantees removal of all PHI; human review is required before sharing data.
