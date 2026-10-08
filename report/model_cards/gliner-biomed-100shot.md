# Model card: GLiNER-BioMed fine-tuned on 100 sentences

**Artefact:** `models/gliner-k100-s13`  
**Base model:** `Ihor/gliner-biomed-base-v1.0`  
**Project:** Named Entity Recognition for Healthcare - basic to expert

## Intended use
Research and teaching: extracting DISEASE, MEDICATION, DOSAGE, SYMPTOM and PATIENT mentions (or their context) from English clinical-style text, as part of the pipeline in `src/context/structured_output.py`. **Not a medical device.** Outputs must not drive clinical decisions without human review.

## Training
Span-level open-vocabulary NER; 250 steps, lr 5e-6 (encoder) / 1e-5 (others), batch 8, threshold 0.4; label prompts: disease, drug, dosage, symptom, patient name.

Training data: MACCROBAT2020 (CC BY 4.0, 200 real case reports, split by document), BC5CDR (Chemical -> MEDICATION), and 3,000 template-generated synthetic notes (the only source of PATIENT labels). NCBI-disease and the 150-note gold set are test-only.

## Evaluation

| Test set | Precision | Recall | Strict F1 (95% CI) | Partial F1 | Unseen-mention recall |
|---|---|---|---|---|---|
| maccrobat | 0.428 | 0.542 | 0.478 [0.439, 0.516] | 0.569 | 0.5066 |
| bc5cdr | 0.737 | 0.832 | 0.781 [0.773, 0.789] | 0.842 | 0.7833 |
| ncbi | 0.545 | 0.670 | 0.601 [0.571, 0.630] | 0.752 | 0.6411 |
| synthetic | 0.977 | 0.976 | 0.977 [0.969, 0.985] | 0.990 | 0.9947 |
| gold | 0.913 | 0.938 | 0.925 [0.901, 0.948] | 0.963 | 0.9123 |

Parameters: 195,175,168 | Throughput (sent/s): 142.9

## Strengths
Best choice with very little labelled data; new entity types can be requested by name at inference.

## Limitations and risks
Below supervised encoders once >1k labelled sentences exist; slower (span enumeration).

General: trained largely on case reports, abstracts and synthetic notes, not EHR notes from a hospital; performance on real notes from a new site will be lower (see the cross-corpus study). Chemicals in BC5CDR include non-drug substances, so MEDICATION predictions can include toxins or lab reagents. Synthetic names are Faker-generated and may not reflect the name distribution of any real population.

## Ethical considerations
Patient-name detection is evaluated for de-identification, but no automatic method guarantees removal of all PHI; human review is required before sharing data.
