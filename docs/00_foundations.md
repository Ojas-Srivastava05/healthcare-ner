# 00 - Foundations: what NER is and how we measure it

> Level: beginner. Prerequisites: basic Python. Time: 45 minutes.
> Notebook: none (read this first). Code: `src/tagging.py`, `src/evaluate.py`, `src/data/`.

## 1. Intuition

**Named Entity Recognition (NER)** finds spans of text that name things of a given type. In this project the
types are:

| Type | Example | Why a clinician cares |
|---|---|---|
| `DISEASE` | *influenza*, *type 2 diabetes mellitus*, *HTN* | problem list, coding (ICD), cohort selection |
| `MEDICATION` | *ibuprofen*, *Tylenol*, *APAP* | medication reconciliation, adverse-event detection |
| `DOSAGE` | *400 mg*, *2 puffs*, *75 mg/m2* | dosing errors, structured prescriptions |
| `SYMPTOM` | *fever*, *shortness of breath* | triage, symptom surveillance |
| `PATIENT` | *John Doe* | de-identification (it must be found to be removed) |

Worked example:

```text
John Doe was diagnosed with influenza and given ibuprofen 400 mg for fever .
PATIENT--                   DISEASE--           MEDICATION DOSAGE--   SYMPTOM
```

NER is the first step of almost every clinical NLP system: once you know *what* is mentioned, you can ask
whether it is negated (*"no fever"*), which concept it is (UMLS CUI C0015967), and how the pieces relate
(*400 mg* belongs to *ibuprofen*). Those steps are covered in [07](07_clinical_context.md).

## 2. Representing spans as tags: BIO

Most models label **tokens**, not spans, so spans are encoded with the **BIO** scheme:

| Token | John | Doe | was | given | ibuprofen | 400 | mg |
|---|---|---|---|---|---|---|---|
| Tag | B-PATIENT | I-PATIENT | O | O | B-MEDICATION | B-DOSAGE | I-DOSAGE |

* `B-X` begins an entity of type X, `I-X` continues it, `O` is outside any entity.
* With 5 types we have 11 labels (`src/config.py: LABELS`).
* An `I-X` that does not follow `B-X`/`I-X` is invalid. Neural taggers sometimes produce it, so
  `repair_bio()` in `src/tagging.py` turns it into `B-X`.
* **BIOES** adds `E-` (end) and `S-` (single-token). It gives the model more signal about boundaries,
  but in practice it changes F1 by less than 1 point for CRF/BERT taggers, so we keep BIO for readability.

Code you can run:

```python
from src.tagging import tokenize, tags_from_spans, spans_from_tags
tokens = [t for t, _, _ in tokenize("John Doe took ibuprofen 400 mg")]
tags = tags_from_spans(len(tokens), [(0, 2, "PATIENT"), (3, 4, "MEDICATION"), (4, 6, "DOSAGE")])
assert spans_from_tags(tags) == [(0, 2, "PATIENT"), (3, 4, "MEDICATION"), (4, 6, "DOSAGE")]
```

## 3. Why clinical text is hard

1. **Abbreviations and ambiguity** - *PE* = pulmonary embolism or physical examination; *MS* = multiple
   sclerosis, mitral stenosis or morphine sulphate.
2. **Telegraphic style** - *"pt c/o HA x2d, n/v"* has no verbs, little punctuation and no casing.
3. **Long, compositional names** - *"non-ST-elevation myocardial infarction"*,
   *"granulomatosis with polyangiitis"*; boundary errors are the most common mistake.
4. **Open vocabulary** - new drugs and brand names keep appearing; dictionaries go stale.
5. **Context changes meaning** - *"denies chest pain"*, *"mother had breast cancer"*,
   *"rule out sepsis"* all mention an entity the patient does not have.
6. **Privacy** - real notes contain PHI, so public data is scarce. That is why we combine real case
   reports (MACCROBAT), biomedical abstracts (BC5CDR, NCBI) and synthetic notes.
7. **Annotation disagreement** - is *"elevated troponin"* a symptom, a finding or neither? Different
   corpora answer differently, which is why every test set is scored only on the types it annotates.

## 4. Our data in one table

| Split | Sentences | Sources | Entities |
|---|---|---|---|
| train | 11,340 | MACCROBAT 3,112 / BC5CDR 5,228 / synthetic 3,000 | 21,542 |
| dev | 6,290 | MACCROBAT 660 / BC5CDR 5,330 / synthetic 300 | 11,240 |
| test MACCROBAT | 769 | 30 held-out real case reports (split by document) | 955 |
| test BC5CDR | 5,865 | PubMed abstracts | 9,809 |
| test NCBI-disease | 941 | PubMed abstracts, never used in training | 960 |
| test synthetic | 600 | different templates and 20% held-out vocabulary | 1,609 |
| test gold | 150 | hand-written notes, 50 "hard" (brands, typos, lowercase) | 448 |

Two design choices matter:

* **Split by document**, not by sentence. Sentences from the same case report share names and drugs;
  splitting them would leak answers into training.
* **Seen vs unseen mentions** (`src/data/audit.py`). Only 53% of MACCROBAT test mentions and 16% of
  NCBI mentions appear in training. Reporting recall separately for the two groups shows whether a model
  generalises or memorises.

## 5. Theory: how we score

An entity is a triple *(start, end, type)*. With predicted set P and gold set G:

$$\text{precision} = \frac{|P \cap G|}{|P|} \qquad \text{recall} = \frac{|P \cap G|}{|G|} \qquad F_1 = \frac{2PR}{P + R}$$

* **Strict** (the headline metric, `seqeval` default): boundaries *and* type must match exactly.
* **Partial**: a prediction counts if it overlaps a gold entity of the same type. The gap between
  strict and partial F1 measures boundary errors.
* **Micro vs macro**: micro pools all entities (dominated by frequent types); macro averages per-type F1.
  We report micro overall and per-type scores separately.
* **Bootstrap 95% CI**: resample test sentences 1,000 times and take the 2.5th and 97.5th percentiles
  of F1. If two models' intervals overlap heavily, do not claim one is better.
* **Seeds**: neural results are averaged over seeds 13, 21 and 42 and reported as mean ± std.
* **Restricted scoring**: BC5CDR does not annotate symptoms, so a model that tags *fever* there is not
  wrong. `SOURCE_ENTITY_TYPES` in `src/config.py` lists the types each corpus annotates, and predictions
  of other types are ignored for that test set.

Error taxonomy (used in `results/error_analysis.md`, after MUC / `nervaluate`): **missed**,
**false positive**, **boundary** (overlap, same type), **wrong type** (same span) and
**boundary + type**.

## 6. Pitfalls

* Token-level accuracy looks great (90%+ of tokens are `O`) and means nothing. Always use entity F1.
* Comparing numbers across papers that use different tokenisation, label sets or splits.
* Tuning on the test set. We select epochs and thresholds on **dev** only.
* Forgetting that synthetic test sets are easy because they share templates with training (we use
  disjoint test templates and a held-out vocabulary, but they are still easier than real notes).

## 7. Exercises

1. Convert *"Started metformin 500 mg twice daily for T2DM"* to BIO by hand. Which tokens are hardest?
2. A model predicts *"chest"* (SYMPTOM) where the gold span is *"chest pain"*. What is its strict and its
   partial contribution?
3. Run `python -m src.data.audit` and find the entity type with the lowest seen-mention ratio on
   MACCROBAT. Predict which models will struggle with it, then check `results/main_table.md`.
4. Why would splitting MACCROBAT by sentence inflate F1? Estimate by how much using the seen ratio.

## Further reading

* Ramshaw & Marcus (1995), *Text chunking using transformation-based learning* (BIO tags).
* Tjong Kim Sang & De Meulder (2003), *CoNLL-2003 shared task*.
* Caufield et al. (2019), *A comprehensive typing system for information extraction from clinical
  narratives* (MACCROBAT).
* Li et al. (2016), *BioCreative V CDR task corpus* (BC5CDR); Doğan et al. (2014), *NCBI disease corpus*.
