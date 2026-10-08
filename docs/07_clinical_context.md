# 07 - The clinical context layer: what NER alone misses

> Notebook: `notebooks/context_layer.ipynb`. Code: `src/context/`.

Finding *"pneumonia"* is not enough. A clinical system must know whether the patient **has** it
(*"no evidence of pneumonia"*), which **concept** it is, which **dose** goes with which drug, and it must
not leak the patient's **name**. This layer turns NER spans into a structured record:

```json
{"patients": ["John Doe"],
 "summary": {"diseases": ["influenza A", "type 2 diabetes mellitus", "HTN"],
             "negated": ["chest pain"], "family_history": ["breast cancer"], "hypothetical": ["pneumonia"]},
 "medications": [{"medication": "oseltamivir", "dosage": "75 mg", "frequency": "twice daily", "route": "orally"}],
 "entities": [{"text": "HTN", "type": "DISEASE", "assertion": "present",
               "abbreviation": {"expansion": "hypertension", "source": "dictionary"},
               "umls": {"cui": "C0020538", "matched_alias": "hypertension", "score": 1.0}}]}
```

Run it: `python -m src.context.structured_output`, or use the Streamlit app / `POST /extract`.

---

## 1. Assertion status: negated, family history, hypothetical (`negation.py`)

**Intuition.** Clinicians write about what the patient does *not* have as often as what they have. If a
cohort query for "pneumonia" returns every note that says *"no pneumonia"*, it is useless.

**Basic: NegEx-style window** (Chapman et al., 2001). If a trigger (*no, denies, without, negative*) occurs
within 5 tokens before the entity, mark it negated; similar trigger lists for family (*mother, sibling*) and
hypothetical (*if, rule out, suspected*).

**Intermediate: ConText** (Harkema et al., 2009) via **medspaCy**. Each trigger has a *category* and a
*direction* (forward, backward, bidirectional) and its scope stops at termination terms (*but, however*),
so in *"denies fever but reports cough"* only *fever* is negated. We add 25 rules (`EXTRA_RULES`) for family
members, *"rule out"*, *"concern for"*, *"negative for"*, *"was ruled out"*, etc.

**Expert: learned assertion classifier.** Logistic regression over position-tagged context words, words
inside the span and the ConText/NegEx decisions as features, trained on MACCROBAT train (human POLARITY
labels: NEG, UNCERTAIN, MAYBE_*) plus synthetic notes. The same idea as MedCAT meta-annotations, at small scale.

**Results** (gold entity spans, so this isolates the assertion step; `results/context_eval.json`):

| Test set | NegEx window | ConText (default) | ConText + our rules | Learned (LR) |
|---|---|---|---|---|
| Gold (295 entities) macro-F1 | 0.942 | 0.902 | **0.984** | 0.967 |
| Synthetic (1,009) macro-F1 | 0.923 | 0.667 | **0.942** | 0.931 |
| MACCROBAT test, real (negation F1) | - | - | 0.698 | **0.784** |
| MACCROBAT test, real (macro-F1) | - | - | 0.430 | **0.566** |

Lesson: rules look near-perfect on text written by the same people who wrote the rules (our gold and
synthetic notes) but reach only ~0.70 negation F1 on *real* case reports. A small learned model trained on
real annotations closes much of the gap. Always evaluate context algorithms on independent real data.

## 2. Abbreviations (`abbreviations.py`)

* **Schwartz-Hearst** (2003), via scispaCy's `AbbreviationDetector`: finds *"long form (SF)"* pairs in the
  note, e.g. *"chronic kidney disease (CKD)"*, so every later *CKD* expands with certainty.
* **Curated dictionary** for undefined short forms (HTN, SOB, APAP, ...). These are flagged
  `source: dictionary` because short forms are ambiguous (*PE*).
* Expansions are used for entity linking: *SOB* links via *"shortness of breath"* to C0013404 (Dyspnea).

## 3. Entity linking to UMLS / MeSH (`entity_linking.py`)

**Intuition.** *"heart attack"*, *"MI"* and *"myocardial infarction"* are one concept. Linking each mention
to a concept ID (CUI) makes downstream counting, coding and search possible. This is the "NER +
normalisation" design of BERN2 and scispaCy's `EntityLinker`.

**Method** (re-implementation of the scispaCy linker without `nmslib`):

1. Knowledge base: scispaCy's `umls_mesh_2022.jsonl` - 457k UMLS concepts with a MeSH entry, their aliases
   and semantic types.
2. Every alias becomes a TF-IDF vector over **character 3-grams**, which is robust to spelling variants and
   word order.
3. Cosine nearest neighbour; candidates are restricted to UMLS semantic types that fit the entity type
   (DISEASE -> T047 Disease or Syndrome, T191 Neoplastic Process, ...; MEDICATION -> T121 Pharmacologic
   Substance, T200 Clinical Drug, ...). Without this filter, *"cold"* can link to a temperature concept.

**Sanity check** (`results/linking_eval.json`, project lexicons): 100% of diseases and drugs get a concept;
the top hit is an exact alias for 96.8% of diseases, 98.0% of drugs and 65.7% of symptoms (symptom phrases
like *"feeling tired"* are often not MeSH aliases). A full linking benchmark needs CUI-annotated data
(e.g. MedMentions, or BC5CDR with its MeSH IDs) - listed as future work.

## 4. Medication-dosage relations (`relations.py`)

**Intuition.** *"aspirin 81 mg and 40 mg of atorvastatin"* has two doses; which goes where?

* **Rule baseline**: attach each dosage to the nearest medication; the pattern *"&lt;dose&gt; of &lt;drug&gt;"*
  prefers the following drug.
* **Learned**: gradient-boosted trees over every (dosage, medication) pair in the sentence, with features
  for distance, order, intervening tokens (*of, and, comma, semicolon, parentheses*), number of other drugs and
  doses in between, and the candidate's distance rank. Each dosage keeps its best medication if p > 0.5.
  The plan also suggests a BERT pair classifier; with only ~1.4k training links the feature model is
  already near ceiling, so we left the BERT variant as an exercise.

| Test set (gold entities) | Rule F1 | Learned F1 |
|---|---|---|
| MACCROBAT (66 real links) | 0.887 | **0.917** |
| Synthetic (229) | 0.914 | 0.914 |
| Gold (73) | 0.986 | **1.000** |

Frequency and route are then read with regular expressions from the text after the medication
(*twice daily, q6h, prn, PO, IV, orally*).

## 5. De-identification (`deid.py`)

| Method | Gold: name recall | Gold: clinical over-masking | Synthetic: name recall | Synthetic: over-masking |
|---|---|---|---|---|
| Presidio | 0.923 | 4.5% | 0.794 | 4.1% |
| obi/deid_roberta_i2b2 | 0.987 | 0.0% | 0.939 | 0.0% |
| Our NER (PubMedBERT PATIENT) | 1.000 | 0.0% | 0.973 | 0.0% |
| **obi + our NER** | **1.000** | **0.0%** | **0.995** | **0.0%** |
| Union of all three | 1.000 | 4.5% | 0.995 | 4.1% |

*Name recall* = share of patient-name tokens masked (a miss is a privacy leak). *Clinical over-masking* =
share of DISEASE/MEDICATION/SYMPTOM/DOSAGE tokens wrongly masked - Presidio turns eponyms like *Graves'
disease* or *Parkinson* into `[NAME]`, destroying clinical meaning. Combining two clinical models gives the
best of both. Caveat: our test names are Faker-generated; real notes contain staff names, hospitals, dates
and IDs, which is why a production system should use a de-id model trained on i2b2/n2c2-style data.

## Pitfalls

* Evaluating context rules only on data you wrote yourself.
* Treating "hypothetical" and "uncertain" as the same thing (we merge them; MACCROBAT distinguishes them).
* Linking without a semantic-type filter.
* Masking with low thresholds everywhere: privacy improves, clinical utility collapses.

## Exercises

1. Find three MACCROBAT sentences where ConText+ is wrong but the learned model is right. What cue did the
   rules miss?
2. Add a pseudo-negation rule (*"no increase in"*, *"not only"*) and measure the change on MACCROBAT.
3. Link the BC5CDR test chemicals and compare to the MeSH IDs in the original BioCreative release.
4. Replace masking with *surrogate generation* (realistic fake names). Why is that better for downstream NER?

## Further reading

Chapman et al. (2001) NegEx; Harkema et al. (2009) ConText; Eyre et al. (2021) medspaCy; Kraljevic et al.
(2021) MedCAT; Sung et al. (2022) BERN2; Neumann et al. (2019) scispaCy; Schwartz & Hearst (2003);
Kailas et al. (2022) obi/deid_roberta; Stubbs & Uzuner (2015) i2b2 de-identification.
