# Annotation guidelines (gold test set)

These rules were used for `data/gold/gold_annotations_A.txt` and should be followed by the second annotator
(`gold_annotations_B.txt`) so that inter-annotator agreement (Cohen's kappa) can be computed with
`python -m src.data.gold`.

## Markup

```text
[span text](TYPE) or [span text](TYPE|context)
```

`TYPE` is one of `DISEASE, MEDICATION, DOSAGE, SYMPTOM, PATIENT`. `context` is optional: `neg` (negated),
`fam` (family history) or `hyp` (hypothetical / uncertain). A dosage immediately followed or preceded by a
medication (optionally with *of* in between) is linked to it automatically.

## Entity rules

| Type | Include | Exclude |
|---|---|---|
| DISEASE | diagnoses, disorders, syndromes, infections, injuries, cancers; abbreviations (*HTN, T2DM*) | anatomical sites alone (*lung*), procedures (*appendectomy*), lab tests |
| MEDICATION | generic and brand drug names, drug classes when given as treatment (*statin*), vaccines | routes (*IV*), devices, non-drug therapies (*physiotherapy*) |
| DOSAGE | amount + unit (*400 mg*, *2 puffs*, *0.5 mL*, *75 mg/m2*), ranges (*1-2 tablets*) | frequency (*twice daily*), duration (*5 days*), route |
| SYMPTOM | patient-experienced or observed signs/symptoms (*fever, chest pain, swelling*) | diseases, lab values (*Hb 9.1*) |
| PATIENT | the patient's personal name (first, last or full) | clinician names, family members' names, titles (*Mr.*) |

## Boundary rules

1. Take the **longest meaningful span**: *type 2 diabetes mellitus*, not *diabetes*; *community-acquired
   pneumonia*, not *pneumonia*.
2. Include modifiers that change the concept (*productive cough*, *severe asthma*) but not temporal or
   severity words that are separate (*worsening* in *"worsening cough"* is excluded).
3. Do not include articles, possessives or trailing punctuation.
4. Coordinated entities are annotated separately when possible: *[nausea](SYMPTOM) and [vomiting](SYMPTOM)*.
5. A drug and its dose are two entities: *[ibuprofen](MEDICATION) [400 mg](DOSAGE)*.

## Context rules

* `neg`: explicitly absent (*denies, no, without, negative for, ruled out*).
* `fam`: attributed to a relative (*mother had breast cancer*).
* `hyp`: possible, suspected, conditional or future (*rule out sepsis*, *return if fever develops*).
* Otherwise leave context empty (present / historical).

## Hard subset

Notes 101-150 (after the `# ---- hard subset` marker) deliberately contain brand names, out-of-lexicon
terms, misspellings, lowercase text and abbreviations. Annotate the *intended* entity even if misspelled
(*[ibuprophen](MEDICATION)*).

## Agreement

We doubly annotated 60 notes (40 core + 20 hard; `data/gold/iaa_subset_raw.txt`). Annotator A is the
author of these guidelines; annotator B is an **independent AI annotator** working blind from this
document only (`gold_annotations_B.txt`). Measured agreement (`results/iaa.json`): token-level Cohen's
kappa **0.996**, entity-level F1 **0.997**, context kappa on matched entities **0.896**.

**This is AI-vs-author agreement, not human inter-annotator agreement.** The numbers are inflated:
notes are short, annotator A wrote the guidelines, and annotator B is a similar model family. A human
second pass via `data/gold/label_studio/` remains future work; until then, treat gold-set comparisons
of 1-2 F1 points as non-significant.

### Guideline ambiguities reported by annotator B (proposed rules)

| # | Ambiguity | Proposed rule |
|---|---|---|
| (a) | Symptoms with locations (*numbness in both legs*, *chest pain radiating to the left arm*) | Annotate the **core symptom only** (*numbness*, *chest pain*); location phrases are not part of the span unless they change the concept (e.g. *leg swelling*). |
| (b) | Severity words (*severe back pain* vs the *severe asthma* example) | Include severity only when it is part of a named condition (*severe asthma* as DISEASE modifier). For symptoms, exclude standalone severity (*severe* in *severe back pain*). |
| (c) | Negated drugs (*avoid ibuprofen*) | Tag the drug as MEDICATION with context `neg` (same as *denies / no / without*). |
| (d) | Planned treatments (*Keytruda was planned*; *Plan: azithromycin*) | *was planned* / *would start* / conditional plans → MEDICATION with `hyp`. Imperative plan lines after a confirmed diagnosis (*Plan: azithromycin*) → affirmed (no context). |
| (e) | *likely X* / *suspected X* / *possible X* | Always `hyp` on the entity. |
| (f) | *erythema nodosum* as SYMPTOM vs DISEASE | Prefer **SYMPTOM** when listed among presenting signs; **DISEASE** only when used as a standalone diagnosis. |
| (g) | Do dosages inherit their drug's context? | Yes: if the drug is `neg`/`hyp`/`fam`, the linked DOSAGE gets the same context. |
| (h) | *two tablets* / *1-2 tablets* without a unit abbreviation | Count as DOSAGE (amount + unit word); frequency/duration still excluded. |

## Agreement protocol

1. Both annotators label the IAA subset independently (Label Studio config: `data/gold/label_studio/`).
2. Compute token-level Cohen's kappa and entity-level F1 between annotators (`src.data.gold.agreement`).
3. Discuss disagreements, update these guidelines, then adjudicate the final gold file.
