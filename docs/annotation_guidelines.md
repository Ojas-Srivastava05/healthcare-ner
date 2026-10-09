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

## Agreement protocol

Inter-annotator agreement has not been measured yet: it needs a second human annotator.
`python -m src.data.gold` writes the 60-note overlap subset (40 core + 20 hard) to `data/gold/iaa_subset_raw.txt`.

1. A second human annotator labels the overlap subset independently (Label Studio config: `data/gold/label_studio/`).
2. Compute token-level Cohen's kappa and entity-level F1 between annotators (`src.data.gold.agreement`).
3. Discuss disagreements, update these guidelines, then adjudicate the final gold file.
