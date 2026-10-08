# 01 - Level 1 (basic): rules, dictionaries and off-the-shelf toolkits

> Notebook: `notebooks/L1_rules.ipynb`. Code: `src/models/rules.py`, `src/models/toolkits.py`.

## 1. Intuition

Before training anything, ask: *how far can a list of drug names and a regular expression for doses get
us?* Rules are transparent, need no labelled data and are often what hospitals actually deploy first.
They are also the baseline every learned model must beat.

## 2. What we built

* **Regex for dosages** - a number, optional range or decimal, then a unit (`mg`, `mcg`, `g`, `mL`,
  `units`, `puffs`, `mg/kg`, ...): `400 mg`, `0.5-1 g`, `2 puffs`.
* **spaCy `EntityRuler` with dictionaries** - phrase patterns (case-insensitive) for ~100 drugs,
  ~90 diseases and ~70 symptoms from `src/data/lexicons.py`.
* **Patient-name heuristic** - title-case words after cues such as *Mr.*, *Mrs.*, *patient*, or before
  *was admitted*, *presented*.
* **Train dictionary variant** - add every mention seen at least twice in the training data. This is the
  "cheap supervised" rule system: it uses labels, but only to build a list.
* **scispaCy `en_ner_bc5cdr_md`** (Neumann et al., 2019) - a CNN tagger trained on BC5CDR (diseases and
  chemicals).
* **HunFlair2** (Sänger et al., 2024) - Flair-based tagger trained on 30+ biomedical corpora.
* **Microsoft Presidio** - spaCy NER plus pattern recognisers for PHI; we use only its PERSON output as
  `PATIENT`.
* **Toolkit combo** - scispaCy for diseases/chemicals, rules for dosages and Presidio for names.

## 3. Results (strict F1)

| Model | MACCROBAT | BC5CDR | NCBI | Gold | Gold hard | Sent/s |
|---|---|---|---|---|---|---|
| Rules (lexicon) | 0.218 | 0.229 | 0.105 | 0.850 | 0.490 | 10,828 |
| Rules (+train dictionary) | 0.389 | 0.628 | 0.177 | 0.856 | 0.542 | 3,276 |
| scispaCy bc5cdr_md | 0.275 | 0.836 | 0.546 | 0.393 | 0.313 | 302 |
| HunFlair2 | 0.310 | **0.875** | **0.949** | 0.469 | - | 67 |
| Toolkit combo | 0.283 | 0.829 | 0.535 | 0.653 | 0.576 | 128 |

What the numbers teach:

* **Lexicon rules collapse on real text** (0.22 on MACCROBAT) but look excellent on our gold notes
  (0.85). The gold core notes were written with common terms that happen to be in the lexicon; on the
  50 hard notes (brand names, typos, lowercase) the same rules fall to 0.49. A dictionary measures
  *coverage of your list*, not understanding.
* **scispaCy is strong in-domain** (0.84 on BC5CDR, the corpus it was trained on) and weak elsewhere:
  0.28 on clinical case reports, partly because it was never taught symptoms or dosages.
* **HunFlair2** (trained on 30+ biomedical corpora) leads the toolkit baselines on abstracts (0.875 BC5CDR,
  0.949 NCBI) but only 0.31 on MACCROBAT case reports and 0.47 on our gold notes - the same corpus-bound
  pattern as scispaCy, at ~67 sent/s. **Caveat:** NCBI-disease and BC5CDR are among HunFlair2's own
  training corpora, so its NCBI and BC5CDR scores are most likely not held-out and should not be compared with
  our models (which never train on NCBI). Its MACCROBAT and gold scores are the fair comparison.
* **Precision vs recall**: dictionary rules have high precision and low recall; add a term and recall
  goes up, but so do false positives (*"cold"* the disease vs *"cold"* the temperature).

## 4. Pitfalls

* Dictionaries need maintenance - new drugs, brand names, misspellings, abbreviations.
* Longest-match conflicts: *"breast cancer"* vs *"cancer"*; the ruler must prefer longer spans.
* Case and tokenisation: `400mg` vs `400 mg`; our tokenizer splits digits from letters.
* Presidio flags any person-like name, including eponyms (*Parkinson*, *Graves*), which hurts clinical
  utility when used for de-identification (see [07](07_clinical_context.md)).

## 5. Exercises

1. Add five brand names (Tylenol, Advil, Lasix, Coumadin, Zestril) to the lexicon and re-run
   `python -m src.models.rules`. How much does gold-hard F1 change? What about MACCROBAT?
2. Write a regex for frequencies (*q6h*, *b.i.d.*, *twice daily*). Where does it fail?
3. Why is the train-dictionary variant still far below the CRF on MACCROBAT, even though it saw the
   same labels?

## Further reading

* Neumann et al. (2019), *ScispaCy: fast and robust models for biomedical NLP*.
* Sänger et al. (2024), *HunFlair2 in a cross-corpus evaluation of biomedical NER and normalization tools*.
* Microsoft Presidio documentation; Eyre et al. (2021), *medspaCy*.
