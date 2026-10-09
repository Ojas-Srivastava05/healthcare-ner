# 05 - Open-vocabulary NER with GLiNER

> Notebook: `notebooks/05_gliner.ipynb`. Code: `src/models/gliner_ner.py`. Kaggle job: `kaggle/train_gliner.py`.

## 1. Intuition

The CRF, BiLSTM-CRF and transformer taggers learn a **fixed label set**: the output layer has exactly 11 BIO classes, and adding a new type
(say, PROCEDURE) means relabelling data and retraining. GLiNER removes that restriction.

GLiNER reads the entity *names* ("disease", "drug", "dosage") as text and asks, for every candidate span,
"how well does this span match this label description?". New types can be requested at inference time. It is a
small **encoder** model (BERT/DeBERTa-sized, 0.2-0.5B parameters) that scores spans; it does not generate text
and runs locally like any other classifier.

## 2. Architecture (Zaratiana et al., 2024)

1. Concatenate label prompts and the sentence: `[ENT] disease [ENT] drug ... [SEP] Pt denies chest pain ...`.
2. A bidirectional encoder produces token embeddings; the `[ENT]` token embeddings become **label embeddings** **q**_c.
3. Every span (i, j) up to length L gets a **span embedding** **s**_ij = FFN([h_i ; h_j]).
4. Score: p(span ij is type c) = σ(**s**_ij · **q**_c). Keep spans above a threshold (0.4 here), then greedy
   decoding removes overlaps (`flat_ner=True`).

Training uses binary cross-entropy over all (span, label) pairs, so the model learns a *matching* function, not
a fixed classifier. **GLiNER-BioMed** (Yazdani et al., *Bioinformatics* 2026) is GLiNER pre-trained on a large
biomedical corpus (whose labels its authors produced with an LLM; we only download the released encoder weights).
The **bi-encoder** variant encodes labels and text separately, so label embeddings can be cached.

## 3. Label prompts matter

We map our schema to natural-language prompts (`LABEL_TEXT`): DISEASE -> *disease*, MEDICATION -> *drug*,
DOSAGE -> *dosage*, SYMPTOM -> *symptom*, PATIENT -> *patient name*. "drug" works better than "medication"
because biomedical pre-training data uses it more; "patient name" avoids tagging "the patient".

## 4. Few-shot fine-tuning

`few_shot_finetune` samples k sentences balanced across sources (`sample_few_shot`) and fine-tunes with a very
small learning rate (5e-6 encoder, 1e-5 for the span/label layers) for 60-250 steps, so the model adapts to our
annotation conventions without forgetting its pre-training.

## 5. Results (strict F1)

| GLiNER-BioMed | MACCROBAT | BC5CDR | NCBI | Synthetic | Gold | Sent/s |
|---|---|---|---|---|---|---|
| base, zero-shot | 0.349 | 0.662 | 0.551 | 0.924 | 0.893 | 149 |
| bi-base, zero-shot | 0.423 | 0.675 | **0.666** | 0.953 | 0.930 | 132 |
| large, zero-shot | 0.349 | 0.670 | 0.577 | 0.918 | 0.888 | 44 |
| base, 10-shot (seeds 13 / 21) | 0.393 / 0.450 | 0.739 / 0.737 | 0.639 / 0.617 | 0.953 / 0.948 | 0.932 / 0.941 | 147 |
| base, 50-shot | 0.447 | 0.766 | 0.614 | 0.959 | 0.942 | 143 |
| base, 100-shot (seeds 13 / 21) | 0.478 / 0.496 | 0.781 / 0.783 | 0.601 / 0.627 | 0.977 / 0.968 | 0.925 / 0.946 | 143 |
| bi-base, 50-shot | **0.498** | 0.784 | 0.660 | 0.954 | 0.939 | 129 |
| bi-base, 100-shot | 0.490 | **0.796** | 0.632 | 0.967 | 0.924 | 126 |
| *PubMedBERT, 11k sentences (fully supervised)* | *0.656* | *0.879* | *0.702* | *0.967* | *0.922* | *742* |

* **Zero-shot is already useful on clinical-style notes**: 0.93 on the gold notes and 0.90 on the hard subset -
  better than every supervised model on the hard subset, because it was never tied to our training lexicons.
* **Real case reports are the hardest**: 0.42 zero-shot on MACCROBAT, whose annotators label long, vague
  symptom spans that do not match the everyday meaning of "symptom".
* **A few examples teach the conventions**: 100 sentences lift MACCROBAT from 0.35 to 0.48-0.50 and BC5CDR
  from 0.66 to 0.78. Gains flatten between 50 and 100 shots.
* **Bigger is not better**: the large model is 3x slower and no more accurate zero-shot.
* **Seed variance is large at k = 10** (0.39 vs 0.45 on MACCROBAT): which 10 sentences you label matters.
* With 11k labelled sentences, the supervised encoder is still clearly better; GLiNER is the tool for the
  *low-data* regime (see the data-efficiency curve in `docs/06_research_experiments.md`).

## 6. Pitfalls

* Threshold: 0.4 balances precision and recall here; tune it on dev for a new domain.
* Text reconstruction: GLiNER works on characters; we join tokens with spaces and map character offsets back to
  tokens - mismatched tokenisation silently drops entities.
* Span length: GLiNER only scores spans up to a maximum width (12 tokens by default); very long MACCROBAT
  symptom spans can never be predicted.

## 7. Exercises

1. Add a new type at inference ("procedure", "lab test") on `EXAMPLE_NOTE`. Which spans appear?
2. Change the threshold from 0.4 to 0.2 and 0.6. Plot precision and recall on the gold set.
3. Compare label prompts "drug" vs "medication" vs "medicine" zero-shot. How much does wording matter?

## Further reading

Zaratiana et al. (2024) *GLiNER: generalist model for NER using bidirectional transformer*;
Yazdani et al. (2026) *GLiNER-BioMed*.
