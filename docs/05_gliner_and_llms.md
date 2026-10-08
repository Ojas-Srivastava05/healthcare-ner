# 05 - Level 5 (2024-2026): open-vocabulary NER with GLiNER, and generative NER with LLMs

> Notebook: `notebooks/L5_gliner_llm.ipynb`. Code: `src/models/gliner_ner.py`, `src/models/llm_ner.py`.
> Kaggle jobs: `kaggle/train_gliner.py`, `kaggle/train_llm.py`.

## 1. Intuition

Levels 2-4 learn a **fixed label set**: the output layer has exactly 11 BIO classes, and adding a new type
(say, PROCEDURE) means relabelling data and retraining. Level 5 removes that restriction.

* **GLiNER** reads the entity *names* ("disease", "drug", "dosage") as text and asks, for every candidate
  span, "how well does this span match this label description?". New types can be requested at inference.
* **LLMs** treat NER as text generation: give the model instructions and a sentence, and it writes the
  entities as JSON. They know a lot of medicine from pre-training, but they are slow, and getting **exact
  boundaries** right is hard for them.

## 2. GLiNER

### 2.1 Architecture (Zaratiana et al., 2024)

1. Concatenate label prompts and the sentence: `[ENT] disease [ENT] drug ... [SEP] Pt denies chest pain ...`.
2. A bidirectional encoder (DeBERTa / BERT) produces token embeddings; the `[ENT]` token embeddings become
   **label embeddings** **q**_c.
3. Every span (i, j) up to length L gets a **span embedding** **s**_ij = FFN([h_i ; h_j]).
4. Score: p(span ij is type c) = σ(**s**_ij · **q**_c). Keep spans above a threshold (0.4 here), then greedy
   decoding removes overlaps (`flat_ner=True`).

Training uses binary cross-entropy over all (span, label) pairs, so the model learns a *matching* function, not
a fixed classifier. **GLiNER-BioMed** (Yazdani et al., *Bioinformatics* 2026) pre-trains this on large
LLM-annotated biomedical corpora. The **bi-encoder** variant encodes labels and text separately (labels can be
cached; scales to many types).

### 2.2 Label prompts matter

We map our schema to natural-language prompts (`LABEL_TEXT`): DISEASE -> *disease*, MEDICATION -> *drug*,
DOSAGE -> *dosage*, SYMPTOM -> *symptom*, PATIENT -> *patient name*. "drug" works better than "medication"
because biomedical pre-training data uses it more; "patient name" avoids tagging "the patient".

### 2.3 Few-shot fine-tuning

`few_shot_finetune` samples k sentences balanced across sources (`sample_few_shot`) and fine-tunes with a very
small learning rate (5e-6 encoder, 1e-5 for the span/label layers) for 60-250 steps, so the model adapts to our
annotation conventions without forgetting its pre-training.

### 2.4 Results (strict F1)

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
| *PubMedBERT, 11k sentences (Level 4)* | *0.656* | *0.879* | *0.702* | *0.967* | *0.922* | *742* |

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

## 3. LLMs for NER

### 3.1 Formulations

| Formulation | Output | Pros | Cons |
|---|---|---|---|
| Token tagging by prompt | one tag per token | aligns trivially | LLMs miscount tokens |
| Inline markup | `<DISEASE>flu</DISEASE>` | keeps context | must reproduce the text exactly |
| **Entity list (JSON)** (ours) | `{"DISEASE": ["influenza"], ...}` | short, robust to parse | must align strings back to tokens |

We use the JSON list (`build_prompt`, `parse_answer`). `align` maps each returned string to the first unused
case-insensitive token match in the sentence; strings that do not occur are dropped (hallucination filter).

### 3.2 Model and settings

* **Qwen2.5-7B-Instruct** (Llama 3.1 8B is gated; Qwen2.5 is the open fallback named in the plan), loaded in
  4-bit NF4 with fp16 compute on one T4.
* **Zero-shot**: system prompt with entity definitions (`DEFINITIONS`) and the JSON format.
* **5-shot**: plus five balanced examples from the training set (`few_shot_examples`).
* **QLoRA tuning** (`qlora_tune`, after NERLlama3.1): LoRA r = 16 on q/k/v/o projections, lr 2e-4, effective
  batch 16, 3,000 balanced training sentences, 1 epoch, loss only on the answer tokens.
* **Self-consistency**: sample 5 answers at temperature 0.7 and keep entities proposed by at least 3.
* Evaluated on a fixed random subset of 200 sentences per test set (seed 0; all 150 gold notes) for cost; the
  same subset is used for every LLM variant, and the CRF, PubMedBERT and GLiNER are re-scored on it for a fair
  comparison (`results/llm_subset_table.md`). Self-consistency uses 100 sentences per set.

### 3.3 Results (strict F1 on the 200-sentence subsets)

Same random sample for every row (200 sentences per test set, all 150 gold notes; SC5 uses 100).
Full file: [`results/llm_subset_table.md`](../results/llm_subset_table.md).

| Model | MACCROBAT | BC5CDR | NCBI | Synthetic | Gold | Sent/s (T4) |
|---|---|---|---|---|---|---|
| L2 CRF | 0.538 | 0.791 | 0.418 | 0.860 | 0.855 | 4,428 (CPU) |
| L4 PubMedBERT | **0.686** | **0.879** | **0.739** | 0.960 | 0.923 | 742 |
| L5 GLiNER-BioMed-bi zero-shot | 0.471 | 0.683 | 0.707 | 0.946 | 0.930 | 132 |
| L5 GLiNER-BioMed 100-shot | 0.537 | 0.766 | 0.617 | 0.971 | 0.925 | 143 |
| L5 Qwen2.5-7B zero-shot | 0.334 | 0.513 | 0.584 | 0.800 | 0.778 | 0.93 |
| L5 Qwen2.5-7B 5-shot | 0.458 | 0.510 | 0.486 | 0.919 | 0.905 | 0.45 |
| L5 Qwen2.5-7B QLoRA | 0.642 | 0.766 | 0.608 | **0.964** | 0.943 | 0.72 |
| L5 Qwen2.5-7B QLoRA + SC5 | 0.634 | 0.763 | 0.661 | 0.963 | **0.959** | 0.26 |

* Zero-shot trails every supervised encoder; 5-shot helps gold (0.78 -> 0.91) and MACCROBAT (0.33 -> 0.46)
  but not BC5CDR/NCBI, where corpus conventions dominate.
* **QLoRA closes most of the gap with PubMedBERT on MACCROBAT** (0.642 vs 0.686) and beats it on gold
  (0.943), at ~0.7 sent/s vs 742 - roughly **1,000x slower**.
* Self-consistency (SC5) helps NCBI (+5) and gold (+1.6) but not MACCROBAT/BC5CDR, and drops to 0.26 sent/s.

### 3.4 Why LLMs struggle with token-level NER

* **Boundaries**: the model writes "chest pain radiating to the left arm" when the guideline wants "chest pain";
  strict F1 punishes every such near-miss (compare strict vs partial F1).
* **Convention mismatch**: corpus-specific rules (BC5CDR tags *cocaine* as a Chemical, MACCROBAT tags
  *general anaesthesia* as a Medication) are not in the prompt; fine-tuning teaches them, prompting cannot.
* **Generation cost**: hundreds of output tokens per sentence; 2-3 orders of magnitude slower than an encoder.
* **Hallucination and duplication**: entities not in the text, or the same mention reported twice - handled by
  alignment, but each is a lost or wrong prediction.

These match the 2025 findings (*LLMs Struggle in Token-Level Clinical NER*; arXiv:2510.08902): instruction-tuned
LLMs trail supervised encoders on exact-match NER, while QLoRA tuning narrows the gap.

### 3.5 LLMs as data generators

LLMs are better used *offline*: we prompt the same model to write varied clinical notes
(`generate_notes`, `NOTE_PROMPT`), annotate them with two agreeing encoders and keep only confident, agreed
sentences (`src/data/generate_llm_synthetic.py`). See `docs/06_research_experiments.md` for whether these notes
beat template notes.

## 4. Pitfalls

* GLiNER threshold: 0.4 balances precision and recall here; tune it on dev for a new domain.
* Text reconstruction: GLiNER works on characters; we join tokens with spaces and map character offsets back to
  tokens - mismatched tokenisation silently drops entities.
* LLM output parsing must tolerate malformed JSON (`parse_answer` falls back to regex).
* Never compare an LLM evaluated on a subset with a model evaluated on the full test set - re-score both on
  the same subset.

## 5. Exercises

1. Add a new type at inference with GLiNER ("procedure", "lab test") on `EXAMPLE_NOTE`. Which spans appear?
2. Change GLiNER's threshold from 0.4 to 0.2 and 0.6. Plot precision and recall on the gold set.
3. Replace the JSON-list prompt with inline markup. Does boundary accuracy improve?
4. Compute partial F1 for the zero-shot LLM. How much of its strict-F1 gap is boundaries?

## Further reading

Zaratiana et al. (2024) *GLiNER*; Yazdani et al. (2026) *GLiNER-BioMed*; Zhou et al. (2024) *UniversalNER*;
Wang et al. (2023) *GPT-NER*; NERLlama3.1 (J. Biomed. Inform. 2025); Dettmers et al. (2023) *QLoRA*;
Wang et al. (2023) *Self-consistency improves chain of thought reasoning*.
