# 04 - Level 4 (advanced): biomedical transformers, LoRA and QLoRA

> Notebook: `notebooks/L4_transformers.ipynb`. Code: `src/models/transformer_ner.py`,
> Kaggle jobs `kaggle/train_transformers.py`, `kaggle/train_peft_research.py`.

## 1. Intuition

A transformer reads the whole sentence at once and builds a representation of every word *in context*:
*"cold"* in *"caught a cold"* and *"cold extremities"* get different vectors. Pre-training on billions of
words teaches general language; **domain pre-training** on PubMed or clinical notes teaches that
*"-mab"* words are antibodies and *"HTN"* is a disease. Fine-tuning then only has to learn our five labels.

## 2. Theory in brief

**Self-attention.** For token representations X, compute queries Q = XW_Q, keys K = XW_K, values V = XW_V and

$$\text{Attention}(Q,K,V) = \text{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}\Big) V$$

Each token mixes information from every other token, weighted by relevance; multiple heads and layers
stack this. A token-classification head (a linear layer) maps each final vector to 11 BIO logits.

**Subword alignment.** WordPiece splits *"hydroxychloroquine"* into *hydroxy ##ch ##lor ##oquine*. We label
only the **first** sub-token of each word and give the rest label -100 (ignored by the loss); at inference
the first sub-token's prediction is the word's tag (`encode()`; tested in `tests/test_models_context.py`).

**Models compared**

| Model | Pre-training data | Vocab | Notes |
|---|---|---|---|
| `bert-base-cased` | Wikipedia + books | general, cased | the control |
| BioBERT v1.2 | BERT + PubMed abstracts / PMC | general vocab | continued pre-training |
| PubMedBERT (BiomedBERT) | PubMed from scratch | biomedical, uncased | Gu et al., 2021 |
| BioClinical ModernBERT | PubMed + clinical notes (MIMIC) on ModernBERT | 8k context, RoPE, FlashAttention | Sounack et al., 2025 |

**LoRA** (Hu et al., 2022). Freeze the pretrained weight W (d x k) and learn a low-rank update:
W' = W + (alpha / r) B A with B (d x r), A (r x k), r << d. With r = 8 on the attention query/value
matrices, PubMedBERT trains **0.3M parameters instead of 109M** (0.28%).

**QLoRA** (Dettmers et al., 2023). Additionally store the frozen W in 4-bit NormalFloat (NF4) with double
quantisation; compute in fp16. Memory for the base model drops roughly 4x.

**Multi-corpus training** (after Multi-BIONER). Our corpora annotate different types: BC5CDR has no symptoms,
MACCROBAT no patient names. A single head trained on the union learns *"fever is O"* from BC5CDR sentences.
A **multi-head** model shares the encoder but has one classifier per corpus; at test time we either merge
heads by confidence or **route** to the head of the matching corpus.

## 3. Training recipe (identical for all models)

AdamW, linear warm-up (10%) and decay, lr 3e-5 (5e-5 for ModernBERT; 5e-4 for LoRA/QLoRA), batch 16,
max length 192 sub-tokens, 3 epochs (5 for PEFT), fp16 autocast, gradient clipping 1.0; the best epoch is
chosen by dev F1. Three seeds (13, 21, 42) on a Kaggle T4.

## 4. Results

**Backbones** (strict F1, mean ± std over 3 seeds):

| Model | MACCROBAT | BC5CDR | NCBI | Gold | Gold hard | Train time | Sent/s (T4) |
|---|---|---|---|---|---|---|---|
| BERT-base (cased) | 0.588 ± 0.011 | 0.835 ± 0.003 | 0.575 ± 0.016 | 0.876 ± 0.008 | 0.751 | 3.1 min | 631 |
| BioBERT | 0.631 ± 0.007 | 0.862 ± 0.001 | 0.632 ± 0.010 | 0.893 ± 0.007 | 0.815 | 3.1 min | 626 |
| **PubMedBERT** | **0.656 ± 0.006** | **0.879 ± 0.001** | **0.702 ± 0.003** | **0.922 ± 0.006** | 0.853 | 2.7 min | 742 |
| BioClinical ModernBERT | 0.629 ± 0.007 | 0.854 ± 0.001 | 0.620 ± 0.007 | 0.914 ± 0.002 | 0.827 | 5.3 min | 345 |

* Domain pre-training matters: +6.8 points on MACCROBAT and +12.7 on NCBI from BERT-base to PubMedBERT.
* A biomedical **vocabulary** (PubMedBERT) beats continued pre-training with a general vocabulary (BioBERT).
* BioClinical ModernBERT, despite clinical-note pre-training, is slightly behind PubMedBERT on these
  sentence-level tasks; its strengths (8k context, speed with FlashAttention) do not show on short
  sentences on a T4, and it is the most over-confident model before calibration (see [06](06_research_experiments.md)).
* Gains are much larger than seed noise (std <= 0.016).

**Full fine-tuning vs LoRA vs QLoRA** (PubMedBERT, 100% of data unless noted):

| Method | Trainable params | Peak GPU memory | MACCROBAT | BC5CDR | Gold |
|---|---|---|---|---|---|
| Full FT | 108.9M | 4.4 GB | 0.651 | 0.879 | 0.923 |
| LoRA r4 | 0.16M | 2.5 GB | 0.613 | 0.849 | 0.908 |
| LoRA r8 | 0.30M (0.28%) | 2.6 GB | 0.615 | 0.857 | 0.921 |
| LoRA r16 | 0.60M | 2.5 GB | 0.642 | 0.867 | 0.911 |
| QLoRA r8 | **0.30M (0.28%)** | **1.7 GB** | 0.638 | 0.863 | **0.934** |
| QLoRA r8, 10% data | 0.30M | 1.4 GB | 0.551 | 0.791 | 0.879 |

QLoRA keeps 98% of full fine-tuning F1 on real corpora with 0.3% of the trainable parameters and ~40% of
the memory, which is what makes 7B-parameter LLM tuning feasible on the same GPU in [05](05_gliner_and_llms.md).
(The QLoRA "total parameters" count in the main table is lower because 4-bit weights are packed two per byte.)

**Multi-corpus heads**: confidence-merged heads collapse on MACCROBAT (0.317) because the BC5CDR and
synthetic heads are confidently wrong on clinical text; **routing** to the matching head recovers 0.634 and
gives the best synthetic score (0.981). Training on MACCROBAT alone gives 0.679 on MACCROBAT - the extra
corpora help other test sets but slightly dilute clinical performance (see the cross-corpus matrix in 06).

## 5. Pitfalls

* Forgetting `is_split_into_words=True` or labelling every sub-token (inflates loss for long words).
* Truncation: sub-tokens beyond `max_length` get no prediction; we default those words to `O`.
* Cased vs uncased: cased BERT-base drops to 0.0 F1 on ALL-CAPS text; uncased PubMedBERT is unaffected
  (robustness study in 06).
* LoRA needs a ~10x higher learning rate than full fine-tuning.
* QLoRA on a T4: no bf16, so compute in fp16 and keep the classifier head in full precision
  (`llm_int8_skip_modules=["classifier"]`).
* Library drift: peft >= 0.18 refuses Kaggle's torchao 0.10; we disable the torchao dispatch (see
  `build_model`).

## 6. Exercises

1. Label *all* sub-tokens instead of the first and compare strict F1.
2. Train LoRA on the key and output projections as well (`target_modules`) and compare with r = 16 on
   query/value only. Which is the better use of parameters?
3. Fine-tune PubMedBERT on MACCROBAT only, then on MACCROBAT + synthetic. Does synthetic data help
   MACCROBAT? Compare with the synthetic-mix curve in 06.

## Further reading

Vaswani et al. (2017); Devlin et al. (2019) BERT; Lee et al. (2020) BioBERT; Gu et al. (2021) PubMedBERT;
Sounack et al. (2025) BioClinical ModernBERT (arXiv:2506.10896); Hu et al. (2022) LoRA; Dettmers et al.
(2023) QLoRA.
