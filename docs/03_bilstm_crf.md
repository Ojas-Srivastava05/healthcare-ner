# 03 - Level 3 (deep learning): BiLSTM-CRF with character features

> Notebook: `notebooks/L3_bilstm.ipynb`. Code: `src/models/bilstm_crf.py`. Kaggle job: `kaggle/train_bilstm.py`.

## 1. Intuition

The CRF of Level 2 needs a human to decide which clues matter (suffix *-olol*, word shape `d.d`). A neural network
can **learn its own features**:

* a **character CNN** learns sub-word clues (drug suffixes, units, capitalisation) for every word, including words
  never seen in training;
* **word embeddings** place similar words close together (*ibuprofen* near *naproxen*), so knowledge transfers
  between them;
* a **bidirectional LSTM** reads the sentence left-to-right and right-to-left, so each word's representation
  knows its context (*"denies ___"*);
* a **CRF layer** on top keeps the structured decoding of Level 2 (no `I-DOSAGE` after `B-DISEASE`).

This is the architecture of Lample et al. (2016) and Ma & Hovy (2016), which was state of the art for NER until
BERT.

## 2. Architecture (`BiLSTMCRF`)

```
word ids ──► word embedding (100-d, optionally pre-trained) ─┐
                                                              ├─► concat (150-d) ─► BiLSTM (2 x 100) ─► linear ─► CRF
characters ─► char embedding (30-d) ─► CNN (50 filters, k=3) ─► max-pool ─┘
```

* **Character CNN**: for word *w* with characters c_1..c_n, h = max_t ReLU(W * [e(c_{t-1}); e(c_t); e(c_{t+1})] + b).
  Max-pooling keeps the strongest response of each filter anywhere in the word, so a filter that fires on
  "-mab" works wherever the suffix appears.
* **BiLSTM**: h_t = [→LSTM(x_1..x_t) ; ←LSTM(x_t..x_T)]. LSTM gates (input, forget, output) let it carry
  information across long distances without vanishing gradients.
* **Emission scores**: E_t = W h_t gives a score for every tag at every position.
* **CRF**: score(**y**) = Σ_t (E_{t, y_t} + A_{y_{t-1}, y_t}); training minimises −log p(**y**|**x**) with the forward
  algorithm, decoding uses Viterbi - exactly as in Level 2, but on learned features (`pytorch-crf`).
* Dropout 0.5, Adam (lr 1e-3), 15 epochs, batch 32, best dev epoch kept.

## 3. Embedding ablation

Only the word-embedding initialisation changes; everything else is fixed (`--embedding`):

| Embedding | Trained on | Domain | Notes |
|---|---|---|---|
| `random` | nothing (learned from scratch) | - | lower bound |
| `word2vec` | our training sentences (skip-gram) | in-domain, tiny | ~11k sentences |
| `fasttext` | our training sentences | in-domain, tiny | sub-word n-grams handle unseen words |
| `glove` | Wikipedia + Gigaword (GloVe 6B, 100-d) | general | large but general vocabulary |
| `pubmed_w2v` | ~2M sentences of PubMed RCT abstracts | biomedical | large and in-domain (Chiu et al., 2016) |

## 4. Results (strict F1)

| Embedding | MACCROBAT | BC5CDR | NCBI | Gold | Params | Sent/s |
|---|---|---|---|---|---|---|
| random (3 seeds) | 0.513 ± 0.021 | 0.775 ± 0.022 | 0.375 ± 0.043 | 0.842 ± 0.017 | 9.6M | ~700 |
| word2vec (in-domain) | 0.533 | 0.762 | 0.362 | 0.814 | 9.6M | ~700 |
| fastText (in-domain) | 0.501 | 0.747 | 0.335 | 0.736 | 9.6M | ~700 |
| GloVe 6B | 0.556 | 0.817 | 0.502 | **0.908** | 9.6M | ~700 |
| **PubMed word2vec (3 seeds)** | **0.559 ± 0.009** | **0.823 ± 0.004** | **0.439 ± 0.025** | 0.838 ± 0.031 | 9.6M | 659 |

What the numbers teach:

* **Domain embeddings win on real corpora**: PubMed word2vec beats random by ~4.6 points on MACCROBAT and
  ~6.4 on NCBI; GloVe is close on MACCROBAT (0.556) and strongest on gold (0.908) because general English
  covers the short clinical-style notes well.
* **Tiny in-domain word2vec/fastText underperform** PubMed and even random on several sets - 11k training
  sentences are not enough to learn useful vectors from scratch.
* BiLSTM-CRF clears the CRF (0.470 / 0.790 / 0.417 on MACCROBAT / BC5CDR / NCBI) but still trails
  PubMedBERT (~0.66 / 0.88 / 0.70) by a wide margin: contextual subword encoders matter more than a
  character CNN on top of static embeddings.

## 5. Pitfalls

* **Vocabulary coverage**: an embedding only helps for words it contains - check the coverage printed in the log.
* **Sequence padding and masks**: the CRF must ignore padded positions (`mask=`), or the transition scores learn
  from padding.
* **Exploding gradients** in LSTMs: clip gradient norm (we clip at 5).
* **Seeds**: with small data, neural results vary by 1-2 points between seeds; report mean ± std.

## 6. Exercises

1. Remove the character CNN. Which entity type loses the most F1, and how does unseen-mention recall change?
2. Freeze the PubMed embeddings instead of fine-tuning them. Better or worse, and why?
3. Replace the CRF with a softmax layer. Count invalid tag sequences (e.g. `O` followed by `I-DOSAGE`) in the output.
4. Plot the 2-D t-SNE of the PubMed embeddings for 50 drugs and 50 diseases. Do they separate?

## Further reading

Huang, Xu & Yu (2015) *Bidirectional LSTM-CRF models for sequence tagging*; Lample et al. (2016) *Neural
architectures for NER*; Ma & Hovy (2016) *End-to-end sequence labeling via bi-directional LSTM-CNNs-CRF*;
Mikolov et al. (2013) *word2vec*; Pennington et al. (2014) *GloVe*; Bojanowski et al. (2017) *fastText*;
Chiu et al. (2016) *How to train good word embeddings for biomedical NLP*.
