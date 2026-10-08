# 02 - Level 2 (classical ML): Conditional Random Fields

> Notebook: `notebooks/L2_crf.ipynb`. Code: `src/models/crf_model.py`.

## 1. Intuition

A CRF learns from labelled data which **clues** predict each tag ("ends in *-olol* -> probably a drug",
"previous word is *denies* -> next word is probably a symptom") *and* which **tag sequences** are
plausible (`B-DOSAGE` is often followed by `I-DOSAGE`, never by `I-DISEASE`). Instead of tagging each word
independently, it picks the best *whole sequence*.

## 2. Theory

A linear-chain CRF (Lafferty et al., 2001) defines the probability of a tag sequence **y** given tokens **x**:

$$p(\mathbf y \mid \mathbf x) = \frac{1}{Z(\mathbf x)} \exp\Big(\sum_{t=1}^{T} \big[\mathbf w^\top \mathbf f(y_t, \mathbf x, t) + A_{y_{t-1}, y_t}\big]\Big)$$

* **f** are binary *state features* of the current tag and the input (e.g. `w.suffix3=nol & y=B-MEDICATION`).
* **A** is the *transition* matrix: a learned score for every pair of consecutive tags.
* **Z(x)** sums over all possible sequences; the forward algorithm computes it in O(T·L²).
* **Training** maximises log-likelihood with L1 (c1) and L2 (c2) penalties (L-BFGS in CRFsuite).
* **Decoding** uses the **Viterbi** algorithm: dynamic programming over tags gives the best sequence in
  O(T·L²) instead of trying all L^T sequences.

## 3. Features (`token_features`)

* word identity (lower-cased), shape (`Xxxx`, `dd.d`), prefix/suffix of length 2-4;
* drug and disease suffix flags (*-mab, -nib, -olol, -pril, -sartan, -itis, -emia, -oma*);
* is-number, has-unit, is-uppercase, is-title, has-hyphen;
* lexicon membership (drug / disease / symptom lists);
* the same features for a ±2 token window, plus the bigram of the previous and current word.

## 4. Results

| Model | MACCROBAT | BC5CDR | NCBI | Gold | Gold hard | Params | Sent/s (CPU) |
|---|---|---|---|---|---|---|---|
| Rules + train dict | 0.389 | 0.628 | 0.177 | 0.856 | 0.542 | - | 3,276 |
| **CRF** | **0.470** | 0.790 | 0.417 | 0.855 | 0.654 | 67k features | **4,428** |

The CRF more than doubles lexicon-rule F1 on real clinical text and runs at thousands of sentences per
second on a laptop CPU. Its data-efficiency curve (1% / 10% / 50% / 100% of training data:
0.21 / 0.33 / 0.47 / 0.47 on MACCROBAT) flattens early: once common words are covered, hand-made
features cannot capture more.

**Feature importance** (`results/crf_features.json`, `results/figures/crf_feature_importance.png`):
the strongest MEDICATION features are suffixes *-nol, -dol, -lol, -ine, -ide, -ban* and the generic
drug-suffix flag; DOSAGE relies on the digit shape `d.d`; SYMPTOM picks up context such as *"denies"* in
the previous word. Clinically sensible features are a good sign the model learned real patterns.

## 5. Pitfalls

* Feature engineering is manual and domain-specific; porting to a new language or specialty means
  rewriting it.
* Sparse word-identity features do not generalise to unseen words (recall on unseen MACCROBAT
  mentions is much lower than on seen ones - see `results/figures/seen_unseen.png`).
* Very large feature sets overfit; tune c1/c2 on dev.

## 6. Exercises

1. Remove the lexicon features and retrain. Which entity type loses the most F1?
2. Inspect the transition matrix (`crf.transition_features_`). Which transitions have the most negative
   weights, and why?
3. Implement Viterbi for a 3-tag toy example by hand and check it against `sklearn_crfsuite`.

## Further reading

* Lafferty, McCallum & Pereira (2001), *Conditional random fields*.
* Sutton & McCallum (2012), *An introduction to conditional random fields*.
* Okazaki (2007), *CRFsuite*.
