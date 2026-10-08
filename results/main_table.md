| Model | MACCROBAT | BC5CDR | NCBI | Synthetic | Gold | Gold (hard) | Avg real | Params | Sent/s |
|---|---|---|---|---|---|---|---|---|---|
| L1 Rules (lexicon) | 0.218 | 0.229 | 0.105 | 0.936 | 0.850 | 0.490 | 0.184 | - | 10828 |
| L1 Rules (+train dictionary) | 0.389 | 0.628 | 0.177 | 0.906 | 0.856 | 0.542 | 0.398 | - | 3276 |
| L1 scispaCy bc5cdr_md | 0.275 | 0.836 | 0.546 | 0.482 | 0.393 | 0.313 | 0.553 | - | 302 |
| L1 HunFlair2 | 0.310 | 0.875* | 0.949* | 0.544 | 0.469 | 0.428 | 0.711* | - | 67 |
| L1 Toolkit combo | 0.283 | 0.829 | 0.535 | 0.720 | 0.653 | 0.576 | 0.549 | - | 128 |
| L2 CRF | 0.470 | 0.790 | 0.417 | 0.859 | 0.855 | 0.654 | 0.559 | 0.1M | 4428 |
| L3 BiLSTM-CRF (random emb.) | 0.513 ± 0.021 | 0.775 ± 0.022 | 0.375 ± 0.043 | 0.818 ± 0.021 | 0.842 ± 0.017 | 0.654 ± 0.030 | 0.554 | 1.6M | 642 |
| L3 BiLSTM-CRF (PubMed w2v) | 0.559 ± 0.009 | 0.823 ± 0.004 | 0.439 ± 0.025 | 0.905 ± 0.014 | 0.838 ± 0.031 | 0.640 ± 0.067 | 0.607 | 9.6M | 659 |
| L4 BERT-base | 0.588 ± 0.011 | 0.835 ± 0.003 | 0.575 ± 0.016 | 0.964 ± 0.011 | 0.876 ± 0.008 | 0.751 ± 0.024 | 0.666 | 107.7M | 631 |
| L4 BioBERT | 0.631 ± 0.007 | 0.862 ± 0.001 | 0.632 ± 0.010 | 0.952 ± 0.010 | 0.893 ± 0.007 | 0.815 ± 0.003 | 0.708 | 107.7M | 626 |
| L4 PubMedBERT | 0.656 ± 0.006 | 0.879 ± 0.001 | 0.702 ± 0.003 | 0.967 ± 0.003 | 0.922 ± 0.006 | 0.853 ± 0.011 | 0.746 | 108.9M | 742 |
| L4 BioClinical ModernBERT | 0.629 ± 0.007 | 0.854 ± 0.001 | 0.620 ± 0.007 | 0.956 ± 0.009 | 0.914 ± 0.002 | 0.827 ± 0.007 | 0.701 | 149.6M | 345 |
| L4 PubMedBERT LoRA r8 | 0.615 | 0.857 | 0.700 | 0.974 | 0.920 | 0.833 | 0.724 | 109.2M | 644 |
| L4 PubMedBERT QLoRA r8 | 0.638 | 0.863 | 0.699 | 0.976 | 0.934 | 0.876 | 0.734 | 66.7M | 547 |
| L4 PubMedBERT multi-head (merged) | 0.317 | 0.832 | 0.668 | 0.959 | 0.889 | 0.846 | 0.605 | 109.5M | 257 |
| L4 PubMedBERT multi-head (routed) | 0.634 | 0.862 | 0.702 | **0.981** | 0.924 | 0.844 | 0.733 | 109.5M | 257 |
| L5 GLiNER-BioMed zero-shot | 0.349 | 0.662 | 0.551 | 0.924 | 0.893 | 0.878 | 0.521 | 195.2M | 149 |
| L5 GLiNER-BioMed-bi zero-shot | 0.423 | 0.675 | 0.666 | 0.953 | 0.930 | **0.904** | 0.588 | 242.3M | 132 |
| L5 GLiNER-BioMed large zero-shot | 0.349 | 0.670 | 0.577 | 0.918 | 0.888 | 0.870 | 0.532 | 478.0M | 44 |
| L5 GLiNER-BioMed 100-shot | 0.478 | 0.781 | 0.601 | 0.977 | 0.925 | 0.858 | 0.620 | 195.2M | 143 |
| L5 GLiNER-BioMed-bi 100-shot | 0.490 | 0.796 | 0.632 | 0.967 | 0.924 | 0.870 | 0.639 | 242.3M | 126 |
| L6 Ensemble: PubMedBERT 3 seeds (2/3) | **0.674** | 0.886 | **0.717** | 0.971 | 0.926 | 0.859 | **0.759** | - | - |
| L6 Ensemble: 4 encoders (2/4) | 0.672 | 0.882 | 0.691 | 0.976 | 0.932 | 0.875 | 0.748 | - | - |
| L6 Ensemble: diverse 5 (3/5) | 0.670 | **0.893** | 0.690 | 0.972 | 0.939 | 0.868 | 0.751 | - | - |
| L6 PubMedBERT + LLM silver notes | 0.663 | 0.881 | 0.716 | 0.971 | **0.942** | 0.885 | 0.753 | 108.9M | 715 |
| L6 PubMedBERT LLM silver (no templates) | 0.656 | 0.876 | 0.705 | 0.891 | 0.857 | 0.783 | 0.746 | 108.9M | 727 |

Strict entity-level F1 (seqeval). Each test set is scored only on the entity types it annotates. Rows with ± are mean ± std over seeds 13/21/42. *Avg real* = mean of MACCROBAT, BC5CDR and NCBI. Gold (hard) = 50 notes with out-of-lexicon terms, brand names, typos and lowercase. HunFlair2 was trained on BC5CDR and NCBI-disease, so its scores on those two sets are likely not held-out.
