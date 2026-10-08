| Model | maccrobat | bc5cdr | ncbi | synthetic | gold |
|---|---|---|---|---|---|
| L2 CRF | 0.538 | 0.791 | 0.418 | 0.860 | 0.855 |
| L4 PubMedBERT | 0.686 | 0.879 | 0.739 | 0.960 | 0.923 |
| L5 GLiNER-BioMed-bi zero-shot | 0.471 | 0.683 | 0.707 | 0.946 | 0.930 |
| L5 GLiNER-BioMed 100-shot | 0.537 | 0.766 | 0.617 | 0.971 | 0.925 |
| L5 Qwen2.5-7B zero-shot | 0.334 | 0.513 | 0.584 | 0.800 | 0.778 |
| L5 Qwen2.5-7B 5-shot | 0.458 | 0.510 | 0.486 | 0.919 | 0.905 |
| L5 Qwen2.5-7B QLoRA | 0.642 | 0.766 | 0.608 | 0.964 | 0.943 |
| L5 Qwen2.5-7B QLoRA + SC5 | 0.634 | 0.763 | 0.661 | 0.963 | 0.959 |

All models scored on the *same* random sample of sentences the LLMs saw (200 per test set, all 150 gold notes; 100 per set for self-consistency SC5, so that row uses its own smaller sample).
