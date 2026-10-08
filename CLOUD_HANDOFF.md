# Cloud agent handoff: finish the remaining work

You are finishing "Named Entity Recognition for Healthcare - Basic to Expert" (entities DISEASE, MEDICATION,
DOSAGE, SYMPTOM, PATIENT). Most work is done. Finish the items below, commit and push to `main` frequently
(small commits). Work autonomously until everything is done or provably blocked. Delete this file in the final commit.

## Setup
- `python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt` (3.10+ is fine).
  Install the scispaCy models from the README Quick start, `python -m spacy download en_core_web_sm`,
  `python -m ipykernel install --sys-prefix --name healthcare-ner`.
- `python -m src.data.build_splits` regenerates `data/raw` if needed (`data/processed` is committed). `pytest` -> 22 pass.
- Model weights are gitignored; trained models live in Kaggle kernel outputs.

## Kaggle access (check first)
`echo ${KAGGLE_API_TOKEN:+set}`; `export KAGGLE_USERNAME=ojassrivastava0509`. `scripts/kaggle_run.py` reads
`KAGGLE_API_TOKEN` from the environment. **Never print the token or write it to any file.** If it is not set, skip
the Kaggle steps, do everything else, write `scripts/finish_kaggle.sh` with the exact ordered commands for the
skipped steps, and list them in the README under "Remaining steps".

### Kaggle steps
1. Jobs that were running: `ner-l3-bilstm` (BiLSTM-CRF embedding ablation, seeds, data-efficiency points, plus LoRA
   reruns `L4-pubmedbert-lora-r{4,8,16}-f100`, `r8-f10`, `r8-f50`) and `ner-l5-llm` (Qwen2.5-7B zeroshot, fewshot5,
   note generation -> `llm_notes_raw.jsonl`, QLoRA tune, tuned, tuned SC5). Poll `python scripts/kaggle_run.py status <slug>`
   (sleep between polls), fetch `python scripts/kaggle_run.py fetch <slug>` (retry on ChunkedEncodingError). On error read
   `python scripts/show_log.py <slug> 200`, fix, `python scripts/kaggle_run.py upload-data` if code changed, rerun with
   `run kaggle/<script>.py --slug <slug> --no-wait` (max 2 GPU sessions; retry push every 5 min on "Maximum batch GPU session count").
2. Copy `kaggle/_outputs/<slug>/**/predictions/*` into `results/predictions/`, model dirs (e.g. `models/L3-bilstm-pubmed_w2v-s13`)
   into `models/`, then `python -m src.evaluate score-dir --only L3-`, `--only L4-pubmedbert-lora`, `--only L5-qwen`.
3. HunFlair2: `ner-l1-hunflair` (`kaggle/run_hunflair.py`) was already pushed and is queued/running - poll it, fetch, copy,
   `score-dir --only L1-hunflair2`. Re-push only if it errored.
   If it fails twice, document it as not reproducible in `docs/01_rules_and_toolkits.md`.
4. `python -m src.research.robustness bilstm`. If `models/L4-*-full-s13` or `models/gliner-k100-s13` are missing, fetch
   them from kernel outputs `ner-l4-main` / `ner-l5-gliner` / `ner-l4-peft-l6`.
5. LLM synthetic data: `python -m src.data.generate_llm_synthetic` (needs PubMedBERT + BioClinical ModernBERT models) ->
   `kaggle/extra_data/llm_synthetic.jsonl`, `results/llm_synthetic_stats.json`. Then write `kaggle/train_llmsynth.py`
   (modelled on `kaggle/train_transformers.py`, TrainSpec `extra_train_file`) for `L6-llmsynth-pubmedbert`
   (real + template + LLM notes) and, if budget allows, `L6-llmsynth-only-mix` (LLM notes replace template notes).
   Upload data, run, fetch, `score-dir --only L6-llmsynth`.

## Always
6. `python -m src.research.compare`; add BiLSTM / LoRA / HunFlair2 / Qwen / LLM-synth rows to `MAIN_ROWS` / `LLM_ROWS`.
7. Fill every `TODO_...` in `docs/03_bilstm_crf.md`, `docs/05_gliner_and_llms.md`, `docs/04_transformers.md` (LoRA numbers),
   `docs/06_research_experiments.md` (BiLSTM in data-efficiency and robustness tables, LLM-synth result) with real numbers,
   or "not run (reason)".
8. `report/report.md`: fill TODO_IAA, TODO_LLMSYNTH_DATA, TODO_MAIN_TABLE, TODO_BILSTM_MAC, TODO_LLM_SUMMARY, TODO_LLM_SPEED,
   TODO_LLMSYNTH_RESULT, TODO_ROBUSTNESS, TODO_IAA_LIMIT, TODO_LLM_CONCLUSION.
   IAA facts (`results/iaa.json`): 60 doubly-annotated notes (40 core + 20 hard, `data/gold/iaa_subset_raw.txt`); annotator B is
   an independent AI annotator working blind from `docs/annotation_guidelines.md`; token kappa 0.996, entity F1 0.997, context
   kappa 0.896 on matched entities. State plainly that this is AI-vs-author agreement, **not** human IAA, and is inflated (short
   notes, same author as the guidelines, similar model); a human second annotation via `data/gold/label_studio/` is future work.
   Add the same caveat to `docs/annotation_guidelines.md` ("Agreement" section) and the README. In that section also
   list the guideline ambiguities annotator B reported, with a proposed rule for each:
   (a) symptoms with locations ("numbness in both legs", "chest pain radiating to the left arm") - core symptom only?;
   (b) severity words ("severe back pain" vs the "severe asthma" example); (c) negated drugs ("avoid ibuprofen");
   (d) planned treatments ("Keytruda was planned" = hyp?, "Plan: azithromycin" = affirmed?); (e) "likely X" as hypothetical;
   (f) "erythema nodosum" SYMPTOM vs DISEASE; (g) whether dosages inherit their drug's context; (h) "two tablets" as DOSAGE.
9. README headline table: replace TODO cells.
10. `python scripts/build_notebooks.py` - all 7 notebooks must report `errors: 0`; cells needing unavailable weights should check
    for the file and print a note instead of failing. Commit executed notebooks.
11. `python scripts/make_model_cards.py`, `python scripts/make_slides.py` (main-results slide should include BiLSTM and Qwen rows).
12. Final: `pytest` passes, `python -c "from api.main import app"` works, `grep -rn TODO_ docs report README.md` is empty. Push.
