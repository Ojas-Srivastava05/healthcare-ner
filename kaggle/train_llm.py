# Level 5: LLM prompting vs QLoRA instruction tuning (+ self-consistency), and LLM-written notes.
pip("bitsandbytes>=0.45", "faker")

M = "Qwen/Qwen2.5-7B-Instruct"
PY = f"{sys.executable} -m src.models.llm_ner"
ADAPTER = out_path("models", "L5-qwen2.5-7b-qlora")

chain_a = " && ".join([
    f"{PY} zeroshot --model {M} --run-name L5-qwen2.5-7b-zeroshot --n-per-set 200 --out {OUT}",
    f"{PY} fewshot --model {M} --run-name L5-qwen2.5-7b-fewshot5 --n-per-set 200 --out {OUT}",
    f"{PY} notes --model {M} --n-notes 400 --out {OUT}",
])
chain_b = " && ".join([
    f"{PY} tune --model {M} --adapter {ADAPTER}",
    f"{PY} tuned --model {M} --adapter {ADAPTER} --run-name L5-qwen2.5-7b-qlora --n-per-set 200 --out {OUT}",
    f"{PY} tuned --model {M} --adapter {ADAPTER} --run-name L5-qwen2.5-7b-qlora-sc5 --n-per-set 100 "
    f"--self-consistency 5 --out {OUT}",
])
print(run_parallel([("llm-prompting-and-notes", chain_a), ("llm-qlora", chain_b)]))
