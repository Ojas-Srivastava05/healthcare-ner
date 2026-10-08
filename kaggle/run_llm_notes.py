# Re-run LLM note generation only (fix: write_jsonl accepted str paths).
pip("bitsandbytes>=0.45", "faker")

M = "Qwen/Qwen2.5-7B-Instruct"
cmd = f"{sys.executable} -m src.models.llm_ner notes --model {M} --n-notes 400 --out {OUT}"
print(run_parallel([("llm-notes", cmd)]))
