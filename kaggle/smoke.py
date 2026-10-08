import torch
import transformers

from src.io_utils import load_split

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("transformers", transformers.__version__)
print("train sentences", len(load_split("train")))
subprocess.run("pip list 2>/dev/null | grep -i -E 'peft|bitsandbytes|accelerate|gensim|gliner|vllm|datasets|seqeval'", shell=True)
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
with open(out_path("smoke.txt"), "w") as f:
    f.write("ok\n")
