"""Stage 0: write environment.json (hardware, versions, model/tokenizer revision, chat template)."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

run = Path(sys.argv[1])
mid = "Qwen/Qwen2.5-Coder-7B-Instruct"
snap = Path(snapshot_download(mid, local_files_only=True))
tok = AutoTokenizer.from_pretrained(mid)
cfg = json.loads((snap / "config.json").read_text())
lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
mem = subprocess.run(["free", "-g"], capture_output=True, text=True).stdout
env = {
    "model_id": mid, "model_revision": snap.name, "tokenizer_revision": snap.name,
    "chat_template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
    "model_config": {k: cfg.get(k) for k in ("num_hidden_layers", "hidden_size", "torch_dtype", "vocab_size", "max_position_embeddings")},
    "dtype_used": "float32", "device": "cpu", "gpu": None, "cuda": None, "vram": None,
    "cpu": next(l.split(":", 1)[1].strip() for l in lscpu.splitlines() if l.startswith("Model name")),
    "cpu_flags_relevant": sorted({f for f in lscpu.split() if f.startswith(("avx512", "amx", "avx2"))}),
    "logical_cpus": os.cpu_count(), "memory": mem.splitlines()[1],
    "torch_threads": 60, "python": platform.python_version(), "platform": platform.platform(),
    "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers", "scikit-learn", "numpy", "pandas", "scipy", "huggingface_hub", "safetensors")},
    "seed": 42,
}
(run / "environment.json").write_text(json.dumps(env, indent=1))
print(json.dumps(env, indent=1))
