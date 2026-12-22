"""Record the runtime and pinned model/tokenizer snapshot."""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from experiment import atomic_json, load_config
from model_run import runtime_packages, snapshot


def main():
    run = Path(sys.argv[1])
    config = load_config(run)
    settings = config["model"]
    snap = snapshot(config, local_only=False)
    tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    model_config = json.loads((snap / "config.json").read_text())
    gpu = settings["device"] == "cuda"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but no usable GPU is visible")
    properties = torch.cuda.get_device_properties(0) if gpu else None
    env = {
        "model_id": settings["id"], "model_revision": snap.name, "tokenizer_revision": snap.name,
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "model_config": {k: model_config.get(k) for k in ("num_hidden_layers", "hidden_size", "max_position_embeddings")},
        "dtype_used": settings["dtype"], "device": settings["device"],
        "gpu": properties.name if gpu else None, "vram_bytes": properties.total_memory if gpu else None,
        "cuda": torch.version.cuda if gpu else None, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "platform": platform.platform(), "host": platform.node(), "python": platform.python_version(),
        "torch_threads": settings["threads"], "packages": runtime_packages(), "seed": config["seed"],
    }
    atomic_json(run / "environment.json", env)
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
