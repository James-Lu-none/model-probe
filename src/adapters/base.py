"""Common offline snapshot, prompt validation and GPU-only BF16 scoring."""
import platform

from . import ADAPTERS


def tokenizer(spec):
    from model_run import runtime_packages, snapshot
    path = snapshot({"model": {"id": spec.model_id, "revision": spec.revision}})
    tok, metadata = ADAPTERS[spec.adapter].load(path)
    return tok, path, dict(packages=runtime_packages(), python=platform.python_version(),
                           tokenizer_revision=path.name, **metadata)


def encode(tok, q, adapter="huggingface"):
    labels = "01" if q["mapping"] == "numeric" else "AB"
    chat, ids, candidates = ADAPTERS[adapter].render(tok, q["message"], labels)
    if (not chat or not ids or set(candidates) != set(labels)
            or len({tuple(v) for v in candidates.values()}) != 2
            or any(len(v) != 1 for v in candidates.values())):
        raise ValueError("invalid single-token continuation")
    return dict(**q, rendered=chat, prompt_ids=ids, candidate_ids=candidates)


def placement(spec, path, torch):
    if torch.cuda.device_count() != spec.gpus:
        raise ValueError(f"expected exactly {spec.gpus} visible CUDA device(s)")
    for i in range(spec.gpus):
        with torch.cuda.device(i):
            if not torch.cuda.is_bf16_supported():
                raise ValueError(f"GPU {i} does not support BF16")
    if spec.gpus == 1:
        return {"": "cuda"}
    from transformers import AutoConfig
    from sharded_truth_model import infer_shard_placement, GIB
    limits = {i: 74 * GIB for i in range(spec.gpus)}
    if any(torch.cuda.mem_get_info(i)[0] < limit for i, limit in limits.items()):
        raise RuntimeError("dual-GPU runs need 74 GiB free per device")
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return infer_shard_placement(config, limits)


def cuda_scorer(spec, runtime):
    import torch
    from transformers import AutoModelForCausalLM
    from truth_cell_scores import score_candidates
    _, path, current = tokenizer(spec)
    if current != runtime:
        raise ValueError("runtime or tokenizer changed after freeze")
    devices = placement(spec, path, torch)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map=devices, local_files_only=True,
        use_safetensors=True, trust_remote_code=False).eval()
    model.requires_grad_(False)
    actual = set()
    for param in model.parameters():
        if param.dtype != torch.bfloat16 or param.device.type != "cuda":
            raise ValueError("unexpected precision or CPU/disk offload")
        actual.add(param.device.index)
    if actual != set(range(spec.gpus)) or model.device != model.get_input_embeddings().weight.device:
        raise ValueError("unexpected GPU layout or input device")

    def score(q):
        return score_candidates(model, [(q["prompt_ids"], q["candidate_ids"])], 1)[0]

    return score, dict(gpus=[torch.cuda.get_device_name(i) for i in sorted(actual)],
                       cuda=torch.version.cuda, placement={k: str(v) for k, v in devices.items()})
