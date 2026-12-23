"""Load a pinned BF16 model across GPUs without offloading weights."""
import collections
import hashlib
import os
import platform

import torch
import yaml
from accelerate import infer_auto_device_map, init_empty_weights
from accelerate.utils import get_balanced_memory
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from experiment import atomic_json, atomic_text, load_config
from model_run import runtime_packages, snapshot


GIB = 2**30


def check_placement(placements, gpu_count):
    devices = set()
    for value in placements.values():
        if value == 'disk':
            raise ValueError('Expected GPU-only weights, got disk offload')
        device = torch.device(f'cuda:{value}' if isinstance(value, int) else value)
        if device.type != 'cuda' or device.index is None:
            raise ValueError(f'Expected GPU-only weights, got placement {value!r}')
        devices.add(device.index)
    if devices != set(range(gpu_count)):
        raise ValueError(f'Expected GPUs 0 through {gpu_count - 1}, got {sorted(devices)}')


def infer_shard_placement(model_config, limits):
    with init_empty_weights():
        empty = AutoModelForCausalLM.from_config(model_config, dtype=torch.bfloat16, trust_remote_code=False)
    empty.tie_weights()
    no_split = empty._no_split_modules
    balanced = get_balanced_memory(empty, max_memory=limits.copy(), dtype=torch.bfloat16,
                                   no_split_module_classes=no_split)
    placement = infer_auto_device_map(empty, max_memory=balanced, dtype=torch.bfloat16, no_split_module_classes=no_split)
    check_placement(placement, len(limits))
    return placement


def load_sharded_truth_model(parent, output, model_id, revision, gpu_count, memory_gib):
    config = load_config(parent)
    settings = config['model']
    if settings['device'] != 'cuda' or settings['dtype'] != 'bfloat16':
        raise ValueError('The sharded comparison requires a CUDA BF16 parent run')
    if torch.cuda.device_count() != gpu_count or not torch.cuda.is_bf16_supported():
        raise ValueError(f'Expected exactly {gpu_count} visible BF16-capable GPUs')

    limits = {i: memory_gib * GIB for i in range(gpu_count)}
    gpus = []
    for i in limits:
        free, total = torch.cuda.mem_get_info(i)
        if free < limits[i]:
            raise RuntimeError(f'GPU {i} free memory {free/GIB:.2f} GiB is below its {memory_gib} GiB load limit')
        gpus.append(dict(index=i, name=torch.cuda.get_device_name(i), total_bytes=total, free_before_load=free))
        torch.cuda.reset_peak_memory_stats(i)

    settings.update(id=model_id, revision=revision, gpu_count=gpu_count, memory_limit_gib=memory_gib)
    context = output / 'model_context'
    context.mkdir()
    atomic_text(context / 'config.yaml', yaml.safe_dump(config, sort_keys=False))
    model_path = snapshot(config)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model_config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    torch.set_num_threads(settings['threads'])
    torch.manual_seed(config['seed'])

    placement = infer_shard_placement(model_config, limits)
    print(f'GPU-only weight placement: {placement}', flush=True)

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map=placement,
                                                 local_files_only=True, use_safetensors=True, trust_remote_code=False)
    model.eval()
    model.requires_grad_(False)
    actual = collections.Counter()
    for p in model.parameters():
        if p.dtype != torch.bfloat16 or p.device.type != 'cuda':
            raise ValueError(f'Unexpected parameter dtype or placement: {p.dtype} on {p.device}')
        actual[str(p.device)] += p.numel() * p.element_size()
    check_placement({device: device for device in actual}, gpu_count)
    if model.device != model.get_input_embeddings().weight.device:
        raise ValueError('Default input device differs from the embedding device')
    atomic_json(context / 'environment.json', dict(
        model_id=model_id, model_revision=model_path.name, tokenizer_revision=model_path.name,
        chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(), dtype_used='bfloat16',
        device='cuda', host=platform.node(), cuda=torch.version.cuda, packages=runtime_packages(),
        gpu_count=gpu_count, gpus=gpus, placement={k: str(v) for k, v in model.hf_device_map.items()},
        parameter_bytes_per_gpu=dict(actual), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        torch_threads=settings['threads'], seed=config['seed']))
    print('Loaded parameter bytes per GPU:', dict(actual), flush=True)
    return context, tok, model
