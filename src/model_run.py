"""Model inference: shared-prefix representations + behavioural log-probs (Sections 5.2, 6.1).

One prefix forward per program (hooks capture residual vectors at the read position),
then the 18 question suffixes run in batches on a copy of the prefix KV cache.
Results are checkpointed per program so the run can resume.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import resource
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from prompts import CANDIDATES, GOLD_FIELD, MAPPINGS, QUESTIONS, build_text, candidate_ids, encode_with_boundary  # noqa: E402
from programs import INPUTS  # noqa: E402
from experiment import check_data, load_config, require_smoke, require_test_lock, run_identity  # noqa: E402

RUNTIME_PACKAGES = ("torch", "transformers", "tokenizers", "huggingface_hub", "safetensors", "numpy",
                    "scipy", "pandas", "scikit-learn", "pyarrow", "accelerate")


def snapshot(config, local_only=True):
    from huggingface_hub import snapshot_download
    settings = config["model"]
    path = Path(snapshot_download(settings["id"], revision=settings["revision"], local_files_only=local_only,
                                  allow_patterns=["*.json", "*.txt", "*.safetensors"]))
    if path.name != settings["revision"]:
        raise ValueError(f"Unexpected resolved snapshot revision: {path.name}")
    index = path / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not all((path / shard).is_file() for shard in shards):
        raise FileNotFoundError(f"Model snapshot is incomplete: {path}")
    return path


def runtime_packages():
    return {name: version(name) for name in RUNTIME_PACKAGES}


def load_model(run):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    config = load_config(run)
    settings = config["model"]
    env = json.loads((run / "environment.json").read_text())
    if env["packages"] != runtime_packages() or env["device"] != settings["device"] or env["dtype_used"] != settings["dtype"]:
        raise ValueError("Runtime does not match the recorded environment")
    device = torch.device(settings["device"])
    if device.type == "cuda" and (not torch.cuda.is_available() or torch.cuda.get_device_name(0) != env["gpu"]):
        raise ValueError("CUDA device does not match the recorded environment")
    if device.type == "cuda" and settings["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("The selected CUDA device does not support BF16")
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(config["seed"])
    path = snapshot(config)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if hashlib.sha256(tok.chat_template.encode()).hexdigest() != env["chat_template_sha256"]:
        raise ValueError("Tokenizer chat template differs from the recorded environment")
    dtype = getattr(torch, settings["dtype"])
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map={"": str(device)},
                                                 use_safetensors=True, local_files_only=True)
    if model.device.type != device.type or model.dtype != dtype:
        raise ValueError("Loaded model device or dtype differs from run configuration")
    model.eval()
    model.requires_grad_(False)
    return tok, model


class Capture:
    """Hooks: embedding output, each decoder block output (pre final norm), final norm output."""

    def __init__(self, model):
        self.buf, self.pos, self.handles = {}, None, []
        m = model.model
        self.handles.append(m.embed_tokens.register_forward_hook(self._mk("emb")))
        for i, layer in enumerate(m.layers):
            self.handles.append(layer.register_forward_hook(self._mk(f"L{i + 1}")))
        self.handles.append(m.norm.register_forward_hook(self._mk("final_norm")))
        self.n_layers = len(m.layers)
        self.active = False

    def _mk(self, key):
        def hook(_mod, _inp, out):
            if not self.active:
                return
            t = out[0] if isinstance(out, tuple) else out
            self.buf[key] = t[0, self.pos].detach().float().cpu().clone()
        return hook

    def stack(self):
        keys = ["emb"] + [f"L{i + 1}" for i in range(self.n_layers)] + ["final_norm"]
        return torch.stack([self.buf[k] for k in keys]).numpy()


def program_prompts(tok, row):
    out = []
    for task in QUESTIONS:
        for name in INPUTS:
            for mp in MAPPINGS:
                text = build_text(tok, row["source"], task, name, mp)
                ids, pos, merged, offsets = encode_with_boundary(tok, text)
                cands = {c: candidate_ids(tok, text, c) for c in CANDIDATES}
                out.append(dict(task=task, queried_input=name, answer_mapping=mp, text=text, ids=ids, pos=pos,
                                merged=merged, cand_ids=cands, read_offset=offsets[pos]))
    pos = {p["pos"] for p in out}
    assert len(pos) == 1, f"read position differs across prompts: {pos}"
    pos = pos.pop()
    pref = {tuple(p["ids"][: pos + 1]) for p in out}
    assert len(pref) == 1, "prefix token ids differ across prompts"
    for p in out:
        if not all(p["cand_ids"].values()) or p["cand_ids"]["A"] == p["cand_ids"]["B"]:
            raise ValueError("Answer candidates must have distinct nonempty token sequences")
    return out, pos


@torch.inference_mode()
def run_program(tok, model, cap, row, behaviour=True, suffix_batch=6):
    prompts, pos = program_prompts(tok, row)
    if any(len(p["ids"]) + max(map(len, p["cand_ids"].values())) > model.config.max_position_embeddings for p in prompts):
        raise ValueError(f"Prompt and candidate exceed model context: {row['program_id']}")
    device = model.device
    prefix = torch.tensor([prompts[0]["ids"][: pos + 1]], device=device)
    cap.pos, cap.active = pos, True
    out = model(input_ids=prefix, use_cache=True)
    cap.active = False
    hid = cap.stack()
    read_tok = tok.decode([prompts[0]["ids"][pos]])
    meta = dict(read_pos=pos, read_token=read_tok, read_offset=prompts[0]["read_offset"],
                prefix_len=pos + 1, boundary_merged=prompts[0]["merged"])
    recs = []
    if behaviour:
        cache = out.past_key_values
        groups = {}
        for p in prompts:
            if all(len(ids) == 1 for ids in p["cand_ids"].values()):
                groups.setdefault(len(p["ids"]) - pos - 1, []).append(p)
            else:
                recs.append(_rec(row, p, full_forward_logprobs(tok, model, p)))
        for length, group in groups.items():
            for start in range(0, len(group), suffix_batch):
                batch = group[start:start + suffix_batch]
                c = copy.deepcopy(cache)
                c.batch_repeat_interleave(len(batch))
                suf = torch.tensor([p["ids"][pos + 1:] for p in batch], device=device)
                attn = torch.ones(len(batch), pos + 1 + length, dtype=torch.long, device=device)
                logits = model(input_ids=suf, past_key_values=c, attention_mask=attn,
                               use_cache=True).logits[:, -1].float()
                lp = torch.log_softmax(logits, -1)
                for b, p in enumerate(batch):
                    cl = {cand: float(lp[b, p["cand_ids"][cand][0]]) for cand in CANDIDATES}
                    recs.append(_rec(row, p, cl))
    return hid, meta, recs


def _rec(row, p, cl):
    i = INPUTS.index(p["queried_input"])
    m = cl["A"] - cl["B"]
    yes_is = "A" if p["answer_mapping"] == "AyesBno" else "B"
    return dict(program_id=row["program_id"], block_id=row["block_id"], family=row["family"], split=row["split"],
                variant=row["variant"], task=p["task"], queried_input=p["queried_input"],
                slot=[k for k, v in row["slot_map"].items() if v == p["queried_input"]][0],
                answer_mapping=p["answer_mapping"], candidate_logprobs=json.dumps(cl),
                cand_token_ids=json.dumps({k: v for k, v in p["cand_ids"].items()}),
                margin_AminusB=m, yes_margin=m if yes_is == "A" else -m,
                prediction=("A" if m > 0 else "B" if m < 0 else "tie"),
                gold=int(row[GOLD_FIELD[p["task"]]][i]), n_tokens=len(p["ids"]))


@torch.inference_mode()
def full_forward_logprobs(tok, model, p):
    """Reference path: whole prompt in one uncached forward (single-item check)."""
    start = len(p["ids"]) - 1
    scores = {}
    for candidate in CANDIDATES:
        answer = p["cand_ids"][candidate]
        ids = torch.tensor([p["ids"] + answer[:-1]], device=model.device)
        logits = model(input_ids=ids, use_cache=False).logits[0, start:].float()
        targets = torch.tensor(answer, device=model.device).unsqueeze(1)
        scores[candidate] = float(torch.log_softmax(logits, -1).gather(1, targets).sum())
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    check_data(run)
    if args.split == "test":
        require_test_lock(run)
    identity = run_identity(run)
    require_smoke(run, identity)
    config = load_config(run)
    rows = [json.loads(l) for l in open(run / "programs.jsonl")]
    rows = [r for r in rows if r["split"] == args.split]
    # behaviour: dev/test all variants; representations: A/B only (train: A/B, representation only)
    if args.split == "train":
        rows = [r for r in rows if r["variant"] in ("A", "B")]
    if args.limit:
        rows = rows[: args.limit]
    ck = run / "ckpt" / args.split
    ck.mkdir(parents=True, exist_ok=True)
    todo = []
    for k, row in enumerate(rows):
        f = ck / f"{row['program_id']}.npz"
        if f.exists():
            with np.load(f) as saved:
                if "identity" not in saved or saved["identity"].item() != identity:
                    raise ValueError(f"Incompatible checkpoint: {f}; use a new run")
        else:
            todo.append((k, row))
    if not todo:
        print("DONE", args.split, "(verified existing checkpoints)")
        return
    tok, model = load_model(run)
    cap = Capture(model)
    t0 = time.time()
    done = 0
    for k, r in todo:
        f = ck / f"{r['program_id']}.npz"
        t1 = time.time()
        hid, meta, recs = run_program(tok, model, cap, r, behaviour=args.split != "train",
                                      suffix_batch=config["model"]["suffix_batch"])
        tmp = ck / f"{r['program_id']}.tmp.npz"
        np.savez(tmp, identity=identity, hidden=hid.astype(np.float32), meta=json.dumps(meta), recs=json.dumps(recs))
        os.replace(tmp, f)
        done += 1
        el = time.time() - t0
        print(f"[{args.split}] {k + 1}/{len(rows)} {r['program_id']} {time.time() - t1:.1f}s "
              f"eta {el / done * (len(rows) - k - 1) / 60:.1f}min rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}GB",
              flush=True)
    print("DONE", args.split)


if __name__ == "__main__":
    main()
