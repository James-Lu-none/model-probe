"""Model inference: shared-prefix representations + behavioural log-probs (Sections 5.2, 6.1).

One prefix forward per program (hooks capture residual vectors at the read position),
then the 18 question suffixes run in batches on a copy of the prefix KV cache.
Results are checkpointed per program so the run can resume.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from prompts import CANDIDATES, GOLD_FIELD, MAPPINGS, QUESTIONS, build_text, candidate_ids, encode_with_boundary  # noqa: E402
from programs import INPUTS  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


def load_model(dtype=torch.float32, threads=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.eval()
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
                ids, pos, merged, _ = encode_with_boundary(tok, text)
                cands = {c: candidate_ids(tok, text, c) for c in CANDIDATES}
                out.append(dict(task=task, queried_input=name, answer_mapping=mp, text=text, ids=ids, pos=pos,
                                merged=merged, cand_ids=cands))
    pos = {p["pos"] for p in out}
    assert len(pos) == 1, f"read position differs across prompts: {pos}"
    pos = pos.pop()
    pref = {tuple(p["ids"][: pos + 1]) for p in out}
    assert len(pref) == 1, "prefix token ids differ across prompts"
    for p in out:
        assert all(len(v) == 1 for v in p["cand_ids"].values()), "multi-token candidate: implement summed path"
    return out, pos


@torch.inference_mode()
def run_program(tok, model, cap, row, behaviour=True):
    prompts, pos = program_prompts(tok, row)
    prefix = torch.tensor([prompts[0]["ids"][: pos + 1]])
    cap.pos, cap.active = pos, True
    out = model(input_ids=prefix, use_cache=True)
    cap.active = False
    hid = cap.stack()
    read_tok = tok.decode([prompts[0]["ids"][pos]])
    meta = dict(read_pos=pos, read_token=read_tok, prefix_len=pos + 1, boundary_merged=prompts[0]["merged"])
    recs = []
    if behaviour:
        cache = out.past_key_values
        groups = {}
        for p in prompts:
            groups.setdefault(len(p["ids"]) - pos - 1, []).append(p)
        for L, grp in groups.items():
            c = copy.deepcopy(cache)
            c.batch_repeat_interleave(len(grp))
            suf = torch.tensor([p["ids"][pos + 1:] for p in grp])
            attn = torch.ones(len(grp), pos + 1 + L, dtype=torch.long)
            lo = model(input_ids=suf, past_key_values=c, attention_mask=attn, use_cache=True).logits[:, -1].float()
            lp = torch.log_softmax(lo, -1)
            for b, p in enumerate(grp):
                cl = {c_: float(lp[b, p["cand_ids"][c_][0]]) for c_ in CANDIDATES}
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
    ids = torch.tensor([p["ids"]])
    lp = torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1)
    return {c: float(lp[p["cand_ids"][c][0]]) for c in CANDIDATES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--threads", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    rows = [json.loads(l) for l in open(run / "programs.jsonl")]
    rows = [r for r in rows if r["split"] == args.split]
    # behaviour: dev/test all variants; representations: A/B only (train: A/B, representation only)
    if args.split == "train":
        rows = [r for r in rows if r["variant"] in ("A", "B")]
    if args.limit:
        rows = rows[: args.limit]
    ck = run / "ckpt" / args.split
    ck.mkdir(parents=True, exist_ok=True)
    tok, model = load_model(threads=args.threads)
    cap = Capture(model)
    t0 = time.time()
    done = 0
    for k, r in enumerate(rows):
        f = ck / f"{r['program_id']}.npz"
        if f.exists():
            continue
        t1 = time.time()
        hid, meta, recs = run_program(tok, model, cap, r, behaviour=args.split != "train")
        tmp = ck / f"{r['program_id']}.tmp.npz"
        np.savez(tmp, hidden=hid.astype(np.float32), meta=json.dumps(meta), recs=json.dumps(recs))
        os.replace(tmp, f)
        done += 1
        el = time.time() - t0
        print(f"[{args.split}] {k + 1}/{len(rows)} {r['program_id']} {time.time() - t1:.1f}s "
              f"eta {el / done * (len(rows) - k - 1) / 60:.1f}min rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}GB",
              flush=True)
    print("DONE", args.split)


if __name__ == "__main__":
    main()
