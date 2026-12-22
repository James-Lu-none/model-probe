"""Stage 2 smoke test: 2 blocks per train family x 4 variants = 32 programs (Section 5.1)."""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from model_run import Capture, full_forward_logprobs, load_model, program_prompts, run_program  # noqa: E402
from runlog import RunLog  # noqa: E402
from experiment import atomic_json, check_data, load_config, run_identity  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    check_data(run)
    config = load_config(run)
    settings = config["model"]
    identity = run_identity(run)
    log = RunLog(run)
    rows = [json.loads(l) for l in open(run / "programs.jsonl")]
    blocks = []
    for fam in ("T1", "T2", "T3", "T4"):
        bs = sorted({r["block_id"] for r in rows if r["family"] == fam})
        blocks += [bs[0], bs[len(bs) // 2 + 1]]
    sm = [r for r in rows if r["block_id"] in blocks]
    assert len(sm) == 32
    with log.step("2_smoke", inputs={"blocks": blocks, "identity": identity}, threads=settings["threads"]):
        t = time.time()
        tok, model = load_model(run)
        load_s = time.time() - t
        cap = Capture(model)
        rep = {"load_seconds": round(load_s, 1), "threads": settings["threads"], "n_programs": len(sm),
               "device": settings["device"], "dtype": settings["dtype"], "identity": identity,
               "programs": [], "single_vs_batch_sign_flips": []}
        if model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        # one complete prompt set
        ex_prompts, ex_pos = program_prompts(tok, sm[0])
        with open(run / "prompt_examples.jsonl", "w") as f:
            for p in ex_prompts:
                f.write(json.dumps({"program_id": sm[0]["program_id"], "task": p["task"], "queried_input": p["queried_input"],
                                    "answer_mapping": p["answer_mapping"], "text": p["text"], "n_tokens": len(p["ids"]),
                                    "read_pos": p["pos"], "read_token": tok.decode([p["ids"][p["pos"]]]),
                                    "next_token": tok.decode([p["ids"][p["pos"] + 1]]),
                                    "candidate_token_ids": p["cand_ids"]}) + "\n")
        all_recs, times, hids = [], [], {}
        for r in sm:
            t1 = time.time()
            hid, meta, recs = run_program(tok, model, cap, r, behaviour=True, suffix_batch=settings["suffix_batch"])
            if hid.shape != (cap.n_layers + 2, model.config.hidden_size) or not np.isfinite(hid).all() or len(recs) != 18:
                raise ValueError(f"Invalid smoke output for {r['program_id']}")
            times.append(time.time() - t1)
            hids[r["program_id"]] = hid
            all_recs += recs
            rep["programs"].append({"program_id": r["program_id"], **meta, "seconds": round(times[-1], 1),
                                    "max_tokens": max(x["n_tokens"] for x in recs)})
            print(r["program_id"], f"{times[-1]:.1f}s", flush=True)
        rep["hidden_shape"] = list(hid.shape)
        rep["mean_seconds_per_program_full_behaviour"] = round(float(np.mean(times)), 2)

        # single (uncached full prompt) vs cached batch
        diffs = []
        for r in sm[:4]:
            prompts, pos = program_prompts(tok, r)
            recs = [x for x in all_recs if x["program_id"] == r["program_id"]]
            for p in prompts[::5]:
                ref = full_forward_logprobs(tok, model, p)
                got = next(json.loads(x["candidate_logprobs"]) for x in recs if x["task"] == p["task"]
                           and x["queried_input"] == p["queried_input"] and x["answer_mapping"] == p["answer_mapping"])
                diffs.append(max(abs(ref[c] - got[c]) for c in ref))
                if np.sign(ref["A"] - ref["B"]) != np.sign(got["A"] - got["B"]):
                    rep["single_vs_batch_sign_flips"].append(r["program_id"])
        rep["single_vs_batch_max_abs_logprob_diff"] = float(max(diffs))
        rep["single_vs_batch_n"] = len(diffs)

        # same prefix, different suffix -> same read vector
        r = sm[0]
        prompts, pos = program_prompts(tok, r)
        vdiff = []
        for p in (prompts[0], prompts[-1]):
            cap.pos, cap.active = pos, True
            with torch.inference_mode():
                model(input_ids=torch.tensor([p["ids"]], device=model.device), use_cache=False)
            cap.active = False
            v = cap.stack()
            vdiff.append(float(np.max(np.abs(v - hids[r["program_id"]]) / (np.abs(hids[r["program_id"]]).max(axis=1, keepdims=True) + 1e-6))))
        rep["prefix_vector_max_rel_diff_vs_full_prompts"] = vdiff

        # mapping sanity: how often each letter wins, per mapping
        import collections
        rep["argmax_letter_by_mapping"] = {m: dict(collections.Counter(x["prediction"] for x in all_recs if x["answer_mapping"] == m))
                                           for m in ("AyesBno", "ByesAno")}
        rep["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
        if model.device.type == "cuda":
            rep["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
        per = rep["mean_seconds_per_program_full_behaviour"]
        prefix_only = per / 6  # rough; refined below
        rep["estimate_hours"] = {"dev_behaviour+reps(288 progs)": round(288 * per / 3600, 2),
                                 "test_behaviour+reps(288 progs)": round(288 * per / 3600, 2),
                                 "train_reps_only(288 progs, rough)": round(288 * prefix_only / 3600, 2)}
        rep["platform"] = {"python": platform.python_version(), "torch": torch.__version__, "cpu_threads": torch.get_num_threads()}
        tolerance = config["smoke"][settings["dtype"]]
        rep["checks"] = {
            "answer_mapping": not rep["single_vs_batch_sign_flips"],
            "logprob_tolerance": all(np.isfinite(d) and d <= tolerance["max_logprob_diff"] for d in diffs),
            "prefix_tolerance": all(np.isfinite(d) and d <= tolerance["max_relative_hidden_diff"] for d in vdiff),
        }
        rep["passed"] = all(rep["checks"].values())
        atomic_json(run / "smoke_report.json", rep)
        with open(run / "smoke_behavior.jsonl", "w") as f:
            for x in all_recs:
                f.write(json.dumps(x) + "\n")
        write_md(run, rep, ex_prompts[0], tok, ex_pos, all_recs)
        print(json.dumps({k: v for k, v in rep.items() if k != "programs"}, indent=1))
        if not rep["passed"]:
            raise ValueError(f"Smoke checks failed: {rep['checks']}")


def write_md(run, rep, p, tok, pos, recs):
    ids = p["ids"]
    lines = ["# Smoke test report (stage 2)", "",
             f"Run on {rep['device']} ({rep['dtype']}) with 32 train programs (2 blocks x 4 families x 4 variants).", "",
             f"- Model load: {rep['load_seconds']} s; torch threads {rep['threads']}; peak RSS {rep['peak_rss_gb']} GB",
             f"- Hidden capture shape per program: {rep['hidden_shape']} (emb, 28 block outputs pre-final-norm, final_norm output) x d_model",
             f"- Mean time per program (1 prefix forward + 18 suffix prompts): {rep['mean_seconds_per_program_full_behaviour']} s",
             f"- Single uncached forward vs cached batch: max |Δ log p| = {rep['single_vs_batch_max_abs_logprob_diff']:.2e} over {rep['single_vs_batch_n']} prompts; sign flips: {rep.get('single_vs_batch_sign_flips', [])}",
             f"- Read vector (prefix forward) vs full prompts with different suffixes: max relative diff {rep['prefix_vector_max_rel_diff_vs_full_prompts']}",
             f"- Prediction letters by mapping: {rep['argmax_letter_by_mapping']}",
             f"- Estimated cost: {rep['estimate_hours']} hours", "",
             f"## One complete prompt ({p['task']}, {p['queried_input']}, {p['answer_mapping']})", "", "```text", p["text"] + "A", "```", "",
             f"- Tokens: {len(ids)}; read position index {pos}, token {tok.decode([ids[pos]])!r}; next token {tok.decode([ids[pos + 1]])!r} "
             f"(boundary merged into suffix: {p['merged']}, so the read token is the previous token fully inside the prefix).",
             f"- Candidate token ids: {p['cand_ids']} (verified by joint tokenization).",
             "- No padding: suffixes are grouped by equal length and batched over a copied prefix KV cache.",
             "- No truncation: tokenizer called without truncation; max prompt length " + str(max(x['n_tokens'] for x in recs)) + " tokens.", ""]
    (run / "smoke_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
