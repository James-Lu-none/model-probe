"""LSF confirmatory pilot. Only 'run' can load weights. 'analyze' is CPU-only."""
import argparse
import fcntl
import hashlib
import json
import platform
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiment import atomic_json, atomic_text, sha256
from lsf_confirm_data import CONFIG, check_history, equivalent, generate, questions, require
from lsf_confirm_stats import analyze_qf, diagnose, paired, replication
from prompts import candidate_ids

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def lines(rows):
    return "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def provenance():
    require(np.__version__ == CONFIG["numpy"], "requires NumPy 2.3.5")
    require(not git("status", "--porcelain", "--", "src"), "dirty source tree")
    return dict(commit=git("rev-parse", "HEAD"), config=CONFIG,
                sources={p.name: sha256(p) for p in sorted((ROOT/"src").glob("*.py"))})


def tokenizer():
    from transformers import AutoTokenizer
    from model_run import snapshot, runtime_packages
    path = snapshot({"model": {"id": CONFIG["model"], "revision": CONFIG["revision"]}})
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    runtime = dict(packages=runtime_packages(), python=platform.python_version(),
                   template=tok.chat_template, tokenizer_revision=path.name)
    return tok, path, runtime


def encode(tok, q):
    chat = tok.apply_chat_template([dict(role="user", content=q["message"])],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(chat, add_special_tokens=False)["input_ids"]
    labels = "01" if q["mapping"] == "numeric" else "AB"
    candidates = {c: candidate_ids(tok, chat, c) for c in labels}
    require(ids and len({tuple(v) for v in candidates.values()}) == 2 and
            all(len(v) == 1 and tok.decode(v).strip() == c for c, v in candidates.items()),
            "invalid single-token continuation")
    return dict(**q, rendered=chat, prompt_ids=ids, candidate_ids=candidates)


def lengths(plan, rows):
    meta = {r["id"]: r for r in rows}
    groups = defaultdict(dict)
    for q in plan:
        if q["task"] != "QF":
            continue
        r = meta[q["program"]]
        key = (r["block"], r["R"], r["G"], r["C"], q["role"], q["mapping"])
        groups[key][r["E"], r["T"]] = len(q["prompt_ids"])
    for key, lens in groups.items():
        require(len(lens) == 4 and all(lens[0, t] == lens[1, t] for t in (0, 1)),
                f"digit flip changed token length at {key}")
    return dict(squares=len(groups), comparator_length_changes=sum(
        v[0, 0] != v[0, 1] for v in groups.values()),
        lengths=dict(Counter(len(q["prompt_ids"]) for q in plan)))


def audit(rows):
    counts = Counter(kind for kind, _, _ in equivalent(rows))
    return dict(programs=len(rows), unique=len({r["source"] for r in rows}),
                history_sources=check_history(rows), pairs=dict(counts),
                diagnostic=sum(r["diagnostic"] for r in rows))


def freeze(root):
    meta = provenance()
    rows = generate()
    info = audit(rows)
    tok, _, runtime = tokenizer()
    files = {}
    atomic_text(root/"programs.jsonl", lines(rows))
    files["programs.jsonl"] = sha256(root/"programs.jsonl")
    sizes = {}
    for stage, count in CONFIG["counts"].items():
        plan = [encode(tok, q) for q in questions(rows, stage)]
        require(len(plan) == len({q["id"] for q in plan}) == count, "question count")
        sizes[stage] = lengths(plan, rows)
        path = root/f"{stage}.plan.jsonl"
        atomic_text(path, lines(plan))
        files[path.name] = sha256(path)
    manifest = dict(**meta, runtime=runtime, audit=info, tokenization=sizes, files=files)
    atomic_json(root/"manifest.json", manifest)
    atomic_text(root/"manifest.sha256", sha256(root/"manifest.json")+"\n")
    print(json.dumps(dict(audit=info, tokenization=sizes, commit=meta["commit"]), indent=2))


def validate(root):
    frozen = sha256(root/"manifest.json")
    require(frozen == (root/"manifest.sha256").read_text().strip(), "manifest mutated")
    man = read(root/"manifest.json")
    for k, value in provenance().items():
        require(man[k] == value, f"frozen {k} changed")
    rows = generate()
    require(lines(rows) == (root/"programs.jsonl").read_text(), "source or oracle mismatch")
    plans = {}
    for name, h in man["files"].items():
        require(sha256(root/name) == h, f"{name} mutated")
    for stage, count in CONFIG["counts"].items():
        plan = [json.loads(line) for line in (root/f"{stage}.plan.jsonl").read_text().splitlines()]
        require(len(plan) == count, "wrong plan length")
        for saved, generated in zip(plan, questions(rows, stage), strict=True):
            require(all(saved[k] == v for k, v in generated.items()), "plan ID/label mismatch")
        lengths(plan, rows)
        plans[stage] = plan
    return frozen, rows, plans, man


def cuda_scorer(man):
    import torch
    from transformers import AutoModelForCausalLM
    from truth_cell_scores import score_candidates
    _, path, runtime = tokenizer()
    require(runtime == man["runtime"], "runtime or tokenizer changed")
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            "expose one BF16 CUDA device")
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": "cuda"}, local_files_only=True,
        use_safetensors=True).eval()
    require(model.dtype == torch.bfloat16 and model.device.type == "cuda", "device/dtype")
    model.requires_grad_(False)

    def score(q):
        return score_candidates(model, [(q["prompt_ids"], q["candidate_ids"])], 1)[0]

    return score, dict(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)


def stage_data(root, stage, plan, frozen, get_score=None):
    """Checkpoint per ID, atomically. A sealed stage is immutable, even on resume."""
    directory = root/"raw"/stage
    seal = root/f"{stage}.sha256"
    if get_score is not None and not seal.exists():
        directory.mkdir(parents=True, exist_ok=True)
    require(directory.is_dir(), f"missing {stage}")
    files = {f"{i:04d}.json": q for i, q in enumerate(plan)}
    require(not {p.name for p in directory.glob("*.json")}.difference(files), "extra raw ID")
    data, missing = {}, []
    for name, q in files.items():
        path = directory/name
        if not path.exists():
            missing.append((path, q))
            continue
        entry = read(path)
        checksum = entry.pop("checksum")
        require(checksum == digest(entry) and entry["id"] == q["id"] and
                entry["manifest"] == frozen and entry["prompt_hash"] == digest(q),
                f"corrupt or displaced raw record {path}")
        data[entry["id"]] = entry
    if missing:
        require(get_score is not None and not seal.exists(), f"{stage}: {len(missing)} missing IDs")
        score = get_score()
        for i, (path, q) in enumerate(missing, 1):
            result = score(q)
            entry = dict(id=q["id"], manifest=frozen, prompt_hash=digest(q), logp=result)
            atomic_json(path, dict(**entry, checksum=digest(entry)))
            if i % 128 == 0:
                print(stage, i, "/", len(missing), flush=True)
        return stage_data(root, stage, plan, frozen, get_score)
    answers = paired(plan, data)
    checksum = digest(data)
    if not seal.exists() and get_score is not None:
        atomic_text(seal, checksum+"\n")
    require(not seal.exists() or seal.read_text().strip() == checksum, "stage seal mismatch")
    out = root/"analysis"/stage
    out.mkdir(parents=True, exist_ok=True)
    atomic_text(out/"paired.jsonl", lines(answers))
    return answers, out


def pipeline(root, collect=False):
    frozen, rows, plans, man = validate(root)
    raw_root = root/"raw"
    if raw_root.exists():
        require(all(p.name in plans and p.is_dir() for p in raw_root.iterdir()),
                "unexpected raw stage")
    scorer = None

    def get_score():
        nonlocal scorer
        if scorer is None:
            scorer, hardware = cuda_scorer(man)
            env = root/"hardware.json"
            if env.exists():
                require(read(env) == hardware, "hardware changed on resume")
            else:
                atomic_json(env, hardware)
        return scorer

    def stage(name):
        return stage_data(root, name, plans[name], frozen, get_score if collect else None)

    primary, out = stage("primary")
    gate = analyze_qf(rows, primary, out)
    atomic_json(out/"gate.json", gate)
    result = dict(commit=man["commit"], manifest=frozen, stage1=gate, stage2=None,
                  counts={"primary": len(plans["primary"])}, status="NO_GO")
    if gate["path"] is None:
        for name in ("diagnosis", "plain"):
            require(not (root/"raw"/name).exists() and not (root/f"{name}.sha256").exists(),
                    "stage 2 data after primary failure")
        return result
    diag, out = stage("diagnosis")
    result["stage2"] = diagnose(rows, primary, diag, gate["path"], out)
    atomic_json(out/"gate.json", result["stage2"])
    plain, out = stage("plain")
    analyze_qf(rows, plain, out, primary=False)
    replication(rows, primary, plain, out)
    result.update(counts=CONFIG["counts"], status="GO" if result["stage2"]["passed"] else "NO_GO")
    return result


def report(root, result):
    atomic_json(root/"decision.json", result)
    text = ["# LSF confirmatory pilot", "", f"**{result['status']}**", ""]
    if "stage1" in result:
        text.extend([f"Commit `{result['commit']}`", "", f"Stage 1 path: {result['stage1']['path'] or 'none'}",
                     f"  \nScores: {sum(result['counts'].values())} {result['counts']}",
                     "  \nStage 2: " + ("skipped" if result["stage2"] is None else
                                         ("passed" if result["stage2"]["passed"] else "failed"))])
        for key, info in result["stage1"]["hypotheses"].items():
            test = info["checks"]["joint_blocks"]
            text.append(f"\n- {key} joint blocks {test['value']:.0f}/16, p={test['exact_one_sided']:.6g}")
        if result["stage2"] is not None:
            checks = result["stage2"]["checks"]
            for R in range(2):
                names = ("M_ok_balanced", "h_ok_balanced", "f_ok_balanced", "V_ok_balanced",
                         "conflict_f", "same")
                text.append(f"- R{R} " + ", ".join(
                    f"{key} {v['numerator']}/{v['denominator']}" for key in names
                    for v in [checks[f"R{R}/{key}"]]))
        text.extend(["", "Only the primary gates determine GO. See decision.json for all thresholds.",
                     "Paired scores and block intervals are under analysis/. MC denotes M XOR C.",
                     "ET, RT, GC start at E=0, R=0, G=0 respectively. Ties are errors, not flips.",
                     "Cue agreement scores signed change (half for ties) only when the cue changes.",
                     "p is constant within blocks. Its contrast is half the between-group difference."])
    else:
        text.append(result["error"])
    atomic_text(root/"SUMMARY.md", "\n".join(text)+"\n")


def execute(action, root):
    if action == "freeze":
        root.mkdir(parents=True, exist_ok=False)
    require(root.is_dir(), "run directory missing")
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            report(root, dict(status="INVALID", error="Incomplete or interrupted run"))
            if action == "freeze":
                freeze(root)
                return
            result = pipeline(root, collect=action == "run")
            report(root, result)
            print(result["status"], result["counts"])
        except Exception as error:
            report(root, dict(status="INVALID", error=f"{type(error).__name__}: {error}"))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "freeze", "run", "analyze"))
    parser.add_argument("root", nargs="?", type=Path)
    args = parser.parse_args()
    if args.action == "audit":
        print(audit(generate()))
    elif args.root is None:
        parser.error("run directory required")
    else:
        execute(args.action, args.root.resolve())
