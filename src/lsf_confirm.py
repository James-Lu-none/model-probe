"""LSF CLI and per-model pipeline. Raw replay never loads a tokenizer or weights."""
import argparse
import fcntl
import json
from collections import Counter, defaultdict
from pathlib import Path

from adapters.base import cuda_scorer, encode, tokenizer
from experiment import atomic_json, atomic_text, sha256
from lsf_confirm_data import CONFIG, generate, questions, require
from lsf_confirm_io import audit, digest, lines, provenance, read, seal, unseal
from lsf_confirm_stats import analyze_qf, diagnose, paired, replication
from model_registry import DEFAULT_CONFIG, ModelSpec, binding, load_suite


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


def freeze(root, registration):
    meta = provenance()
    spec = ModelSpec(**registration["model"])
    if registration["shared"]:
        shared = root.parent/"shared"
        checksum, shared_meta = unseal(shared)
        source = shared/"programs.jsonl"
        require(checksum == registration["shared"] and sha256(source) == shared_meta["programs"],
                "shared data or manifest changed")
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        info = shared_meta["audit"]
    else:
        rows = generate()
        info = audit(rows)
    tok, _, runtime = tokenizer(spec)
    files = {}
    atomic_text(root/"programs.jsonl", lines(rows))
    files["programs.jsonl"] = sha256(root/"programs.jsonl")
    sizes = {}
    for stage, count in CONFIG["counts"].items():
        plan = [encode(tok, q, spec.adapter) for q in questions(rows, stage)]
        require(len(plan) == len({q["id"] for q in plan}) == count, "question count")
        sizes[stage] = lengths(plan, rows)
        path = root/f"{stage}.plan.jsonl"
        atomic_text(path, lines(plan))
        files[path.name] = sha256(path)
    seal(root, dict(**meta, registration=registration, runtime=runtime,
                    audit=info, tokenization=sizes, files=files))
    print(json.dumps(dict(audit=info, tokenization=sizes, commit=meta["commit"],
                          model=registration["key"]), indent=2))


def validate(root, registration):
    frozen, man = unseal(root)
    require(man["registration"] == registration, "different model or shared design")
    require(man["runtime"]["tokenizer_revision"] == registration["model"]["revision"],
            "wrong tokenizer revision")
    if registration["shared"]:
        shared, shared_meta = unseal(root.parent/"shared")
        require(registration["shared"] == shared and
                shared_meta["programs"] == man["files"]["programs.jsonl"], "shared manifest mismatch")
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
    require(seal.is_file() and seal.read_text().strip() == checksum, "missing or invalid stage seal")
    out = root/"analysis"/stage
    out.mkdir(parents=True, exist_ok=True)
    atomic_text(out/"paired.jsonl", lines(answers))
    return answers, out


def pipeline(root, registration, collect=False):
    frozen, rows, plans, man = validate(root, registration)
    raw_root = root/"raw"
    if raw_root.exists():
        require(all(p.name in plans and p.is_dir() for p in raw_root.iterdir()),
                "unexpected raw stage")
    scorer = None

    def get_score():
        nonlocal scorer
        if scorer is None:
            scorer, hardware = cuda_scorer(ModelSpec(**registration["model"]), man["runtime"])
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
    result = dict(commit=man["commit"], manifest=frozen, registration=registration, stage1=gate, stage2=None,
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
        text.extend([f"Model {result['registration']['key']}", "", f"Commit `{result['commit']}`", "", f"Stage 1 path: {result['stage1']['path'] or 'none'}",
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


def execute(action, root, registration=None):
    if registration is None:
        registration = binding("qwen32", load_suite().models["qwen32"], None)
    if action == "freeze":
        root.mkdir(parents=True, exist_ok=False)
    if action in ("prepare", "resume"):
        root.mkdir(parents=True, exist_ok=True)
    require(root.is_dir(), "run directory missing")
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if action == "prepare" and (root/"raw").exists():
                validate(root, registration)
                print("Preflight verified existing manifest. Raw scores unchanged.")
                return
            report(root, dict(status="INVALID", error="Incomplete or interrupted run"))
            if action in ("prepare", "resume", "freeze") and not (root/"manifest.sha256").exists():
                require(not (root/"raw").exists() and not (root/"manifest.json").exists(),
                        "refusing to re-freeze an existing collection")
                freeze(root, registration)
            if action in ("prepare", "freeze"):
                validate(root, registration)
                report(root, dict(status="FROZEN", error="Ready for inference"))
                return
            result = pipeline(root, registration, collect=action in ("run", "resume"))
            report(root, result)
            print(result["status"], result["counts"])
        except Exception as error:
            report(root, dict(status="INVALID", error=f"{type(error).__name__}: {error}"))
            raise


def main():
    from lsf_suite import launch, worker
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "freeze", "run", "analyze", "freeze-all",
                                           "run-all", "analyze-all", "_worker"))
    parser.add_argument("root", nargs="?", type=Path, help="legacy single Qwen32 directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, help="suite directory (default runs/lsf-confirm-v1)")
    parser.add_argument("--model", help="one model key in the suite")
    parser.add_argument("--phase", choices=("prepare", "resume", "analyze"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == "audit":
        load_suite(args.config)
        print(audit(generate()))
    elif args.root is not None:
        if args.model or args.out or args.action not in ("run", "freeze", "analyze") or args.config != DEFAULT_CONFIG:
            parser.error("positional directory is only for the original Qwen32 commands")
        execute(args.action, args.root.resolve())
    elif args.action == "_worker":
        try:
            worker(args, execute)
        except Exception as exc:
            raise SystemExit(f"{args.model}: {type(exc).__name__}: {exc}") from exc
    else:
        if args.action.endswith("-all") == bool(args.model):
            parser.error("use either an -all action or a single --model")
        root = (args.out or Path("runs/lsf-confirm-v1")).resolve()
        launch(args.action.split("-")[0], root, args.config.resolve(), args.model)


if __name__ == "__main__":
    main()
