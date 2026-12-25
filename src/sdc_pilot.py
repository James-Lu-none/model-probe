"""Independent, single-model entry point for the SDC feasibility pilot."""
import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path

from adapters.base import cuda_scorer, encode, tokenizer
from experiment import atomic_json, atomic_text, sha256
from lsf_confirm import stage_data
from lsf_confirm_data import require
from lsf_confirm_io import lines, provenance, read, seal, unseal
from model_registry import load_suite
from sdc_data import COUNTS, STAGES, audit, generate, questions
from sdc_stats import PROTOCOL, analyze


# EXPLORATORY replication checkpoints, selected with SDC_MODEL. The preregistered pilot is qwen32.
# Devstral is excluded: its Tekken encoder has no HF chat template for the multi-turn readout.
EXPLORATORY = ("qwen7", "qwen14", "llama8", "qwen72", "llama70", "qwen235")


def model_key():
    return os.environ.get("SDC_MODEL", "qwen32")


def model():
    key = model_key()
    require(key == "qwen32" or key in EXPLORATORY, f"unsupported SDC model {key!r}")
    spec = load_suite().models[key]
    if key == "qwen32":
        require((spec.model_id, spec.revision, spec.adapter, spec.gpus) ==
                ("Qwen/Qwen2.5-Coder-32B-Instruct", "381fc969f78efac66bc87ff7ddeadb7e73c218a7",
                 "huggingface", 1), "unexpected checkpoint or layout")
    else:
        require(spec.adapter == "huggingface", "unsupported adapter")
    return spec


def identity():
    meta = provenance()
    meta.pop("config")
    return dict(**meta, model=asdict(model()), protocol=PROTOCOL, counts=COUNTS)


def freeze(root):
    require(not (root/"manifest.json").exists(), "already frozen")
    meta = identity()
    rows = generate()
    info = audit(rows)
    spec = model()
    tok, _, runtime = tokenizer(spec)
    require(runtime["tokenizer_revision"] == spec.revision, "different tokenizer revision")
    atomic_text(root/"programs.jsonl", lines(rows))
    files = {"programs.jsonl": sha256(root/"programs.jsonl")}
    for stage in STAGES:
        plan = [encode(tok, q, spec.adapter) for q in questions(rows, stage)]
        path = root/f"{stage}.plan.jsonl"
        atomic_text(path, lines(plan))
        files[path.name] = sha256(path)
    return seal(root, dict(**meta, runtime=runtime, audit=info, files=files))


def validate(root):
    frozen, manifest = unseal(root)
    for key, value in identity().items():
        require(manifest[key] == value, f"changed {key}")
    require(manifest["runtime"]["tokenizer_revision"] == manifest["model"]["revision"],
            "tokenizer mismatch")
    rows = generate()
    require(audit(rows) == manifest["audit"], "design mismatch")
    require(lines(rows) == (root/"programs.jsonl").read_text(), "source or oracle mismatch")
    for name in ["programs.jsonl", *(s+".plan.jsonl" for s in STAGES)]:
        require(sha256(root/name) == manifest["files"][name], f"mutated {name}")
    plans = {}
    for s in STAGES:
        plan = [json.loads(line) for line in (root/f"{s}.plan.jsonl").read_text().splitlines()]
        for saved, expected in zip(plan, questions(rows, s), strict=True):
            require(all(saved[k] == v for k, v in expected.items()), "plan mismatch")
        plans[s] = plan
    return frozen, manifest, rows, plans


def pipeline(root, collect):
    frozen, manifest, rows, plans = validate(root)
    raw, hardware = root/"raw", root/"hardware.json"
    if raw.exists():
        require(all(p.is_dir() and p.name in STAGES for p in raw.iterdir()), "unknown stage")
        if any(raw.glob("*/*.json")):
            require(hardware.is_file(), "missing hardware record")
    scorer = None

    def get_score():
        nonlocal scorer
        if scorer is None:
            scorer, hw = cuda_scorer(model(), manifest["runtime"])
            if hardware.exists():
                require(read(hardware) == hw, "hardware changed")
            else:
                atomic_json(hardware, hw)
        return scorer

    result = dict(commit=manifest["commit"], manifest=frozen, model=manifest["model"],
                  counts={}, stages={})
    for stage in STAGES:
        if stage == "B" and result["status"] != "PASS":
            require(not (raw/"B").exists() and not (root/"B.sha256").exists(), "B after failed gate")
            break
        answers, out = stage_data(root, stage, plans[stage], frozen, get_score if collect else None)
        prev = result["stages"].get("A0", {})
        info = analyze(stage, rows, answers, out, prev.get("baseline_control"))
        result["stages"][stage] = info
        result["counts"][stage] = len(plans[stage])
        result["status"] = info["status"]
        print(stage, info["status"], flush=True)
    return result


def execute(root, action):
    if action == "freeze":
        root.mkdir(parents=True, exist_ok=False)
        (root/".sdc-run").touch()
    require(root.is_dir(), "missing run directory")
    with (root/".sdc.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if action == "freeze":
                print("FROZEN", freeze(root), COUNTS)
                return
            require((root/".sdc-run").is_file(), "not an SDC run")
            result = pipeline(root, action == "run")
        except Exception as exc:
            if (root/".sdc-run").is_file():
                atomic_json(root/"decision.json", dict(status="INVALID", error=str(exc)))
                atomic_text(root/"SUMMARY.md", "# INVALID\n\n"+str(exc)+"\n")
            raise
        atomic_json(root/"decision.json", result)
        report = [f"# SDC feasibility · {result['status']}", "", result["commit"], ""]
        for s, info in result["stages"].items():
            report.append(f"- {s} · {result['counts'][s]} · {info['status']}")
            if s == "B":
                report.append(f"- Balanced accuracy {info['balanced']['ba']:.3f}")
                report.append(f"- Joint direction {info['joint_direction']['rate']:.3f}")
        atomic_text(root/"SUMMARY.md", "\n".join(report)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "freeze", "run", "analyze"))
    parser.add_argument("root", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "audit":
        print(json.dumps(audit(generate()), indent=2))
        return
    if args.root is None:
        parser.error("run directory required")
    try:
        execute(args.root, args.action)
    except Exception as exc:
        raise SystemExit(f"INVALID {exc}") from exc


if __name__ == "__main__":
    main()
