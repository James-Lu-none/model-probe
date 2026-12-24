"""Sequential subprocess orchestration. Keep the controller free of CUDA imports."""
import fcntl
import os
import subprocess
import sys
from pathlib import Path

from experiment import atomic_json, atomic_text
from lsf_confirm_compare import compare
from lsf_confirm_data import require
from lsf_confirm_io import read, shared_inputs
from model_registry import binding, load_suite

ENTRY = Path(__file__).with_name("lsf_confirm.py")
PHASES = {"freeze": "prepare", "run": "resume", "analyze": "analyze"}


def worker(args, execute):
    suite = load_suite(args.config)
    require(args.model in suite.keys and args.phase in PHASES.values(), "bad worker arguments")
    frozen = shared_inputs(args.out, suite)
    reg = binding(args.model, suite.models[args.model], frozen)
    execute(args.phase, args.out/args.model, reg)


def environment(spec, action):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    if action != "run":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif "CUDA_VISIBLE_DEVICES" in env:
        # Preserve scheduler-assigned ordinals, UUIDs and their order.
        ids = [v.strip() for v in env["CUDA_VISIBLE_DEVICES"].split(",") if v.strip()]
        env["CUDA_VISIBLE_DEVICES"] = ",".join(ids[:spec.gpus])
    else:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(spec.gpus)))
    return env


def invoke(root, config, key, spec, action):
    command = [sys.executable, str(ENTRY), "_worker", "--phase", PHASES[action],
               "--out", str(root), "--config", str(config), "--model", key]
    print(f"{action}: {key} ({spec.model_id})", flush=True)
    process = subprocess.run(command, env=environment(spec, action))
    if process.returncode:
        decision = root/key/"decision.json"
        if decision.is_file():
            result = read(decision)
            if result.get("status") == "INVALID":
                return result.get("error") or "invalid worker result"
        return f"worker exited {process.returncode}"
    return None


def launch(action, root, config, model=None):
    suite = load_suite(config)
    require(model is None or model in suite.keys, f"model not in suite: {model}")
    root.mkdir(parents=True, exist_ok=True)
    with (root/".suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = root/"comparison"
        out.mkdir(exist_ok=True)
        try:
            if action != "freeze":
                # Single-model repairs require a new full comparison before interpretation.
                marker(out, "PENDING", "Full comparison pending")
            frozen = shared_inputs(root, suite, create=action != "analyze")
            errors = {}
            for key in ([model] if model else suite.keys):
                try:
                    failure = invoke(root, config, key, suite.models[key], action)
                except (OSError, ValueError) as exc:
                    failure = f"{type(exc).__name__}: {exc}"
                if failure:
                    errors[key] = failure
                    print(f"{key}: INVALID ({failure})", file=sys.stderr)
            require(shared_inputs(root, suite) == frozen, "suite changed during execution")
            if model is None and action != "freeze":
                decision = compare(root, suite, frozen, errors)
                print(f"Suite: {decision['status']}  Primary: {decision['primary_status']}")
            elif errors:
                marker(out, "INVALID", str(errors))
            elif action == "freeze" and not (out/"decision.json").exists():
                marker(out, "PENDING", "Awaiting scores")
            if errors:
                raise SystemExit(f"Invalid workers: {', '.join(errors)}")
        except Exception as exc:
            marker(out, "INVALID", f"{type(exc).__name__}: {exc}")
            raise


def marker(out, status, message):
    atomic_json(out/"decision.json", dict(status=status, message=message))
    atomic_text(out/"SUMMARY.md", f"# {status}\n\n{message}\n")
