"""Shared provenance and atomic freeze boundaries, CPU only."""
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from experiment import atomic_json, atomic_text, sha256
from lsf_confirm_data import CONFIG, check_history, equivalent, generate, require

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
                sources={str(p.relative_to(ROOT)): sha256(p)
                         for p in sorted((ROOT/"src").rglob("*.py"))})


def audit(rows):
    counts = Counter(kind for kind, _, _ in equivalent(rows))
    return dict(programs=len(rows), unique=len({r["source"] for r in rows}),
                history_sources=check_history(rows), pairs=dict(counts),
                diagnostic=sum(r["diagnostic"] for r in rows))


def seal(directory, manifest):
    atomic_json(directory/"manifest.json", manifest)
    checksum = sha256(directory/"manifest.json")
    atomic_text(directory/"manifest.sha256", checksum+"\n")
    return checksum


def unseal(directory):
    checksum = sha256(directory/"manifest.json")
    require(checksum == (directory/"manifest.sha256").read_text().strip(), "manifest mutated")
    return checksum, read(directory/"manifest.json")


def shared_inputs(root, suite, create=False):
    """Commit the model roster and the exact same bytes for every worker before inference."""
    shared = root/"shared"
    identity = dict(**provenance(), suite=suite.manifest())
    data = shared/"programs.jsonl"
    if create and not shared.exists():
        require(not any((root/key).exists() for key in suite.keys), "missing shared freeze")
        rows = generate()
        info = audit(rows)
        shared.mkdir()
        atomic_text(data, lines(rows))
        atomic_json(shared/"audit.json", info)
        return seal(shared, dict(**identity, audit=info, programs=sha256(data)))
    checksum, meta = unseal(shared)
    require(all(meta[k] == v for k, v in identity.items()), "suite, settings or code changed")
    require(meta["programs"] == sha256(data) and meta["audit"] == read(shared/"audit.json"),
            "shared data changed")
    return checksum
