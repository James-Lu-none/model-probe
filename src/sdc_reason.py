"""Freeze, run and replay the complete SDC reasoning comparison."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import fcntl
import json
from pathlib import Path

from adapters.base import tokenizer
from experiment import atomic_json, atomic_text, sha256
from lsf_confirm_data import require
from lsf_confirm_io import digest, lines, read, seal, unseal
from lsf_confirm_stats import paired
from sdc_pilot import identity as sdc_identity, model, model_key
from sdc_reason_backend import Backend
from sdc_reason_design import (BASE, BATCH, MODES, NEUTRAL, PROTOCOL, R0_MANIFEST, R0_SEALS,
                               STAGES, dataset, parse, plan_item, table_result, tokens)
from sdc_reason_stats import report


def identity():
    return dict(sdc_identity(), protocol=PROTOCOL, counts=PROTOCOL["budget"])


def baseline_seals(root):
    """qwen32 uses the pinned c93a5c2 seals. Exploratory models use their own sealed pilot."""
    if model_key() == "qwen32":
        return R0_SEALS
    return {s: (root/f"{s}.sha256").read_text().strip() for s in STAGES}


def seals_from(manifest):
    if model_key() == "qwen32":
        require("baseline_seals" not in manifest, "unexpected baseline seals")
        return R0_SEALS
    return manifest["baseline_seals"]


def baseline(root, items):
    """Read only the exact original freeze. No writes or calls to its pipeline."""
    checksum, manifest = unseal(root)
    if model_key() == "qwen32":
        require(checksum == R0_MANIFEST and manifest["commit"] == BASE, "wrong SDC baseline")
    else:
        # The exploratory pilot must come from this exact code and checkpoint.
        require(manifest["commit"] == sdc_identity()["commit"] and manifest["model"] == asdict(model()),
                "wrong SDC baseline")
    for stage in STAGES:
        path = root/f"{stage}.plan.jsonl"
        require(sha256(path) == manifest["files"][path.name], "baseline plan changed")
        expected = [q for it in items if it["stage"] == stage for q in it["pair"]]
        saved = [json.loads(line) for line in path.read_text().splitlines()]
        directory = root/"raw"/stage
        require(len(list(directory.glob("*.json"))) == len(saved), "baseline raw count")
        for i, (q, plan) in enumerate(zip(expected, saved, strict=True)):
            entry = read(directory/f"{i:04d}.json")
            check = entry.pop("checksum")
            require(all(plan[k] == v for k, v in q.items()) and check == digest(entry)
                    and entry["id"] == q["id"] and entry["manifest"] == checksum
                    and entry["prompt_hash"] == digest(plan), "baseline record mismatch")
            yield entry


def old_answers(entries, items, seals=None):
    seals = R0_SEALS if seals is None else seals
    raw = {e["id"]: e for e in entries}
    require(len(entries) == len(raw) == 4720, "R0 coverage")
    for stage in STAGES:
        subset = {q["id"]: raw[q["id"]] for it in items if it["stage"] == stage for q in it["pair"]}
        require(digest(subset) == seals[stage], f"wrong {stage} raw baseline")
    return paired([q for it in items for q in it["pair"]], raw)


def freeze(root, original):
    meta = identity()
    rows, items = dataset()
    old = list(baseline(original, items))
    seals = baseline_seals(original)
    old_answers(old, items, seals)
    tok, _, runtime = tokenizer(model())
    require(runtime["tokenizer_revision"] == model().revision, "wrong revision")
    _, old_manifest = unseal(original)
    require(runtime["template"] == old_manifest["runtime"]["template"], "changed chat template")
    files = {}

    def save(name, values):
        atomic_text(root/name, lines(values))
        files[name] = sha256(root/name)

    save("R0.jsonl", old)
    save("programs.jsonl", rows.values())
    save("questions.jsonl", items)
    for mode in ("P", *MODES):
        save(mode+".plan.jsonl", (plan_item(tok, rows, it, mode) for it in items))
    neutral = tokens(tok, NEUTRAL)
    require(neutral, "empty control")
    extra = {} if model_key() == "qwen32" else dict(baseline_seals=seals)
    return seal(root, dict(**meta, runtime=runtime, baseline_runtime=old_manifest["runtime"],
                           neutral=neutral, files=files, **extra))


def batches(items):
    """Batch only like tasks and budgets. Resume never re-groups a partial batch."""
    groups = defaultdict(list)
    for i, item in enumerate(items):
        q = item["pair"][0]
        groups[item["stage"], q["task"]].append(i)
    for indices in groups.values():
        for start in range(0, len(indices), BATCH):
            yield indices[start:start+BATCH]


def score_item(pair, values):
    raw = {q["id"]: dict(logp=s) for q, s in zip(pair, values, strict=True)}
    return paired(pair, raw)[0]


def evaluate(mode, sample, p, r, pair, hw):
    answer = score_item(pair, sample["scores"])
    if mode == "P":
        return answer, None
    q = pair[0]
    ids = sample["generated_ids"]
    stopped = ids[-1] in hw["eos"]
    require(0 < len(ids) <= p["budget"] and not any(v in hw["eos"] for v in ids[:-1])
            and stopped != sample["truncated"] and (stopped or len(ids) == p["budget"]),
            "inconsistent stop")
    work, natural = parse(sample["text"], not stopped, len(pair) == 1)
    require(natural == sample["natural"], "natural answer mismatch")
    table = table_result(work, r, q) if mode == "R2" and len(pair) == 2 else None
    usable = natural != -1 and (mode != "R2" or len(pair) == 1 or table is not None)
    answer.update(natural=natural, truncated=not stopped, valid=usable, table=table,
                  new_tokens=len(ids), work_tokens=len(sample["work_ids"]))
    return answer, score_item(pair, sample["neutral"])


def collect_mode(root, mode, rows, items, checksum, manifest, get_backend, shard=None):
    plans = [json.loads(s) for s in (root/f"{mode}.plan.jsonl").read_text().splitlines()]
    require([p["question"] for p in plans] == [i["pair"][0]["question"] for i in items], "plan order")
    chunks = list(batches(items))
    directory = root/"raw"/mode
    boundary = root/f"{mode}.sha256"
    env = root/"hardware.json"
    if get_backend and not boundary.exists():
        directory.mkdir(parents=True, exist_ok=True)
    require(directory.is_dir(), "missing "+mode)
    # Concurrent shards may leave atomic_text temporaries in flight; the unsharded
    # finalizing run always checks the directory strictly.
    names = {p.name for p in directory.iterdir() if not (shard and p.name.startswith("tmp"))}
    require(names <= {f"{i:04d}.json" for i in range(len(chunks))}, "unexpected checkpoint")
    if shard and boundary.exists():
        return None

    hardware = read(env) if env.exists() else None
    records, controls, hashes = {}, {}, []
    for j, indices in enumerate(chunks):
        path = directory/f"{j:04d}.json"
        binding = dict(manifest=checksum, mode=mode, indices=indices)
        if shard and (path.exists() or j % shard[1] != shard[0]):
            # Shards only fill their own missing batches. Fixed batch composition keeps each
            # checkpoint independent of the worker that computed it.
            continue
        if not path.exists():
            require(get_backend and not boundary.exists(), f"missing {path}")
            backend = get_backend()
            hardware = backend.hardware
            samples = backend.collect(mode, [plans[i] for i in indices], manifest["neutral"])
            record = dict(**binding, samples=samples, hardware=digest(hardware))
            atomic_text(path, lines([dict(**record, checksum=digest(record))]))
        require(hardware is not None, "missing hardware")
        record = read(path)
        check = record.pop("checksum")
        require(check == digest(record) and record["hardware"] == digest(hardware)
                and all(record[k] == v for k, v in binding.items()), "corrupt checkpoint")
        hashes.append(check)
        for i, sample in zip(indices, record["samples"], strict=True):
            pair = items[i]["pair"]
            r = rows[pair[0]["program"]]
            records[i], controls[i] = evaluate(mode, sample, plans[i], r, pair, hardware)
        if get_backend and (j+1) % 20 == 0:
            print(mode, j+1, "/", len(chunks), flush=True)
    if shard:
        return None
    seal_hash = digest(hashes)
    if not boundary.exists() and get_backend:
        atomic_text(boundary, seal_hash+"\n")
    require(boundary.read_text().strip() == seal_hash, "unsealed or changed "+mode)
    return [records[i] for i in range(len(items))], [controls[i] for i in range(len(items))]


def pipeline(root, collect=False, shard=None):
    checksum, manifest = unseal(root)
    for k, v in identity().items():
        require(manifest[k] == v, f"changed {k}")
    for name, value in manifest["files"].items():
        require(sha256(root/name) == value, f"mutated {name}")
    rows, items = dataset()
    require(lines(rows.values()) == (root/"programs.jsonl").read_text() and
            lines(items) == (root/"questions.jsonl").read_text(), "question or source mismatch")
    old = [json.loads(s) for s in (root/"R0.jsonl").read_text().splitlines()]
    answers = dict(R0=old_answers(old, items, seals_from(manifest)))
    backend = None
    raw = root/"raw"
    if raw.exists():
        require(all(p.name in ("P", *MODES) and p.is_dir() for p in raw.iterdir()), "extra raw mode")
        if any(raw.glob("*/*.json")):
            require((root/"hardware.json").is_file(), "hardware missing")

    def acquire():
        nonlocal backend
        if backend is None:
            backend = Backend(model(), manifest["runtime"])
            env = root/"hardware.json"
            if env.exists():
                require(read(env) == backend.hardware, "hardware changed")
            else:
                atomic_json(env, backend.hardware)
        return backend

    if shard:
        require(collect, "shards only collect")
        for mode in ("P", *MODES):
            collect_mode(root, mode, rows, items, checksum, manifest, acquire, shard)
        return None
    for mode in ("P", *MODES):
        answers[mode], neutral = collect_mode(root, mode, rows, items, checksum, manifest,
                                              acquire if collect else None)
        if mode in MODES:
            answers["N"+mode[1]] = neutral
    return report(root, rows, answers, checksum, manifest["commit"])


def execute(root, action, original=None, shard=None):
    if action == "freeze":
        require(original and original.is_dir(), "provide --baseline pointing to the original SDC directory")
        root.mkdir(parents=True, exist_ok=False)
        (root/".reason-run").touch()
    require((root/".reason-run").is_file(), "not a reasoning run")
    require(shard is None or action == "run", "--shard applies to run only")
    with (root/".reason-lock").open("a") as lock:
        # Shards share the lock with each other but never with a finalizing run.
        fcntl.flock(lock, (fcntl.LOCK_SH if shard else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        if shard:
            try:
                pipeline(root, True, shard)
            except Exception as exc:
                atomic_text(root/f"shard-{shard[0]}-of-{shard[1]}.error", str(exc)+"\n")
                raise
            print(f"SHARD {shard[0]}/{shard[1]} done; finish with an unsharded run")
            return
        try:
            if action == "freeze":
                print("FROZEN", freeze(root, original), PROTOCOL["budget"])
                return
            result = pipeline(root, action == "run")
            atomic_json(root/"decision.json", result)
            print(result["status"])
        except Exception as exc:
            atomic_json(root/"decision.json", dict(status="INVALID", error=str(exc)))
            atomic_text(root/"SUMMARY.md", "# INVALID\n\n"+str(exc)+"\n")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "freeze", "run", "analyze"))
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--shard", help="K/N: run only batches j with j %% N == K (run action)")
    args = parser.parse_args()
    shard = None
    if args.shard:
        k, _, n = args.shard.partition("/")
        if not (k.isdigit() and n.isdigit() and 0 <= int(k) < int(n)):
            parser.error("--shard must be K/N with 0 <= K < N")
        shard = (int(k), int(n))
    if args.action == "audit":
        _, items = dataset()
        if args.baseline:
            old_answers(list(baseline(args.baseline, items)), items, baseline_seals(args.baseline))
        print(PROTOCOL["budget"])
        return
    if not args.root:
        parser.error("run directory required")
    try:
        execute(args.root, args.action, args.baseline, shard)
    except Exception as exc:
        raise SystemExit(f"INVALID {exc}") from exc


if __name__ == "__main__":
    main()
