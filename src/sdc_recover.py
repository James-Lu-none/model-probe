"""Read-only recovery of a sealed SDC reasoning run. No new generation."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import shutil

from adapters.base import tokenizer
from experiment import atomic_json, atomic_text, sha256
from lsf_confirm_data import require
from lsf_confirm_io import digest, lines, read, seal, unseal
from sdc_pilot import model
import sdc_reason as original
from sdc_reason_design import MODES, dataset
from sdc_reason_backend import Backend
from sdc_recover_score import prepare, score
from sdc_recover_stats import observation, parser_report, summarize

PREVIOUS = "8f82b03e9813a4c82ac517368e0da53638c06f58"
RECOVERY = dict(version="SDC-recovery-1", primary="Immutable original strict decision",
                secondary="Relaxed parsing at the same thresholds, no promotion. No Stage B.",
                position="Teacher-forced replay of exact generated prefix, preserving casing and space. "
                         "Original decode logits were not recorded. Unaligned cases excluded with coverage.",
                fallback="No unmarked readouts. Complete tables can be analyzed independently of final formatting.")


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def snapshot(source, target):
    """Copy a whitelist of immutable inputs, never modify the original run."""
    required = ["manifest.json", "manifest.sha256", "programs.jsonl", "questions.jsonl", "R0.jsonl",
                "decision.json", "hardware.json", "SUMMARY.md"]
    require({d.name for d in (source/"raw").iterdir()} == {"P", *MODES}, "unexpected raw modes")
    for mode in ("P", *MODES):
        required.extend([mode+".plan.jsonl", mode+".sha256"])
        paths = sorted((source/"raw"/mode).iterdir())
        require(all(p.name == f"{i:04d}.json" for i,p in enumerate(paths)), "source checkpoint names")
        required.extend(str(p.relative_to(source)) for p in paths)
    for name in required:
        path = target/name
        path.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source/name, path)


def verify_source(root, identity, rows, items):
    src = root/"source"
    frozen, manifest = unseal(src)
    require(manifest["commit"] in (PREVIOUS, identity["commit"]), "unsupported source revision")
    expected = identity["sources"]
    if manifest["commit"] == PREVIOUS:
        expected = {k:v for k,v in expected.items() if not k.startswith("src/sdc_recover")}
    require(manifest["sources"] == expected and all(manifest[k] == identity[k]
            for k in ("counts","protocol","model")), "incompatible source or protocol")
    files = ["R0.jsonl", "programs.jsonl", "questions.jsonl", "P.plan.jsonl",
             "R1.plan.jsonl", "R2.plan.jsonl"]
    for name in files:
        require(sha256(src/name) == manifest["files"][name], "mutated input "+name)
    require(lines(rows.values()) == (src/"programs.jsonl").read_text()
            and lines(items) == (src/"questions.jsonl").read_text(), "changed design")
    answers = dict(R0=original.old_answers(jsonl(src/"R0.jsonl"), items, original.seals_from(manifest)))
    for mode in ("P", *MODES):
        answers[mode], neutral = original.collect_mode(src, mode, rows, items, frozen, manifest, None)
        if mode in MODES:
            answers["N"+mode[1]] = neutral
    strict = root/"strict"
    strict.mkdir(exist_ok=True)
    result = original.report(strict, rows, answers, frozen, manifest["commit"])
    require(result == read(src/"decision.json"), "strict decision mismatch")
    atomic_json(strict/"decision.json", result)
    return frozen, manifest, answers


def source_records(src, mode, items):
    plans = jsonl(src/f"{mode}.plan.jsonl")
    for j, indices in enumerate(original.batches(items)):
        record = read(src/"raw"/mode/f"{j:04d}.json")
        yield j, [(i, plans[i], sample) for i,sample in zip(indices, record["samples"], strict=True)]


def write_parsing(root, mode, rows, items, jobs, strict):
    directory = root/"parsing"
    directory.mkdir(exist_ok=True)
    records, metrics = parser_report(rows, items, jobs, strict)
    atomic_text(directory/f"{mode}.jsonl", lines(records))
    atomic_json(directory/f"{mode}.json", metrics)


def freeze(root, source):
    identity = original.identity()
    rows, items = dataset()
    snapshot(source, root/"source")
    frozen, manifest, strict = verify_source(root, identity, rows, items)
    tok, _, runtime = tokenizer(model())
    require(runtime == manifest["runtime"], "restore the original tokenizer and environment")
    hashes, counts = {}, {}
    for mode in MODES:
        jobs, totals = [None]*len(items), Counter()
        for _, records in source_records(root/"source", mode, items):
            for i, _, sample in records:
                pair = items[i]["pair"]
                job = prepare(tok, mode, rows[pair[0]["program"]], pair, sample)
                jobs[i] = job
                totals["original_position"] += int("index" in job["position"])
                totals["readout_scores"] += int(job["repair"])*len(pair)
                totals["neutral_scores"] += int(job["neutral"])*len(pair)
                totals["unavailable"] += int(not job["reasoning_available"])
        write_parsing(root, mode, rows, items, jobs, strict[mode])
        path = root/f"{mode}.jobs.jsonl"
        atomic_text(path, lines(jobs))
        hashes[mode], counts[mode] = sha256(path), dict(totals)
    checksum = seal(root, dict(identity=identity, recovery=RECOVERY, source=frozen, runtime=runtime,
                               original_seals={m:sha256(root/"source"/(m+".sha256")) for m in ("P",*MODES)},
                               jobs=hashes, counts=counts))
    print("FROZEN", checksum, counts)


def recover_mode(root, mode, rows, items, checksum, manifest, strict, get_backend):
    path = root/f"{mode}.jobs.jsonl"
    require(sha256(path) == manifest["jobs"][mode], "jobs mutated")
    jobs = jsonl(path)
    require([p["question"] for p in jobs] == [it["pair"][0]["question"] for it in items], "wrong IDs")
    write_parsing(root, mode, rows, items, jobs, strict)
    src = root/"source"
    neutral = read(src/"manifest.json")["neutral"]
    directory, boundary = root/"raw"/mode, root/(mode+".sha256")
    if get_backend and not boundary.exists():
        directory.mkdir(exist_ok=True, parents=True)
    n = len(list(original.batches(items)))
    require({p.name for p in directory.iterdir()} <= {f"{i:04d}.json" for i in range(n)},
            "extra checkpoint")
    hashes, answers = [], [None]*len(items)
    for j, records in source_records(src, mode, items):
        dest = directory/f"{j:04d}.json"
        binding = dict(manifest=checksum, mode=mode, batch=j)
        if not dest.exists():
            require(get_backend and not boundary.exists(), f"missing checkpoint {dest}")
            samples = []
            for i, plan, sample in records:
                job = jobs[i]
                needed = job["repair"] or "index" in job["position"]
                samples.append(score(get_backend(), job, plan, sample, neutral) if needed else {})
            record = dict(**binding, samples=samples)
            atomic_text(dest, lines([dict(**record, checksum=digest(record))]))
        record = read(dest)
        check = record.pop("checksum")
        require(check == digest(record) and all(record[k] == v for k,v in binding.items()),
                "corrupt supplemental scores")
        hashes.append(check)
        for (i, _, sample), result in zip(records, record["samples"], strict=True):
            pair = items[i]["pair"]
            answers[i] = observation(mode, rows[pair[0]["program"]], pair, strict[i],
                                     jobs[i], sample, result)
        if get_backend and (j+1) % 25 == 0:
            print(mode, j+1, "/", n, flush=True)
    if get_backend and not boundary.exists():
        atomic_text(boundary, digest(hashes)+"\n")
    require(digest(hashes) == boundary.read_text().strip(), "supplemental seal mismatch")
    return answers


def pipeline(root, collect):
    frozen, manifest = unseal(root)
    identity = original.identity()
    require(manifest["identity"] == identity and manifest["recovery"] == RECOVERY, "recovery code changed")
    for mode, old in manifest["original_seals"].items():
        require(sha256(root/"source"/(mode+".sha256")) == old, "source seal changed")
    rows, items = dataset()
    checksum, old, strict = verify_source(root, identity, rows, items)
    require(checksum == manifest["source"] and old["runtime"] == manifest["runtime"], "wrong source")
    if (root/"raw").exists():
        require(all(p.name in MODES for p in (root/"raw").iterdir()), "extra recovery mode")
    engine = None

    def acquire():
        nonlocal engine
        if engine is None:
            engine = Backend(model(), manifest["runtime"])
            require(engine.hardware == read(root/"source"/"hardware.json"), "GPU or EOS settings changed")
        return engine

    out = root/"analysis"
    out.mkdir(exist_ok=True)
    primary = read(root/"strict"/"decision.json")
    decision = dict(status=primary["status"], strict=primary, manifest=frozen, secondary={},
                    recovery_commit=identity["commit"], counts=manifest["counts"], stage_B=False)
    message = ["# SDC recovery", "", f"Original strict status — {primary['status']}", "",
               "Secondary sensitivity only. Position scores are recomputed from saved token prefixes.", ""]
    for mode in MODES:
        answers = recover_mode(root, mode, rows, items, frozen, manifest, strict[mode],
                               acquire if collect else None)
        edges = jsonl(root/"strict"/"analysis"/f"{mode}.directions.jsonl")
        info, paired, cross = summarize(rows, answers, edges)
        for name, records in (("answers",answers), ("directions",paired), ("cross",cross)):
            atomic_text(out/f"{mode}.{name}.jsonl", lines(records))
        atomic_json(out/f"{mode}.metrics.json", info)
        passed = all(v["passed"] for v in info["checks"].values())
        decision["secondary"][mode] = dict(**info["overall"], checks=info["checks"], passed=passed)
        message.append(f"- {mode} relaxed sensitivity pass = {passed}")
        for name in ("strict_format", "relaxed_format", "reasoning_available", "answer_parseable",
                     "table_parseable", "position_coverage"):
            v = info["overall"][name]
            if v["total"]:
                message.append(f"  - {name} {v['n']}/{v['total']}")
    atomic_text(root/"SUMMARY.md", "\n".join(message)+"\n")
    atomic_json(root/"decision.json", decision)
    print("\n".join(message))


def execute(root, action, source=None):
    if action == "freeze":
        require(source and source.is_dir() and not root.resolve().is_relative_to(source.resolve()),
                "use --source with a separate original run")
        root.mkdir(parents=True, exist_ok=False)
        (root/".recovery").touch()
    require((root/".recovery").is_file(), "not a recovery directory")
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if action == "freeze":
                freeze(root, source)
            else:
                pipeline(root, action == "run")
        except Exception as exc:
            atomic_json(root/"decision.json", dict(status="INVALID", error=str(exc)))
            atomic_text(root/"SUMMARY.md", "# INVALID\n\n"+str(exc)+"\n")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "analyze"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    try:
        execute(args.root, args.action, args.source)
    except Exception as exc:
        raise SystemExit(f"INVALID {exc}") from exc


if __name__ == "__main__":
    main()
