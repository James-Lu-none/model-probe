"""EXPLORATORY: continue numeric generations truncated at the 512-token budget, up to 1536.

The original strict decision and the recovery sensitivity analysis stay immutable. A finished
recovery directory is copied, its strict and relaxed results are reproduced on CPU, and only
truncated numeric samples are continued greedily from their exact saved token prefix. Every
other sample, readout and score is reused unchanged. Results are a separate sensitivity
analysis: no promotion of any decision and no Stage B.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import shutil

from experiment import atomic_json, atomic_text, sha256
from lsf_confirm_data import require
from lsf_confirm_io import digest, lines, read, seal, unseal
from sdc_pilot import model
import sdc_reason as original
import sdc_recover as recovery
from sdc_reason_backend import Backend, pad_id, readout_prompts, split_response
from sdc_reason_design import BATCH, MODES, dataset
from sdc_reason_stats import report
from sdc_recover_score import prepare, score
from sdc_recover_stats import observation, summarize

OLD_BUDGET = 512
EXTEND = dict(version="SDC-extend-1", budget=1536, old_budget=OLD_BUDGET,
              applies="R1/R2 numeric generations that hit the 512-token budget without EOS",
              method="Greedy continuation of the exact saved prompt and 512 generated tokens "
                     "for at most 1024 more tokens. Same strict parser, readouts, neutral control, "
                     "relaxed parser and position replay as the original and recovery runs.",
              check="Teacher-forced argmax over the saved 512-token prefix, reported, never filtered.",
              primary="Original strict decision unchanged", promotion=False, stage_B=False)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def plain(value):
    return json.loads(json.dumps(value))


def needs_extension(plan, sample):
    if not (sample["truncated"] and plan["budget"] == OLD_BUDGET):
        return False
    require(len(plan["tails"]) == 1 and len(sample["generated_ids"]) == OLD_BUDGET,
            "unexpected truncated numeric sample")
    return True


def base_results(base, rows, items):
    """Reproduce the immutable strict and relaxed results of the copied recovery run."""
    src = base/"source"
    frozen, manifest = unseal(src)
    require(manifest["model"] == plain(asdict(model())), "wrong model for this run")
    strict, controls = {}, {}
    for mode in ("P", *MODES):
        strict[mode], neutral = original.collect_mode(src, mode, rows, items, frozen, manifest, None)
        if mode in MODES:
            controls["N"+mode[1]] = neutral
    r0 = original.old_answers(jsonl(src/"R0.jsonl"), items, original.seals_from(manifest))
    rec_frozen, rec_manifest = unseal(base)
    require(rec_manifest["source"] == frozen, "recovery does not belong to its source")
    relaxed = {mode: recovery.recover_mode(base, mode, rows, items, rec_frozen, rec_manifest,
                                           strict[mode], None) for mode in MODES}
    return dict(frozen=frozen, manifest=manifest, strict=strict, controls=controls, R0=r0,
                relaxed=relaxed)


def verify_base(root, base, rows, items):
    data = base_results(base, rows, items)
    check = root/"check"
    shutil.rmtree(check, ignore_errors=True)
    check.mkdir()
    answers = dict(R0=data["R0"], **data["strict"], **data["controls"])
    result = report(check, rows, answers, data["frozen"], data["manifest"]["commit"])
    require(plain(result) == read(base/"source"/"decision.json") == read(base/"strict"/"decision.json"),
            "strict decision not reproduced")
    decision = read(base/"decision.json")
    for mode in MODES:
        edges = jsonl(base/"strict"/"analysis"/f"{mode}.directions.jsonl")
        info, _, _ = summarize(rows, data["relaxed"][mode], edges)
        passed = all(v["passed"] for v in info["checks"].values())
        require(plain(dict(**info["overall"], checks=info["checks"], passed=passed))
                == decision["secondary"][mode], f"{mode} relaxed result not reproduced")
    shutil.rmtree(check)
    return data


def chunks(targets, items):
    """Fixed composition: like tasks only, item order, at most BATCH samples."""
    groups = defaultdict(list)
    for i in targets:
        groups[items[i]["pair"][0]["task"]].append(i)
    for task in sorted(groups):
        indices = groups[task]
        for start in range(0, len(indices), BATCH):
            yield indices[start:start+BATCH]


def freeze(root, source):
    rows, items = dataset()
    base = root/"base"
    shutil.copytree(source, base, ignore=shutil.ignore_patterns(".lock"))
    data = verify_base(root, base, rows, items)
    targets = {}
    for mode in MODES:
        found = []
        for _, records in recovery.source_records(base/"source", mode, items):
            found.extend(i for i, plan, sample in records if needs_extension(plan, sample))
        targets[mode] = found = sorted(found)
        atomic_text(root/f"{mode}.targets.jsonl", lines(dict(index=i) for i in found))
    checksum = seal(root, dict(identity=original.identity(), extend=EXTEND,
                               base=dict(recovery_manifest=sha256(base/"manifest.json"),
                                         recovery_decision=sha256(base/"decision.json"),
                                         source_manifest=data["frozen"]),
                               runtime=data["manifest"]["runtime"],
                               targets={m: sha256(root/f"{m}.targets.jsonl") for m in MODES},
                               counts={m: len(v) for m, v in targets.items()}))
    print("FROZEN", checksum, {m: len(v) for m, v in targets.items()})


class Extender:
    def __init__(self, runtime, hardware):
        self.backend = Backend(model(), runtime)
        require(self.backend.hardware == hardware, "GPU or EOS settings changed")

    def prefix_check(self, prompt, old):
        torch, net = self.backend.torch, self.backend.net
        with torch.inference_mode():
            ids = torch.tensor([prompt+old], device=net.device)
            pred = net(input_ids=ids, use_cache=False).logits[0, len(prompt)-1:-1].argmax(-1).tolist()
        agree = [int(a == b) for a, b in zip(pred, old, strict=True)]
        first = next((k for k, v in enumerate(agree) if not v), None)
        return dict(agree=sum(agree), total=len(old), first_mismatch=first)

    def continue_batch(self, entries):
        """entries: (plan, old sample). Returns full samples at the extended budget."""
        torch, b = self.backend.torch, self.backend
        seqs = [plan["prompt_ids"]+old["generated_ids"] for plan, old in entries]
        width = max(map(len, seqs))
        extra = EXTEND["budget"]-OLD_BUDGET
        require(width+extra <= b.net.config.max_position_embeddings, "generation exceeds context")
        pad = pad_id(b.tok)
        inputs = [[pad]*(width-len(s))+s for s in seqs]
        masks = [[0]*(width-len(s))+[1]*len(s) for s in seqs]
        with torch.inference_mode():
            out = b.net.generate(input_ids=torch.tensor(inputs, device=b.net.device),
                                 attention_mask=torch.tensor(masks, device=b.net.device),
                                 generation_config=b.config, max_new_tokens=extra)
        new = out[:, width:].tolist()
        samples = []
        for (plan, old), tail in zip(entries, new, strict=True):
            full = old["generated_ids"]+tail
            full += [pad]*(EXTEND["budget"]-len(full))  # generate stops early once every row ends
            samples.append(split_response(b.tok, full, b.stops, EXTEND["budget"], True))
        return samples

    def batch(self, mode, rows, items, plans, olds, indices, neutral):
        entries = [(plans[i], olds[i]) for i in indices]
        samples = self.continue_batch(entries)
        results = []
        for i, sample in zip(indices, samples, strict=True):
            plan, pair = plans[i], items[i]["pair"]
            prompts = readout_prompts(plan, sample["work_ids"], neutral)
            scored = self.backend.score(self.backend.net, prompts, BATCH)
            n = len(plan["tails"])
            sample.update(scores=scored[:n], neutral=scored[n:])
            job = prepare(self.backend.tok, mode, rows[pair[0]["program"]], pair, sample)
            needed = job["repair"] or "index" in job["position"]
            supplement = score(self.backend, job, plan, sample, neutral) if needed else {}
            results.append(dict(index=i, old=digest(olds[i]), sample=sample, job=job,
                                supplement=supplement,
                                prefix=self.prefix_check(plan["prompt_ids"], olds[i]["generated_ids"])))
        return results


def load_mode(root, base, mode, rows, items, checksum, collect, engine):
    targets = [t["index"] for t in jsonl(root/f"{mode}.targets.jsonl")]
    plans = jsonl(base/"source"/f"{mode}.plan.jsonl")
    olds = {}
    for _, records in recovery.source_records(base/"source", mode, items):
        olds.update((i, sample) for i, _, sample in records)
    require(targets == [i for i in range(len(items)) if needs_extension(plans[i], olds[i])],
            "targets changed")
    neutral = read(base/"source"/"manifest.json")["neutral"]
    directory, boundary = root/"raw"/mode, root/f"{mode}.sha256"
    groups = list(chunks(targets, items))
    if collect and not boundary.exists():
        directory.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        require({p.name for p in directory.iterdir()} <= {f"{k:04d}.json" for k in range(len(groups))},
                "unexpected checkpoint")
    hashes, found = [], {}
    for k, indices in enumerate(groups):
        path = directory/f"{k:04d}.json"
        binding = dict(manifest=checksum, mode=mode, indices=indices)
        if not path.exists():
            require(collect and not boundary.exists(), f"missing {path}")
            results = engine().batch(mode, rows, items, plans, olds, indices, neutral)
            record = dict(**binding, samples=results)
            atomic_text(path, lines([dict(**record, checksum=digest(record))]))
        record = read(path)
        check = record.pop("checksum")
        require(check == digest(record) and all(record[x] == v for x, v in binding.items()),
                "corrupt checkpoint")
        for result in record["samples"]:
            require(result["old"] == digest(olds[result["index"]]), "wrong base sample")
            found[result["index"]] = result
        hashes.append(check)
        if collect and (k+1) % 10 == 0:
            print(mode, k+1, "/", len(groups), flush=True)
    if collect and not boundary.exists():
        atomic_text(boundary, digest(hashes)+"\n")
    require(boundary.exists() and boundary.read_text().strip() == digest(hashes), "unsealed "+mode)
    return plans, olds, found


def rates(checks):
    return {k: v["rate"] for k, v in checks.items()}


def pipeline(root, collect):
    checksum, manifest = unseal(root)
    require(manifest["identity"] == original.identity() and manifest["extend"] == EXTEND,
            "extension code changed")
    base = root/"base"
    require(sha256(base/"manifest.json") == manifest["base"]["recovery_manifest"]
            and sha256(base/"decision.json") == manifest["base"]["recovery_decision"], "base changed")
    for mode in MODES:
        require(sha256(root/f"{mode}.targets.jsonl") == manifest["targets"][mode], "targets mutated")
    rows, items = dataset()
    data = verify_base(root, base, rows, items)
    require(data["frozen"] == manifest["base"]["source_manifest"], "wrong source")
    hardware = read(base/"source"/"hardware.json")
    engine = None

    def acquire():
        nonlocal engine
        if engine is None:
            engine = Extender(manifest["runtime"], hardware)
        return engine

    strict = dict(R0=data["R0"], P=data["strict"]["P"])
    relaxed, extension = {}, {}
    for mode in MODES:
        plans, olds, found = load_mode(root, base, mode, rows, items, checksum, collect, acquire)
        records, neutral = list(data["strict"][mode]), list(data["controls"]["N"+mode[1]])
        answers = list(data["relaxed"][mode])
        for i, result in found.items():
            pair = items[i]["pair"]
            r = rows[pair[0]["program"]]
            sample = result["sample"]
            records[i], neutral[i] = original.evaluate(
                mode, sample, dict(plans[i], budget=EXTEND["budget"]), r, pair, hardware)
            answers[i] = observation(mode, r, pair, records[i], result["job"], sample, result["supplement"])
        strict[mode], strict["N"+mode[1]], relaxed[mode] = records, neutral, answers
        values = list(found.values())
        prefix = [v["prefix"] for v in values]
        extension[mode] = dict(
            extended=len(values),
            still_truncated=sum(v["sample"]["truncated"] for v in values),
            new_tokens=dict(Counter(min(len(v["sample"]["generated_ids"])//256*256, 1536) for v in values)),
            strict_valid=sum(bool(records[v["index"]]["valid"]) for v in values),
            strict_correct=sum(bool(records[v["index"]]["valid"] and records[v["index"]]["correct"])
                               for v in values),
            prefix_exact=sum(p["agree"] == p["total"] for p in prefix),
            prefix_agree=dict(n=sum(p["agree"] for p in prefix), total=sum(p["total"] for p in prefix)))
    out = root/"strict-extended"
    out.mkdir(exist_ok=True)
    strict_result = report(out, rows, strict, data["frozen"], data["manifest"]["commit"])
    atomic_json(out/"decision.json", strict_result)
    analysis = root/"analysis"
    analysis.mkdir(exist_ok=True)
    base_decision = read(base/"decision.json")
    secondary = {}
    for mode in MODES:
        edges = jsonl(out/"analysis"/f"{mode}.directions.jsonl")
        info, paired, cross = summarize(rows, relaxed[mode], edges)
        for name, values in (("answers", relaxed[mode]), ("directions", paired), ("cross", cross)):
            atomic_text(analysis/f"{mode}.{name}.jsonl", lines(values))
        atomic_json(analysis/f"{mode}.metrics.json", info)
        passed = all(v["passed"] for v in info["checks"].values())
        secondary[mode] = dict(**info["overall"], checks=info["checks"], passed=passed)
    decision = dict(status=base_decision["status"], exploratory=True, promotion=False, stage_B=False,
                    extend=EXTEND, manifest=checksum, original_strict=base_decision["strict"],
                    original_relaxed={m: base_decision["secondary"][m]["passed"] for m in MODES},
                    strict_extended=strict_result, relaxed_extended=secondary, extension=extension)
    text = ["# SDC budget extension (exploratory)", "",
            f"Original strict status — {base_decision['status']} (unchanged)",
            f"Strict status with numeric budget {EXTEND['budget']} — {strict_result['status']}", "",
            "Sensitivity only. Only numeric R1/R2 generations truncated at 512 tokens were continued.", ""]
    for mode in MODES:
        e = extension[mode]
        text.extend([f"## {mode}", "",
                     f"- extended {e['extended']}, still truncated at {EXTEND['budget']}: {e['still_truncated']}",
                     f"- strict valid after extension {e['strict_valid']}, correct {e['strict_correct']}",
                     f"- saved prefix reproduced exactly {e['prefix_exact']}/{e['extended']}, "
                     f"token agreement {e['prefix_agree']['n']}/{e['prefix_agree']['total']}", "",
                     "| Check | Strict | Relaxed | Strict extended | Relaxed extended | Minimum |",
                     "|---|---:|---:|---:|---:|---:|"])
        old_s, old_r = base_decision["strict"]["checks"][mode], base_decision["secondary"][mode]["checks"]
        new_s, new_r = strict_result["checks"][mode], secondary[mode]["checks"]
        for k in old_s:
            text.append(f"| {k} | {old_s[k]['rate']:.3f} | {old_r[k]['rate']:.3f} | "
                        f"{new_s[k]['rate']:.3f} | {new_r[k]['rate']:.3f} | {old_s[k]['minimum']:.2f} |")
        text.extend(["", f"Pass — strict {base_decision['strict']['passed'][mode]}, "
                         f"relaxed {base_decision['secondary'][mode]['passed']}, "
                         f"strict extended {strict_result['passed'][mode]}, "
                         f"relaxed extended {secondary[mode]['passed']}", ""])
    atomic_text(root/"SUMMARY.md", "\n".join(text)+"\n")
    atomic_json(root/"decision.json", decision)
    print("\n".join(text))


def execute(root, action, source=None):
    if action == "freeze":
        require(source and (source/".recovery").is_file()
                and not root.resolve().is_relative_to(source.resolve()),
                "use --source with a finished recovery directory")
        root.mkdir(parents=True, exist_ok=False)
        (root/".extend").touch()
    require((root/".extend").is_file(), "not an extension directory")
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
    parser.add_argument("--source", type=Path, help="finished sdc_recover directory")
    args = parser.parse_args()
    try:
        execute(args.root, args.action, args.source)
    except Exception as exc:
        raise SystemExit(f"INVALID {exc}") from exc


if __name__ == "__main__":
    main()
