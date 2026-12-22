"""Stage 1: build programs.jsonl, splits.json, oracle_audit.json with all Section 4.2 gates."""
from __future__ import annotations

import argparse
import ast
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from programs import INPUTS, generate, sha  # noqa: E402
from runlog import RunLog  # noqa: E402
from experiment import atomic_json, atomic_text, sha256  # noqa: E402


def check_gates(rows):
    fails, audit = [], {}

    def fail(msg):
        fails.append(msg)

    # counts
    by_split = collections.Counter(r["split"] for r in rows)
    audit["counts"] = {"total": len(rows), "by_split": dict(by_split),
                       "by_split_variant": {s: dict(collections.Counter(r["variant"] for r in rows if r["split"] == s)) for s in by_split}}
    if len(rows) != 1152 or by_split != {"train": 576, "dev": 288, "test": 288}:
        fail(f"unexpected counts {by_split}")

    # 1. oracle: interpreter truth table vs independent expected expression
    mism = [r["program_id"] for r in rows if r["truth_table"] != r["expected_truth_table"]]
    if mism:
        fail(f"truth table != expected for {mism[:5]}")
    audit["truth_table_vs_expected_mismatches"] = len(mism)

    blocks = collections.defaultdict(dict)
    for r in rows:
        blocks[r["block_id"]][r["variant"]] = r
    conflicts01 = []
    per_block_fail = []
    for bid, v in blocks.items():
        sm = v["A"]["slot_map"]
        pos = {k: INPUTS.index(sm[k]) for k in "uvw"}
        exp = {  # expected S/F per variant in slot terms
            "A": ({"u": 1, "v": 1, "w": 1}, {"u": 0, "v": 1, "w": 1}),
            "B": ({"u": 1, "v": 1, "w": 1}, {"u": 1, "v": 0, "w": 1}),
            "A0": ({"u": 0, "v": 1, "w": 1}, {"u": 0, "v": 1, "w": 1}),
            "B0": ({"u": 1, "v": 0, "w": 1}, {"u": 1, "v": 0, "w": 1}),
        }
        for var, (es, ef) in exp.items():
            r = v[var]
            for k in "uvw":
                if int(r["S"][pos[k]]) != es[k] or int(r["F"][pos[k]]) != ef[k]:
                    per_block_fail.append((r["program_id"], k))
                if int(r["N"][pos[k]]) != 1 - int(r["F"][pos[k]]):
                    per_block_fail.append((r["program_id"], "N"))
            for i in range(3):
                if r["S"][i] == "0" and r["F"][i] == "1":
                    conflicts01.append(r["program_id"])
        if v["A"]["truth_table"] != v["A0"]["truth_table"] or v["B"]["truth_table"] != v["B0"]["truth_table"]:
            per_block_fail.append((bid, "control truth table differs"))
    if conflicts01:
        fail(f"STOP: (S,F)=(0,1) found in {conflicts01[:5]}")
    if per_block_fail:
        fail(f"label check failed: {per_block_fail[:5]}")
    audit["S0F1_conflicts"] = len(conflicts01)
    audit["block_label_failures"] = len(per_block_fail)

    # 3. per family balance of main-sample F labels per focus input
    bal = {}
    for fam in sorted({r["family"] for r in rows}):
        bal[fam] = {}
        for i, n in enumerate(INPUTS):
            labs = [r["F"][i] for r in rows if r["family"] == fam and r["variant"] in ("A", "B")
                    and r["slot_map"]["w"] != n]
            c = collections.Counter(labs)
            bal[fam][n] = dict(c)
            if c["0"] != c["1"]:
                fail(f"unbalanced {fam} {n}: {c}")
    audit["main_F_balance_per_family_input"] = bal

    # 4. hashes / duplicates across splits
    def dup_report(key):
        m = collections.defaultdict(set)
        for r in rows:
            m[r[key]].add((r["split"], r["program_id"]))
        within, cross = [], []
        for h, s in m.items():
            if len(s) > 1:
                (cross if len({x[0] for x in s}) > 1 else within).append(sorted(x[1] for x in s))
        return within, cross

    for key in ("source_hash", "ast_hash"):
        within, cross = dup_report(key)
        main_dups = [g for g in within + cross if any(p.endswith(("-A", "-B")) for p in g)]
        audit[f"duplicates_{key}"] = {"within_split": within, "cross_split": cross}
        if main_dups:
            fail(f"main-sample duplicates by {key}: {main_dups[:3]}")
    sk = collections.defaultdict(set)
    for r in rows:
        sk[r["skeleton_hash"]].add(r["split"])
    audit["skeleton_cross_split"] = sum(1 for s in sk.values() if len(s) > 1)
    if audit["skeleton_cross_split"]:
        fail("template skeleton shared across splits")

    # 5. block integrity and truth-table intersection
    for bid, v in blocks.items():
        if len({r["split"] for r in v.values()}) != 1:
            fail(f"block {bid} spans splits")
    tts = {s: {r["truth_table"] for r in rows if r["split"] == s} for s in by_split}
    audit["truth_tables"] = {
        "distinct_total": len({r["truth_table"] for r in rows}),
        "count_per_table": dict(collections.Counter(r["truth_table"] for r in rows)),
        "distinct_per_split": {s: len(t) for s, t in tts.items()},
        "intersection_all_splits": len(set.intersection(*tts.values())),
        "train_dev": len(tts["train"] & tts["dev"]), "train_test": len(tts["train"] & tts["test"]),
        "dev_test": len(tts["dev"] & tts["test"]),
        "note": "Unseen templates are tested, not unseen functions.",
    }
    if audit["truth_tables"]["distinct_total"] != 18 or set(audit["truth_tables"]["count_per_table"].values()) != {64}:
        fail("expected 18 truth tables x 64")

    # 6. surface shortcuts
    audit["surface_shortcuts"] = surface_report(rows)
    return fails, audit


def _r_names(src):
    """Order of input-name occurrences in the r = ... line (source order)."""
    line = src.splitlines()[1]
    tree = ast.parse(line.strip())
    names = [(n.col_offset, n.id) for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in INPUTS]
    return [n for _, n in sorted(names)]


def surface_report(rows):
    out = {}
    for fam in sorted({r["family"] for r in rows}):
        items = []
        for r in rows:
            if r["family"] != fam or r["variant"] not in ("A", "B"):
                continue
            names = _r_names(r["source"])
            cnt = collections.Counter(names)
            for slot in ("u", "v"):
                n = r["slot_map"][slot]
                f = int(r["F"][INPUTS.index(n)])
                other = r["slot_map"]["v" if slot == "u" else "u"]
                items.append(dict(f=f, cnt=cnt[n], cnt_other=cnt[other], first=int(names[0] == n), last=int(names[-1] == n),
                                  most=1 if cnt[n] > cnt[other] else (0 if cnt[n] < cnt[other] else -1),
                                  has_cmp=int(("==" in r["source"]) or ("!=" in r["source"]))))

        def ba(pred):
            pos = [p for p, it in zip(pred, items) if it["f"] == 1]
            neg = [p for p, it in zip(pred, items) if it["f"] == 0]
            return round((sum(p == 1 for p in pos) / len(pos) + sum(p == 0 for p in neg) / len(neg)) / 2, 4)

        out[fam] = {
            "n_items": len(items),
            "rule_most_frequent_BA(tie=wrong)": ba([1 if it["most"] == 1 else (0 if it["most"] == 0 else -1) for it in items]),
            "rule_most_frequent_ties": sum(it["most"] == -1 for it in items),
            "rule_last_appearing_BA": ba([it["last"] for it in items]),
            "rule_first_appearing_BA": ba([it["first"] for it in items]),
            "mean_count_by_F": {str(k): sum(it["cnt"] for it in items if it["f"] == k) / max(1, sum(it["f"] == k for it in items)) for k in (0, 1)},
            "has_comparison": items[0]["has_cmp"],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    log = RunLog(run)
    with log.step("1_data", inputs={"programs.py": sha(Path(__file__).with_name("programs.py").read_text())}):
        rows = generate()
        fails, audit = check_gates(rows)
        audit["gate_failures"] = fails
        audit["passed"] = not fails
        atomic_text(run / "programs.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        audit["programs_sha256"] = sha256(run / "programs.jsonl")
        audit["generator_sha256"] = sha256(Path(__file__).with_name("programs.py"))
        splits = {s: sorted({r["block_id"] for r in rows if r["split"] == s}) for s in ("train", "dev", "test")}
        splits["families"] = {f: next(r["split"] for r in rows if r["family"] == f) for f in sorted({r["family"] for r in rows})}
        atomic_json(run / "splits.json", splits)
        atomic_json(run / "oracle_audit.json", audit)
        print(json.dumps({k: audit[k] for k in ("counts", "truth_table_vs_expected_mismatches", "S0F1_conflicts", "block_label_failures", "passed")}, indent=1))
        print("truth tables:", {k: v for k, v in audit["truth_tables"].items() if k != "count_per_table"})
        print("dups:", {k: (len(audit[k]["within_split"]), len(audit[k]["cross_split"])) for k in audit if k.startswith("duplicates")})
        if fails:
            print("GATE FAILURES:", fails)
            sys.exit(1)


if __name__ == "__main__":
    main()
