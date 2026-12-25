"""Paired finite-panel diagnostics. Repeated implementations are never IID trials."""
from collections import Counter
from statistics import mean

from experiment import atomic_text, atomic_json
from lsf_confirm_data import require
from lsf_confirm_io import lines
from sdc_data import VARIANTS
from sdc_reason_design import LIMITS, MODES, PROTOCOL, READOUTS
from sdc_stats import fraction, group, metrics, program, bootstrap


def two_targets(qs):
    pairs = []
    for (pid, cell), pair in group(qs, lambda q: (q["program"], q["cell"])).items():
        by_role = {q["role"]: q for q in pair}
        require(len(pair) == 2 and set(by_role) == {"t", "u"}, "target coverage")
        if pair[0]["gold"] == pair[1]["gold"]:
            continue
        neg, pos = sorted(pair, key=lambda q: q["gold"])
        pairs.append(dict(program=pid, cell=cell, block=neg["block"], active=pos["target"],
                          exact=bool(neg["correct"] and pos["correct"]),
                          same=pos["pred"] == neg["pred"] != -1,
                          ordered=pos["score"] > neg["score"], gap=pos["score"]-neg["score"],
                          consistent=bool(pos["agree"] and neg["agree"])))
    return pairs


def target_stats(pairs):
    return dict(exact=fraction(p["exact"] for p in pairs), same=fraction(p["same"] for p in pairs),
                ranking=fraction(p["ordered"] for p in pairs),
                same_if_consistent=fraction(p["same"] for p in pairs if p["consistent"]),
                mean_gap=mean(p["gap"] for p in pairs))


def capabilities(rows, answers):
    groups = group(answers, lambda q: q["program"])
    programs = [program(r, groups[pid]) for pid, r in rows.items() if r["kind"] != "boolean"]
    local = [p for p in programs if p["kind"] == "local"]
    nonconstant = [p for p in local if len({v["out"] for v in rows[p["program"]]["table"]}) > 1]
    require(len(nonconstant) == 24, "nonconstant panel")
    tasks = group(answers, lambda q: (rows[q["program"]]["kind"], q["task"]))
    dep = tasks["local", "dep"]
    wit = tasks["local", "witness"]
    selector = tasks["selector", "dep"]
    panels = dict(selection=two_targets(selector), targets=two_targets(dep), witness=two_targets(wit))
    require([len(p) for p in panels.values()] == [32, 16, 58], "opposite target coverage")
    counts = {k: target_stats(panel) for k, panel in panels.items()}
    counts["dependency"] = metrics(dep)
    counts["mapping"] = fraction(q["agree"] for q in dep+wit+selector)
    counts["nonconstant_execution"] = fraction(p["table_exact"] for p in nonconstant)
    for name, subset in (("A", local), ("A_nonconstant", nonconstant),
                         ("A0", [p for p in programs if p["kind"] == "baseline"])):
        counts[name] = dict(full=fraction(p["table_exact"] for p in subset),
                            both_paths=fraction(p["both_paths"] for p in subset))
        for label in (0, 1):
            counts[name][f"direct_given_full_gold_{label}"] = fraction(
                v["correct"] for p in subset if p["table_exact"] for role, v in p["relations"].items()
                if (name != "A0" or role == "t") and v["gold"] == label)
    counts["tasks"] = {k+"/"+t: metrics(qs) for (k,t), qs in tasks.items()}
    for role in ("t", "u"):
        counts["tasks"]["baseline/dep/"+role] = metrics(
            q for q in tasks["baseline", "dep"] if q["role"] == role)
    return counts, panels, programs


def edits(rows, answers):
    """Orient c and d edits 0->1, with the unedited baseline 0. D switches in opposite ways."""
    index = {}
    for q in answers:
        r = rows[q["program"]]
        if r["stage"] == "A0" and q["task"] in ("dep", "negative"):
            index[r["variant"], r["op"], r["a"], r["b"], r["c"], r["d"], q["task"], q["role"]] = q
    directions, equivalents = [], []
    for v in VARIANTS:
        for edit in ("c", "d"):
            contexts = []
            for gate in (0, 1):
                a, b = (gate, 1) if edit == "c" else (1, gate)
                start = index[v,"and",a,b,0,0,"dep","t"]
                end = index[v,"and",a,b,int(edit == "c"),int(edit == "d"),"dep","t"]
                require(end["gold"]-start["gold"] == 1-2*gate, "direction mismatch")
                contexts.append(dict(start=start["program"], end=end["program"],
                                     delta=end["score"]-start["score"],
                                     exact=bool(start["correct"] and end["correct"])))
            plus, minus = (x["delta"] for x in contexts)
            directions.append(dict(variant=v, edit=edit, contexts=contexts,
                                   U=(plus+minus)/2, V=(plus-minus)/2,
                                   signed=plus > 0 > minus, exact=all(x["exact"] for x in contexts)))
        for op in ("and", "xor"):
            for c, d in ((0,0), (0,1), (1,0), (1,1)):
                if op == "and" and c == d:
                    continue
                for task, role in (("dep","t"), ("dep","u"), ("negative","t")):
                    q, z = [index[v,op,g,g,c,d,task,role] for g in (0, 1)]
                    left, right = [rows[x["program"]]["table"] for x in (q,z)]
                    require(q["gold"] == z["gold"] and [i["out"] for i in left] ==
                            [i["out"] for i in right], "non-equivalent pair")
                    equivalents.append(dict(variant=v, op=op, panel=task+"_"+role, start=q["program"],
                                            end=z["program"], delta=z["score"]-q["score"],
                                            both_correct=bool(q["correct"] and z["correct"]),
                                            flip=min(q["pred"], z["pred"]) >= 0 and q["pred"] != z["pred"]))
    summary = {}
    for name, part in group(directions, lambda p:p["edit"]).items():
        summary[name] = dict(U=mean(p["U"] for p in part), V=mean(p["V"] for p in part),
                             signed=fraction(p["signed"] for p in part), exact=fraction(p["exact"] for p in part))
    for name, part in group(equivalents, lambda p:p["panel"]).items():
        summary[name] = dict(delta=mean(p["delta"] for p in part),
                             abs_delta=mean(abs(p["delta"]) for p in part),
                             flip=fraction(p["flip"] for p in part),
                             exact=fraction(p["both_correct"] for p in part))
    return summary, directions, equivalents


def structured(rows, answers):
    records = []
    for q in answers:
        if q["d2"] is None:
            continue
        r = rows[q["program"]]
        table = q["table"]
        records.append(dict(question=q["question"], kind=r["kind"], task=q["task"], role=q["role"],
                            gold=q["gold"], forced=q["pred"], natural=q["natural"],
                            indirect=table["indirect"] if table else -1,
                            table_exact=bool(table and table["exact"]),
                            output_exact=bool(table and table["output_exact"]),
                            paths_exact=bool(table and table["paths_exact"]),
                            valid=table is not None))
    summary = {}
    key = lambda x: "/".join([x["kind"], x["task"], x["role"], str(x["gold"])])
    for name, part in group(records, key).items():
        result = {flag: fraction(p[flag] for p in part)
                  for flag in ("valid", "output_exact", "paths_exact", "table_exact")}
        for label in ("natural", "forced"):
            result[label+"_given_exact"] = fraction(p[label] == p["gold"] for p in part if p["table_exact"])
            result[label+"_vs_indirect"] = fraction(p[label] != p["indirect"] for p in part
                                                     if p["valid"] and p[label] >= 0)
            result[label+"_cross"] = dict(Counter(f"{p['indirect']}/{p[label]}" for p in part))
        summary[name] = result
    return summary, records


def generation_metrics(answers):
    values = {}
    for task, part in group(answers, lambda q:q["task"]).items():
        values[task] = dict(tokens=mean(q["new_tokens"] for q in part),
                            truncated=fraction(q["truncated"] for q in part),
                            format=fraction(q["valid"] for q in part),
                            natural=fraction(q["natural"] == q["gold"] for q in part),
                            same=fraction(q["natural"] == q["pred"] for q in part if q["natural"] >= 0),
                            forced_valid=fraction(q["correct"] for q in part if q["valid"]))
    return values


def checks(rows, answers):
    # Keep failures in the denominator, even if a second turn guesses correctly.
    strict = [q if q["valid"] else dict(q, pred=-1, correct=0,
              agree=0 if q["agree"] is not None else None) for q in answers]
    summary, _, _ = capabilities(rows, strict)
    rates = dict(selection=summary["selection"]["exact"]["rate"], targets=summary["targets"]["exact"]["rate"],
                 dependency=summary["dependency"]["ba"], mapping=summary["mapping"]["rate"],
                 nonconstant_execution=summary["nonconstant_execution"]["rate"],
                 format=mean(q["valid"] for q in answers))
    return {k:dict(rate=v, minimum=LIMITS[k], passed=v >= LIMITS[k]) for k, v in rates.items()}


def contrast(rows, treated, reference):
    pairs = list(zip(treated, reference, strict=True))
    require(all(a["question"] == b["question"] for a,b in pairs), "unmatched questions")
    result = {}
    for name, part in group(pairs, lambda p: rows[p[0]["program"]]["kind"]+"/"+p[0]["task"]).items():
        changes = [dict(block=a["block"], change=a["correct"]-b["correct"],
                        margin=(2*a["gold"]-1)*(a["score"]-b["score"])) for a,b in part]
        result[name] = dict(total=len(part), gain=mean(v["change"] for v in changes),
                            fixed=sum(v["change"] == 1 for v in changes),
                            lost=sum(v["change"] == -1 for v in changes))
        if name.startswith(("local/", "selector/")):
            result[name]["descriptive_block_intervals"] = bootstrap(changes)
    return result


def report(root, rows, answers, checksum, commit):
    out = root/"analysis"
    out.mkdir(exist_ok=True)
    summaries, gates, contrasts = {}, {}, {}
    for mode in READOUTS:
        qs = answers[mode]
        atomic_text(out/f"{mode}.answers.jsonl", lines(qs))
        summary, panels, programs = capabilities(rows, qs)
        summary["edits"], directions, equivalents = edits(rows, qs)
        atomic_text(out/f"{mode}.programs.jsonl", lines(programs))
        atomic_text(out/f"{mode}.targets.jsonl", lines(dict(panel=k, **p) for k, part in panels.items()
                                                       for p in part))
        atomic_text(out/f"{mode}.directions.jsonl", lines(directions))
        atomic_text(out/f"{mode}.equivalent.jsonl", lines(equivalents))
        if mode in MODES:
            summary["generation"] = generation_metrics(qs)
            summary["format_by_stage"] = {
                stage: fraction(q["valid"] for q in qs if rows[q["program"]]["stage"] == stage)
                for stage in ("A0", "A")
            }
            natural = [dict(q, pred=q["natural"], correct=int(q["natural"] == q["gold"])) for q in qs]
            nat, _, _ = capabilities(rows, natural)
            summary["natural_endpoints"] = {k:nat[k]["exact"] for k in ("selection","targets","witness")}
            summary["natural_endpoints"].update(dependency_ba=nat["dependency"]["ba"],
                                                nonconstant_execution=nat["nonconstant_execution"])
            gates[mode] = checks(rows, qs)
        if mode == "R2":
            summary["tables"], records = structured(rows, qs)
            atomic_text(out/"R2.cross.jsonl", lines(records))
        summaries[mode] = summary
        atomic_json(out/f"{mode}.metrics.json", summary)
    for mode in MODES:
        for ref in ("R0", "P", "N"+mode[1]):
            contrasts[mode+"-"+ref] = contrast(rows, answers[mode], answers[ref])
    contrasts["R2-R1"] = contrast(rows, answers["R2"], answers["R1"])
    atomic_json(out/"contrasts.json", contrasts)
    passed = {k:all(c["passed"] for c in v.values()) for k,v in gates.items()}
    status = "R1_AND_R2_PASS" if all(passed.values()) else (
        "R1_ONLY" if passed["R1"] else "R2_ONLY" if passed["R2"] else "NEITHER_PASS")
    text = [f"# SDC reasoning · {status}", "", commit, "",
            "Exploratory replay on previously observed programs. Stage B stays closed.", "",
            "The table includes every readout. Gates count invalid generations as failures.", "",
            "| Mode | Selector exact | Target exact | Witness pairs exact | Local BA | Nonconstant full | Mapping |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name, summary in summaries.items():
        values = [summary[k]["exact"]["rate"] for k in ("selection","targets","witness")]
        values.extend([summary["dependency"]["ba"], summary["nonconstant_execution"]["rate"],
                       summary["mapping"]["rate"]])
        text.append(f"| {name} | " + " | ".join(f"{v:.2%}" for v in values)+" |")
    for mode in MODES:
        failures = ", ".join(k for k,v in gates[mode].items() if not v["passed"])
        text.extend(["", f"{mode} failed checks — {failures or 'none'}"])
    atomic_text(root/"SUMMARY.md", "\n".join(text)+"\n")
    return dict(status=status, commit=commit, manifest=checksum, counts=PROTOCOL["budget"],
                passed=passed, checks=gates, exploratory=True, stage_B=False)
