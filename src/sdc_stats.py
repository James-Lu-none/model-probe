"""Precommitted finite-panel estimands. No fitting or threshold selection on scored data."""
from collections import defaultdict
from statistics import mean

import numpy as np

from experiment import atomic_json, atomic_text
from lsf_confirm_data import require
from lsf_confirm_io import lines
from sdc_data import BITS, OPS, SEED, VARIANTS

LIMITS = dict(boolean=.95, execution=.90, local=.90, dependency=.85, witness=.85,
              targets=.80, selection=.80, mapping=.85)
PROTOCOL = dict(
    version="SDC-feasibility-1", seed=SEED,
    hypotheses=[
        "A0: invariant XOR and correctly directed AND on the same baseline edits",
        "A: reliable execution, local decisions, target selection and answer mapping",
        "B: transfer to minimal changes, switched endpoints, partial counts and witness identity",
        "Gap: poor direct decisions despite local success with improvement from aligned paths",
    ],
    gates=LIMITS, collapse=.98, margin=.125, min_accuracy=.80, min_transfer=.70,
    min_supported=20, min_each_label=8, min_blocks=6, inversion_floor=.35, weak_direct=.60, weak_joint=.35,
    gain=.25, gain_lower=.10, bootstrap=4000, confidence=.95,
    unit="B mask block. A0 and A are finite controls. No population tests.",
    scoring="Mean semantic log odds over A/B swaps. Zero ties count as errors.",
    scope="Behavioral feasibility only. B runs only after A passes. No rescue by an aid.")


def fraction(values):
    values = list(values)
    return dict(n=sum(values), total=len(values), rate=mean(values) if values else None)


def metrics(qs):
    qs = list(qs)
    require(qs, "empty panel")
    classes = [fraction(q["correct"] for q in qs if q["gold"] == g) for g in BITS]
    result = dict(accuracy=fraction(q["correct"] for q in qs), negative=classes[0],
                  positive=classes[1], ba=mean(c["rate"] for c in classes)
                  if all(c["total"] for c in classes) else None,
                  yes=fraction(q["pred"] == 1 for q in qs),
                  ties=fraction(q["pred"] == -1 for q in qs))
    mapped = [q for q in qs if q["agree"] is not None]
    if mapped:
        result.update(mapping=fraction(q["agree"] for q in mapped),
                      choose_A=fraction(x > 0 for q in mapped for x in (q["d1"], -q["d2"])))
        for key in ("d1", "d2"):
            result[key] = fraction((2*q["gold"]-1)*q[key] > 0 for q in mapped)
    return result


def collapsed(panel):
    return max(panel[label]["rate"] for label in ("yes", "ties")) >= PROTOCOL["collapse"] or (
        1-panel["yes"]["rate"]-panel["ties"]["rate"] >= PROTOCOL["collapse"])


def exact(qs):
    return bool(qs) and all(q["correct"] for q in qs)


def group(items, key):
    groups = defaultdict(list)
    for x in items:
        groups[key(x)].append(x)
    return dict(groups)


def program(r, qs):
    tasks = group(qs, lambda q: q["task"])
    dep = {q["role"]: q for q in tasks["dep"]}
    result = dict(program=r["id"], block=r["block"], kind=r["kind"], gold=dep["t"]["gold"],
                  direct=dep["t"]["correct"], both_targets=exact(tasks["dep"]) if "u" in dep else None,
                  opposite="u" in dep and dep["t"]["gold"] != dep["u"]["gold"])
    if "exec" not in tasks:
        return result
    result.update(table_exact=exact(tasks["exec"]), both_paths=exact(tasks["local"]))
    if "pathdep" in tasks:
        result["both_dependencies"] = exact(tasks["pathdep"])
    outputs = {q["cell"]: q["pred"] for q in tasks["exec"]}
    relations = {}
    for role, q in dep.items():
        stride = 2 if role == "t" else 1
        ws = None if -1 in outputs.values() else sorted({i//4 for i in outputs
                                                        if outputs[i] != outputs[i ^ stride]})
        indirect = -1 if ws is None else int(bool(ws))
        relations[role] = dict(indirect=indirect, direct=q["pred"], gold=q["gold"],
                               executed_witness=ws, correct=q["correct"])
    result["relations"] = relations
    for task in ("paths", "outputs", "placebo"):
        if task in tasks:
            result[task] = tasks[task][0]["correct"]
    return result


def summarize(rows, answers, out):
    meta = {r["id"]: r for r in rows}
    by_program = group(answers, lambda q: q["program"])
    require(set(meta) == set(by_program), "program coverage")
    programs = [program(r, by_program[r["id"]]) for r in rows if r["kind"] != "boolean"]
    atomic_text(out/"programs.jsonl", lines(programs))
    tasks = group(answers, lambda q: q["task"])
    cells = group(answers, lambda q: (meta[q["program"]]["kind"], q["task"], q["role"], q["cell"]))
    atomic_text(out/"cells.jsonl", lines(dict(kind=k, task=t, role=r, cell=i, **metrics(qs))
                                        for (k, t, r, i), qs in cells.items()))
    table = [p for p in programs if "table_exact" in p]
    info = {t: metrics(qs) for t, qs in tasks.items()}
    info["full_execution"] = fraction(p["table_exact"] for p in table)
    info["both_paths"] = fraction(p["both_paths"] for p in table)
    if "pathdep" in tasks:
        info["both_dependencies"] = fraction(p["both_dependencies"] for p in table)
    fields = ["both_paths", "table_exact", "joint"]
    if "pathdep" in tasks:
        fields.append("both_dependencies")
    for field in fields:
        for success in (True, False):
            subset = [p for p in table if (p["both_paths"] and p["table_exact"]
                      if field == "joint" else p.get(field)) == success]
            info[f"direct_given_{field}_{success}"] = fraction(
                v["correct"] for p in subset for role, v in p["relations"].items()
                if role == "t" or p["kind"] == "local")
    return info, programs, meta, tasks


def edge(a, b, **labels):
    require(a["program"] != b["program"], "self edge")
    direction = b["gold"]-a["gold"]
    delta = b["score"]-a["score"]
    valid = min(a["pred"], b["pred"]) >= 0
    return dict(**labels, start=a["program"], end=b["program"], block=a["block"],
                direction=direction, delta=delta, flipped=valid and a["pred"] != b["pred"],
                stable=valid and a["pred"] == b["pred"], exact=bool(a["correct"] and b["correct"]),
                signed=direction*delta > PROTOCOL["margin"] if direction else None)


def edge_stats(edges):
    result = {}
    for key, part in group(edges, lambda e: (e["factor"], e["op"], e["direction"])).items():
        result[str(key)] = dict(mean_delta=mean(e["delta"] for e in part),
                                mean_abs_delta=mean(abs(e["delta"]) for e in part),
                                exact=fraction(e["exact"] for e in part),
                                flipped=fraction(e["flipped"] for e in part),
                                expected=fraction(e["signed"] if key[2] else e["stable"] for e in part))
    return result


def a0(info, programs, meta, tasks, out):
    dep = {q["program"]: q for q in tasks["dep"] if q["role"] == "t"}
    index = {(r["a"], r["b"], r["c"], r["d"], r["op"], r["variant"]): dep[r["id"]]
             for r in meta.values()}
    edges = []
    for (a, b, c, d, op, variant), q in index.items():
        if not c:
            edges.append(edge(q, index[a,b,1,d,op,variant], factor="c", op=op))
        if not d:
            edges.append(edge(q, index[a,b,c,1,op,variant], factor="d", op=op))
        if variant != "literal":
            edges.append(edge(index[a,b,c,d,op,"literal"], q, factor=variant, op=op))
    atomic_text(out/"edges.jsonl", lines(edges))
    info["baseline_edges"] = edge_stats(edges)
    info["by_operator"] = {op: metrics(q for k, q in index.items() if k[4] == op) for op in OPS}
    info["implementation"] = {v: metrics(q for k, q in index.items() if k[5] == v) for v in VARIANTS}
    info["pad"] = metrics(q for q in tasks["dep"] if q["role"] == "u")
    info["polarity"] = fraction(q["pred"]+dep[q["program"]]["pred"] == 1 for q in tasks["negative"])
    info["same_local_state"] = fraction(p["direct"] for p in programs
                                        if p["both_dependencies"] and p["both_paths"])
    # Require the correct label at BOTH endpoints. A constant score has perfect invariance.
    edits = [e for e in edges if e["factor"] in ("c", "d")]
    info["baseline_control"] = {str(d): fraction(e["exact"] for e in edits if e["direction"] == d)
                                for d in (-1, 0, 1)}
    # Block 3 has a=b=1. For each edit AND reverses direction with the other
    # baseline, while XOR stays invariant. Require this stratum separately.
    critical = [e for e in edits if e["block"] == 3]
    info["dual_path_edges"] = edge_stats(critical)
    for d in (-1, 0, 1):
        info["baseline_control"][f"dual_{d}"] = fraction(
            e["exact"] for e in critical if e["direction"] == d)
    info["dual_path_conditional"] = fraction(
        p["direct"] for p in programs if p["block"] == 3 and p["both_paths"] and p["both_dependencies"])
    info["baseline_control"].update(
        polarity=info["polarity"], pad=info["pad"]["accuracy"],
        inverse=info["negative"]["accuracy"], local=info["both_dependencies"],
        mapping=info["dep"]["mapping"])
    return "DIAGNOSTIC"


def ability(info, programs, meta, tasks, out):
    local = metrics(q for q in tasks["dep"] if meta[q["program"]]["kind"] == "local")
    info["local_dependency"] = local
    info["targets"] = fraction(p["both_targets"] for p in programs if p["kind"] == "local" and p["opposite"])
    info["selection"] = fraction(p["both_targets"] for p in programs if p["kind"] == "selector")
    info["consistency"] = fraction(q["agree"] for t in ("dep", "witness") for q in tasks[t])
    observed = dict(boolean=info["boolean"]["accuracy"]["rate"], execution=info["exec"]["accuracy"]["rate"],
                    local=info["local"]["accuracy"]["rate"], dependency=local["ba"],
                    witness=info["witness"]["ba"], targets=info["targets"]["rate"],
                    selection=info["selection"]["rate"], mapping=info["consistency"]["rate"])
    info["checks"] = {k: dict(observed=v, minimum=LIMITS[k], passed=v >= LIMITS[k])
                      for k, v in observed.items()}
    failed = {k for k, v in info["checks"].items() if not v["passed"]}
    if "mapping" in failed or collapsed(local):
        return "ANSWER_BIAS"
    if failed.intersection(("boolean", "execution", "local")):
        return "LOCAL_EXECUTION_FAILURE"
    return "CAPABILITY_FAILURE" if failed else "PASS"


def bootstrap(records):
    """Equal-weight complete blocks, preserving all shared endpoints and sign pairs."""
    groups = group(records, lambda r: r["block"])
    rng = np.random.default_rng(SEED)
    n = len(groups)
    draws = rng.integers(n, size=(PROTOCOL["bootstrap"], n))
    result = {}
    for name in sorted(records[0].keys()-{"block"}):
        values = np.array([mean(r[name] for r in part) for part in groups.values()])
        alpha = (1-PROTOCOL["confidence"])/2
        low, high = np.quantile(values[draws].mean(axis=1), [alpha, 1-alpha])
        result[name] = dict(blocks=n, estimate=float(values.mean()), low=float(low), high=float(high))
    return result


def b_edges(meta, tasks, out):
    by_id = {q["program"]: q for q in tasks["dep"]}
    idx = {(r["block"], r["j"], r["op"], r["e"], r["c"]): by_id[r["id"]] for r in meta.values()}
    edges, joint = [], []
    for (block, j, op, e, c), q in idx.items():
        if not c:
            edges.append(edge(q, idx[block,j,op,e,1], factor="c", op=op, j=j))
        if not e:
            edges.append(edge(q, idx[block,j,op,1,c], factor="e", op=op, j=j))
        if not e and not c and op == "xor" and j in (0, 4):
            up, down = ("xor", "and") if j == 4 else ("and", "xor")
            plus, minus = [edge(idx[block,j,o,0,0], idx[block,j,o,1,0]) for o in (up, down)]
            require((plus["direction"], minus["direction"]) == (1, -1), "bad orientation")
            u = (plus["delta"] + minus["delta"])/2
            v = (plus["delta"] - minus["delta"])/2
            joint.append(dict(block=block, j=j, plus=up, U=u, V=v,
                              signed=plus["signed"] and minus["signed"],
                              four_exact=plus["exact"] and minus["exact"]))
    atomic_text(out/"edges.jsonl", lines(edges))
    atomic_text(out/"joint.jsonl", lines(joint))
    return edges, joint


def composition(info, programs, meta, tasks, out):
    balanced = [q for q in tasks["dep"] if meta[q["program"]]["balanced"]]
    ident = [q for q in tasks["witness"] if meta[q["program"]]["identity"]]
    endpoints = [q for q in tasks["dep"] if meta[q["program"]]["j"] in (0, 4)]
    info["balanced"] = metrics(balanced)
    info["endpoints"] = metrics(endpoints)
    info["counterfactual_stable"] = metrics(q for q in tasks["dep"] if meta[q["program"]]["j"] == 2)
    info["by_operator"] = {}
    for op in OPS:
        panels = dict(balanced=balanced, endpoints=endpoints, identity=ident, partial=tasks["threshold"])
        info["by_operator"][op] = {name: metrics(q for q in qs if meta[q["program"]]["op"] == op)
                                   for name, qs in panels.items()}
    info["strata"] = {str(key): metrics(qs) for key, qs in group(balanced, lambda q: tuple(
        meta[q["program"]][s] for s in ("op", "e", "c", "reverse", "invert"))).items()}
    witness_sets = []
    for pid, qs in group(tasks["witness"], lambda q: q["program"]).items():
        r = meta[pid]
        require(len(qs) == 8, "incomplete witness set")
        witness_sets.append(dict(program=pid, block=r["block"], op=r["op"], identity=r["identity"],
                                 gold=r["witness"]["out_t"], predicted=[q["cell"] for q in qs if q["pred"] == 1],
                                 ties=[q["cell"] for q in qs if q["pred"] < 0], exact=exact(qs)))
    atomic_text(out/"witness_sets.jsonl", lines(witness_sets))
    info["set_exact"] = {label: fraction(w["exact"] for w in witness_sets if check(w))
                         for label, check in (("identity", lambda w: w["identity"]),
                                              ("empty", lambda w: not w["gold"]),
                                              ("minimal", lambda w: len(w["gold"]) in (1, 2)
                                               and not w["identity"]))}
    edges, joint = b_edges(meta, tasks, out)
    info["edge_stats"] = edge_stats(edges)
    info["joint_direction"] = fraction(p["signed"] for p in joint)
    info["four_exact"] = fraction(p["four_exact"] for p in joint)
    blocks = []
    for b in range(12):
        def within(qs):
            return [q for q in qs if q["block"] == b]
        base = [s for s in within(edges) if s["factor"] == "c" and s["j"] in (0, 4)]
        blocks.append(dict(block=b, balanced=metrics(within(balanced))["ba"],
                           endpoints=metrics(within(endpoints))["ba"],
                           identity=metrics(within(ident))["ba"],
                           partial=metrics(within(tasks["threshold"]))["ba"],
                           joint=mean(s["signed"] for s in within(joint)),
                           baseline=mean(s["exact"] for s in base),
                           U=mean(s["U"] for s in within(joint)), V=mean(s["V"] for s in within(joint))))
    atomic_text(out/"blocks.jsonl", lines(blocks))
    info["intervals"] = bootstrap(blocks)
    info["witness_identity_pairs"] = {}
    keyed = {(s["block"], s["op"], meta[s["program"]]["e"]): s
             for s in witness_sets if s["identity"]}
    for op in OPS:
        cases = [(keyed[b,op,0], keyed[b,op,1]) for b in range(12)]
        info["witness_identity_pairs"][op] = dict(
            both_exact=fraction(x["exact"] and y["exact"] for x, y in cases),
            changed=fraction(not x["ties"] and not y["ties"] and x["predicted"] != y["predicted"]
                             for x, y in cases))
    diag = [p for p in programs if "paths" in p]
    supported = [p for p in diag if p["both_paths"] and p["table_exact"]]
    info["supported"] = {key: fraction(p[key] for p in supported)
                         for key in ("direct", "paths", "outputs", "placebo")}
    info["support_by_label"] = [fraction(p["both_paths"] and p["table_exact"]
                                        for p in diag if p["gold"] == g) for g in BITS]
    info["support_blocks"] = len({p["block"] for p in supported})
    # Gains use paired observations on the same programs, including placebo contrasts.
    if supported:
        info["gains"] = bootstrap([dict(block=p["block"], **{
            aid+"_vs_"+other: p[aid]-p[other] for aid in ("paths", "outputs")
            for other in ("direct", "placebo")}) for p in supported])
    return classify(info)


def classify(info):
    cfg = PROTOCOL
    min_acc, transfer = cfg["min_accuracy"], cfg["min_transfer"]
    panels = info["by_operator"]
    checks = dict(
        mapping=all(info[name]["mapping"]["rate"] >= LIMITS["mapping"]
                    for name in ("balanced", "endpoints", "threshold", "witness")),
        diverse=not collapsed(info["balanced"]) and not collapsed(info["endpoints"]),
        execution=info["exec"]["accuracy"]["rate"] >= LIMITS["execution"],
        local=info["local"]["accuracy"]["rate"] >= LIMITS["local"],
        reversal=info["joint_direction"]["rate"] >= transfer,
        joint_exact=info["four_exact"]["rate"] >= transfer,
        baseline=info["intervals"]["baseline"]["estimate"] >= transfer,
        identity_exact=info["set_exact"]["identity"]["rate"] >= transfer,
        a0=all(v["rate"] >= transfer for v in info["a0_controls"].values()),
        support=info["supported"]["direct"]["total"] >= cfg["min_supported"]
                and min(v["n"] for v in info["support_by_label"]) >= cfg["min_each_label"]
                and info["support_blocks"] >= cfg["min_blocks"],
        weak=info["joint_direction"]["rate"] <= cfg["weak_joint"]
             and cfg["inversion_floor"] <= info["balanced"]["ba"] <= cfg["weak_direct"]
             and cfg["inversion_floor"] <= (info["supported"]["direct"]["rate"] or 0) <= cfg["weak_direct"],
        rescue=bool(info.get("gains")) and all(info[t]["mapping"]["rate"] >= LIMITS["mapping"]
               for t in ("paths", "placebo")) and all(info["gains"][name]["estimate"] >= cfg["gain"]
               and info["gains"][name]["low"] > cfg["gain_lower"]
               for name in ("paths_vs_direct", "paths_vs_placebo")))
    for op, panel in panels.items():
        for name in ("balanced", "endpoints", "partial", "identity"):
            checks[op+"_"+name] = panel[name]["ba"] >= (min_acc if name in ("balanced", "endpoints")
                                                       else transfer)
    info["checks"] = checks
    if not checks["mapping"] or not checks["diverse"]:
        return "ANSWER_BIAS"
    if not checks["execution"] or not checks["local"]:
        return "LOCAL_EXECUTION_FAILURE"
    if all(v for k, v in checks.items() if k not in ("support", "weak", "rescue")):
        return "POSITIVE_COMPOSITION"
    if checks["support"] and checks["weak"] and checks["rescue"]:
        return "COMPOSITION_GAP"
    return "INCONCLUSIVE"


def analyze(stage, rows, answers, out, a0_controls=None):
    info, programs, meta, tasks = summarize([r for r in rows if r["stage"] == stage], answers, out)
    if stage == "B":
        info["a0_controls"] = a0_controls
    info["status"] = {"A0": a0, "A": ability, "B": composition}[stage](info, programs, meta, tasks, out)
    atomic_json(out/"metrics.json", info)
    return info
