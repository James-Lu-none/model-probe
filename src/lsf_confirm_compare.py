"""Matched descriptive comparisons. No pooled decision or secondary rescue."""
import itertools
import json

import pandas as pd

from experiment import atomic_json, atomic_text
from lsf_confirm_data import CONFIG, require
from lsf_confirm_io import read, unseal
from lsf_confirm_stats import Intervals
from model_registry import binding


def verified_result(root, suite, key, shared):
    directory = root/key
    result = read(directory/"decision.json")
    checksum, meta = unseal(directory)
    registration = binding(key, suite.models[key], shared)
    require(result["registration"] == meta["registration"] == registration and
            result["manifest"] == checksum and result["commit"] == meta["commit"],
            f"{key}: invalid result binding")
    passed = result["stage1"]["path"] is not None
    require(passed == (result["stage2"] is not None), f"{key}: incomplete gate")
    expected = CONFIG["counts"] if passed else {"primary": CONFIG["counts"]["primary"]}
    status = "GO" if passed and result["stage2"]["passed"] else "NO_GO"
    require(result["counts"] == expected and result["status"] == status, f"{key}: invalid decision")
    return result


def primary_panel(directory):
    path = directory/"analysis"/"primary"
    with (path/"paired.jsonl").open() as stream:
        answers = pd.DataFrame([json.loads(line) for line in stream])
    answers = answers.set_index(["program", "role", "block", "target", "gold"],
                                verify_integrity=True).sort_index()
    require(len(answers) == 1024, "incomplete QF panel")
    edges = pd.read_csv(path/"edges.csv").set_index(
        ["low", "high", "role", "block", "target"], verify_integrity=True).sort_index()
    require(len(edges) == 1024, "incomplete edge panel")
    return answers, edges


def agreements(panels):
    ci = Intervals()
    records = []
    for a, b in itertools.combinations(panels, 2):
        (x, u), (y, v) = panels[a], panels[b]
        require(x.index.equals(y.index) and u.index.equals(v.index), "unmatched cross-model panel")
        for role in ("t", "u"):
            left, right = x.xs(role, level="role"), y.xs(role, level="role")
            da, db = u.xs(role, level="role").D, v.xs(role, level="role").D
            # Keep neutral pairs in the denominator. Report ties separately.
            stats = pd.DataFrame(dict(
                same_decision=((left.pred == right.pred) & (left.pred >= 0)),
                opposite_decision=(left.pred != right.pred) & (left.pred >= 0) & (right.pred >= 0),
                tied_decision=(left.pred < 0) | (right.pred < 0),
                same_error=(left.correct == 0) & (right.correct == 0)
                           & (left.pred >= 0) & (right.pred >= 0),
                accuracy_difference=left.correct-right.correct,
            )).groupby(level="block").mean()
            stats["same_edge_direction"] = (da*db > 0).groupby(level="block").mean()
            stats["opposite_edge_direction"] = (da*db < 0).groupby(level="block").mean()
            stats["neutral_edge"] = (da*db == 0).groupby(level="block").mean()
            ci.table(f"{a}/{b}/{role}", stats.reset_index(), list(stats.columns))
            records.append(dict(model_a=a, model_b=b, role=role, n=len(left),
                                n_edges=len(da), **stats.mean().to_dict()))
    return pd.DataFrame(records), pd.DataFrame(ci.rows)


def compare(root, suite, shared, errors):
    out = root/"comparison"
    summary, effects, panels, statuses = [], [], {}, {}
    for key in suite.keys:
        spec = suite.models[key]
        info = dict(key=key, model_id=spec.model_id, revision=spec.revision,
                    role="primary" if key == suite.primary else "replication")
        if key in errors:
            statuses[key] = "INVALID"
            summary.append(dict(**info, status="INVALID", error=errors[key]))
            continue
        result = verified_result(root, suite, key, shared)
        statuses[key] = result["status"]
        answers, edges = panels[key] = primary_panel(root/key)
        focal = answers.xs("t", level="role")
        row = dict(**info, status=result["status"], path=result["stage1"]["path"],
                   scores=sum(result["counts"].values()), primary_t_BA=focal.correct.mean(),
                   primary_t_yes_rate=(focal.pred == 1).mean(), primary_t_ties=(focal.pred == -1).sum())
        for name, gate in result["stage1"]["hypotheses"].items():
            test = gate["checks"]["joint_blocks"]
            row[name+"_blocks"] = int(test["value"])
            row[name+"_p"] = test["exact_one_sided"]
        summary.append(row)
        for stage in ("primary", "plain"):
            if stage not in result["counts"]:
                continue
            table = pd.read_csv(root/key/"analysis"/stage/"intervals.csv")
            selected = table.metric.str.startswith(("effects/", "factorial/", "conflict/", "behavior/"))
            effects.append(table[selected].assign(model=key, stage=stage))
    agreement, intervals = agreements(panels)
    tables = {"model_summary": pd.DataFrame(summary),
              "hypothesis_effects": pd.concat(effects) if effects else pd.DataFrame(),
              "cross_model_agreement": agreement, "cross_model_intervals": intervals}
    for name, table in tables.items():
        atomic_text(out/f"{name}.csv", table.to_csv(index=False))
    decision = dict(status="INVALID" if errors else statuses[suite.primary],
                    primary_model=suite.primary, primary_status=statuses[suite.primary],
                    shared=shared, models=statuses, errors=errors)
    body = ["# LSF model comparison", "", f"Suite: {decision['status']}",
            f"Primary: {suite.primary} ({statuses[suite.primary]})", "",
            "Only the primary model determines the research decision in a complete suite.",
            "Replications share programs. Pairwise intervals resample matched configuration blocks.",
            "Ties are separate. Accuracy differences use model A minus B. No cross-model logit pooling.",
            "", "| Model | Role | Result | Path | Scores |", "|---|---|---|---|---:|"]
    for r in summary:
        body.append(f"| {r['key']} | {r['role']} | {r['status']} | {r.get('path') or '-'} | {r.get('scores', '-')} |")
    atomic_text(out/"SUMMARY.md", "\n".join(body)+"\n")
    atomic_json(out/"decision.json", decision)
    return decision
