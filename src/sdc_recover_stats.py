"""Secondary sensitivity analysis. No replacement of the original decision."""
from collections import Counter
from statistics import mean

from lsf_confirm_data import require
from sdc_reason import score_item
from sdc_reason_design import LIMITS, table_result
from sdc_reason_stats import structured
from sdc_recover_score import position_metrics
from sdc_stats import fraction, group


def parser_report(rows, items, jobs, strict):
    """Available immediately after freeze, without any supplemental model calls."""
    records = []
    for it, job, old in zip(items, jobs, strict, strict=True):
        q = it["pair"][0]
        require(q["question"] == job["question"] == old["question"], "parser order")
        table = table_result(job["canonical_table"], rows[q["program"]], q) if job["table_parseable"] else None
        records.append(dict(question=q["question"], strict=old["natural"], gold=q["gold"],
                            natural=job["natural"], reason=job["reason"], table=table,
                            table_parseable=job["table_parseable"], tier=job["status"],
                            reasoning_available=job["reasoning_available"]))
    parsed = [p for p in records if p["natural"] >= 0]
    tables = [p for p in records if p["table_parseable"] is not None]
    return records, dict(strict_natural=fraction(p["strict"] == p["gold"] for p in records),
                         natural_all=fraction(p["natural"] == p["gold"] for p in records),
                         natural_parsed=fraction(p["natural"] == p["gold"] for p in parsed),
                         answer_parseable=fraction(p["natural"] >= 0 for p in records),
                         reasoning_available=fraction(p["reasoning_available"] for p in records),
                         table_parseable=fraction(p["table_parseable"] for p in tables),
                         table_exact_all=fraction(bool(p["table"] and p["table"]["exact"]) for p in tables),
                         tier=dict(Counter(p["tier"] for p in records)))


def observation(mode, row, pair, old, job, sample, result):
    expected = {k for k, needed in (("scores", job["repair"]), ("neutral", job["neutral"]),
                                    ("position", "index" in job["position"])) if needed}
    require(set(result) == expected, "missing or unexpected supplemental score")
    ready = job["reasoning_available"]
    if ready:
        forced = score_item(pair, result.get("scores", sample["scores"]))
        neutral = score_item(pair, result.get("neutral", sample["neutral"]))
    else:
        # Missing readouts have no margin. They never contribute to a paired score contrast.
        forced = dict(old, score=None, d1=None, d2=None, pred=-1, correct=0, agree=None)
        neutral = None
    table = None
    if job["table_parseable"]:
        table = table_result(job["canonical_table"], row, pair[0])
        require(table is not None, "invalid canonical table")
    valid = bool(ready and job["answer_parseable"] and job["table_parseable"] is not False)
    tier = "UNRESOLVED" if not valid else ("STRICT" if old["valid"] else "RELAXED")
    return dict(forced, mode=mode, tier=tier, valid=valid, strict_valid=old["valid"],
                strict_pred=old["pred"], strict_natural=old["natural"],
                strict_table=old["table"] is not None, table=table,
                strict_has_work=bool(sample["work_ids"]), truncated=sample["truncated"],
                new_tokens=len(sample["generated_ids"]), work_tokens=len(job["work_ids"]),
                neutral_pred=neutral["pred"] if neutral else -1, neutral_score=neutral["score"] if neutral else None,
                neutral_d1=neutral["d1"] if neutral else None, neutral_d2=neutral["d2"] if neutral else None,
                original_position=position_metrics(job, result),
                position_skip=job["position"].get("skip"),
                **{k:job[k] for k in ("answer_parseable", "natural", "reasoning_available",
                                     "table_parseable", "repair", "status", "reason")})


def describe(qs):
    def accuracy(key, subset):
        return fraction(q[key] == q["gold"] for q in subset)
    natural = [q for q in qs if q["answer_parseable"]]
    usable = [q for q in qs if q["reasoning_available"]]
    pos = [q for q in qs if q["original_position"] is not None]
    tables = [q for q in qs if q["table_parseable"] is not None]
    observed = [q for q in qs if q["table_parseable"]]
    return dict(
        tier=dict(Counter(q["tier"] for q in qs)), parse=dict(Counter(q["reason"] for q in qs)),
        truncated=fraction(q["truncated"] for q in qs),
        strict_format=fraction(q["strict_valid"] for q in qs),
        relaxed_format=fraction(q["valid"] for q in qs),
        newly_valid=sum(q["valid"] and not q["strict_valid"] for q in qs),
        conflicting_or_rejected=sum(q["strict_valid"] and not q["valid"] for q in qs),
        reasoning_available=fraction(q["reasoning_available"] for q in qs),
        answer_parseable=fraction(q["answer_parseable"] for q in qs),
        table_parseable=fraction(q["table_parseable"] for q in tables),
        table_exact=fraction(q["table"]["exact"] for q in observed),
        table_exact_all=fraction(bool(q["table"] and q["table"]["exact"]) for q in tables),
        original_strict_natural_all=accuracy("strict_natural", qs),
        natural_all=accuracy("natural", qs), natural_parsed=accuracy("natural", natural),
        forced_all=accuracy("pred", qs), forced_available=accuracy("pred", usable),
        neutral_available=accuracy("neutral_pred", usable),
        repaired=sum(q["repair"] for q in qs),
        forced_repaired=accuracy("pred", [q for q in qs if q["repair"]]),
        forced_vs_natural=fraction(q["natural"] == q["pred"] for q in natural
                                   if q["reasoning_available"]),
        position_coverage=fraction(q["original_position"] is not None for q in qs),
        position_skips=dict(Counter(q["position_skip"] for q in qs if q["position_skip"])),
        position_accuracy=fraction(q["original_position"]["pred"] == q["gold"] for q in pos),
        position_vs_forced=fraction(q["original_position"]["pred"] == q["pred"] for q in pos
                                    if q["reasoning_available"] and q["pred"] >= 0),
        reproduces_greedy=fraction(q["original_position"]["reproduces_greedy"] for q in pos))


def directions(qs, strict_edges):
    """Use the old edge IDs and signs. Missing endpoints never become zero differences."""
    dep = {q["program"]: q for q in qs if q["task"] == "dep" and q["role"] == "t"}
    data = []
    for edge in strict_edges:
        for name in ("forced", "original_position", "neutral"):
            deltas = []
            for pair in edge["contexts"]:
                a, b = [dep[pair[k]] for k in ("start", "end")]
                def value(q):
                    if name == "original_position":
                        return (q[name] or {}).get("score")
                    return q["score" if name == "forced" else "neutral_score"]
                x, y = value(a), value(b)
                deltas.append(None if x is None or y is None else y-x)
            plus, minus = deltas
            complete = None not in deltas
            data.append(dict(edit=edge["edit"], variant=edge["variant"], readout=name,
                             plus=plus, minus=minus, U=(plus+minus)/2 if complete else None,
                             V=(plus-minus)/2 if complete else None,
                             signed=plus > 0 > minus if complete else None))
    summary = {}
    for name, panel in group(data, lambda x:x["edit"]+"/"+x["readout"]).items():
        kept = [e for e in panel if e["signed"] is not None]
        summary[name] = dict(coverage=fraction(e["signed"] is not None for e in panel),
                             signed=fraction(e["signed"] for e in kept),
                             U=mean(e["U"] for e in kept) if kept else None,
                             V=mean(e["V"] for e in kept) if kept else None)
    return data, summary


def sensitivity_checks(rows, qs):
    """Same six denominators as the strict gate. No invented scores for missing readouts."""
    def ok(q):
        return bool(q["valid"] and q["correct"])

    def by_task(kind, task):
        return [q for q in qs if q["task"] == task and rows[q["program"]]["kind"] == kind]

    def opposite(panel):
        pairs = group(panel, lambda q:q["program"])
        return [all(map(ok, p)) for p in pairs.values() if p[0]["gold"] != p[1]["gold"]]

    selector = by_task("selector", "dep")
    dep = by_task("local", "dep")
    mapped = selector + dep + by_task("local", "witness")
    executions = group(by_task("local","exec"), lambda q:q["program"])
    full = [all(map(ok, p)) for pid,p in executions.items()
            if len({v["out"] for v in rows[pid]["table"]}) > 1]
    require((len(opposite(selector)), len(opposite(dep)), len(mapped), len(full)) == (32,16,384,24),
            "gate panel mismatch")
    rates = dict(selection=mean(opposite(selector)), targets=mean(opposite(dep)),
                 dependency=mean(mean(ok(q) for q in dep if q["gold"] == g) for g in (0,1)),
                 mapping=mean(bool(q["valid"] and q["agree"]) for q in mapped),
                 nonconstant_execution=mean(full), format=mean(q["valid"] for q in qs))
    return {k:dict(rate=v, minimum=LIMITS[k], passed=v >= LIMITS[k]) for k,v in rates.items()}


def summarize(rows, qs, strict_edges):
    summary = dict(overall=describe(qs), checks=sensitivity_checks(rows, qs))
    panels = group(qs, lambda q: rows[q["program"]]["kind"]+"/"+q["task"])
    summary["tasks"] = {name:describe(part) for name, part in panels.items()}
    edges, summary["directions"] = directions(qs, strict_edges)
    # structured() filters out numeric tasks via d2 is None. A semantic task with
    # no forced readout must still contribute its independently recovered table.
    # The local sentinel is only for that filter and is never exported as a score.
    applicable = [q for q in qs if q["table_parseable"] is not None]
    summary["tables"], cross = structured(rows, [dict(q,d2="semantic") for q in applicable])
    return summary, edges, cross
