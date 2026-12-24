"""Offline block analysis. The gate functions never take secondary results."""
import itertools
import math
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from experiment import atomic_json
from lsf_confirm_data import CONFIG, BITS, equivalent, require, witness_indices

EPS = 1e-5
CUES = ("M", "L", "F", "MC", "E", "T", "p", "q")
CELLS = ((0, 0), (1, 0), (0, 1), (1, 1))


def sign(x, eps=EPS):
    return int(x > eps) - int(x < -eps)


def pred(x):
    return int(x > 0) if x else -1


def paired(plan, raw):
    require(len(plan) == len(raw) == len({r["id"] for r in plan}), "incomplete scores")
    grouped = defaultdict(dict)
    for q in plan:
        row = raw[q["id"]]
        scores = row["logp"]
        mp = q["mapping"]
        a, b = {"numeric": "10", "AyesBno": "AB", "ByesAno": "BA"}[mp]
        require(set(scores) == {a, b} and all(type(x) in (float, int) and math.isfinite(x)
                and x <= 0 for x in scores.values()), "invalid logp")
        require(math.exp(scores[a]) + math.exp(scores[b]) <= 1.00001, "invalid candidate mass")
        group = grouped[q["question"]]
        require(mp not in group, "duplicate mapping")
        group[mp] = scores[a] - scores[b]
    result = []
    for q in plan:
        if q["mapping"] == "ByesAno":
            continue
        d = grouped[q["question"]]
        numeric = q["mapping"] == "numeric"
        d1 = d["numeric" if numeric else "AyesBno"]
        d2 = None if numeric else d["ByesAno"]
        s = d1 if numeric else (d1 + d2) / 2
        require(math.isfinite(s), "invalid margin")
        result.append(dict(**{k: q[k] for k in ("block", "program", "question", "role", "target",
                                                  "task", "cell", "gold")},
                           d1=d1, d2=d2, score=s, pred=pred(s), correct=int(pred(s) == q["gold"]),
                           agree=None if numeric else int(pred(d1) == pred(d2) != -1)))
    return result


def frame(rows, answers):
    meta = pd.DataFrame(rows).set_index("id")
    df = pd.DataFrame(answers).join(meta.drop(columns="block"), on="program", validate="many_to_one")
    require(len(df) == 1024 and df.groupby(["program", "role"]).ngroups == 1024 and
            df.task.eq("QF").all() and df.gold.eq(np.where(df.role == "t", df.F, df.Fu)).all(),
            "invalid QF panel")
    return df


def edges(df):
    records = []
    for key, group in df.groupby(["block", "R", "G", "C", "role"]):
        block, R, G, C, role = key
        square = {(r.E, r.T): r for r in group.itertuples()}
        require(len(square) == 4, "incomplete square")
        for flip, fixed in itertools.product("ET", range(2)):
            a, b = sorted([v for (e, t), v in square.items() if (t if flip == "E" else e) == fixed],
                          key=lambda v: v.M)
            require((a.M, b.M) == (0, 1) and a.target == b.target, "edge orientation")
            delta = b.score - a.score
            records.append(dict(block=block, R=R, G=G, C=C, role=role, target=a.target,
                                p=a.p, right_h=a.right_h, flip=flip, low=a.program, high=b.program,
                                s0=a.score, s1=b.score, pred0=a.pred, pred1=b.pred,
                                gold0=a.gold, gold1=b.gold, delta=delta, D=sign(delta),
                                wide=sign(delta, .125), map1=sign(b.d1-a.d1), map2=sign(b.d2-a.d2),
                                net=int(a.correct == b.correct == 0 and min(a.pred, b.pred) >= 0)
                                - int(a.correct == b.correct == 1) if role == "t" else 0))
    return pd.DataFrame(records)


def direction(rule, g, c):
    return 1 - 2 * {"M": 0, "L": g, "F": g ^ c, "MC": c}[rule]


def check(checks, name, value, op, threshold, **extra):
    passed = {">": value > threshold, ">=": value >= threshold, "<=": value <= threshold}[op]
    checks[name] = dict(value=float(value), op=op, threshold=threshold, passed=bool(passed), **extra)


def block_effects(e):
    g = e.groupby(["block", "R", "G", "C", "role"])
    cells = g.agg(D=("D", "mean"), mean_delta=("delta", "mean"), median_delta=("delta", "median"),
                  net=("net", "mean"), map1=("map1", "mean"), map2=("map2", "mean"),
                  wide=("wide", "mean")).reset_index()
    cells["win"] = (cells.D + 1) / 2
    d = cells.pivot(index=["block", "R", "G", "C"], columns="role", values="D").reset_index()
    require(len(d) == 128 and d.notna().all().all(), "incomplete blocks")
    for rule in ("M", "L", "F", "MC"):
        a = direction(rule, d.G, d.C)
        d["D_" + rule] = a*d.t
        d["A_" + rule] = a*(d.t-d.u)
    effects = d.groupby(["block", "R"])[[k for k in d if "_" in k]].mean().reset_index()
    return cells, effects


def gate_one(e, effects):
    paths = {}
    for rule in ("M", "L"):
        tests = {}
        a = effects.pivot(index="block", columns="R", values="A_" + rule)
        success = (a > .20).all(axis=1)
        n = int(success.sum())
        check(tests, "joint_blocks", n, ">=", 13, denominator=16,
              blocks=success.tolist(), exact_one_sided=float(binom.sf(n-1, 16, .5)),
              alpha=.025, cp_lower_975=float(beta.ppf(.025, n, 17-n)) if n else 0.)
        for R, panel in e.groupby("R"):
            prefix = f"R{R}/"
            control = panel[panel.role == "u"].groupby(["G", "C"]).D.mean()
            check(tests, prefix+"abs_control", control.abs().mean(), "<=", .15,
                  cells={f"{g}{c}": float(control[g, c]) for g, c in CELLS})
            t = panel[panel.role == "t"]
            for (g, c), cell in t.groupby(["G", "C"]):
                check(tests, prefix+f"cell_{g}{c}", direction(rule, g, c)*cell.D.mean(), ">=", .20)
            x = t[direction(rule, t.G, t.C) != direction("F", t.G, t.C)]
            for col in ("map1", "map2", "wide"):
                check(tests, prefix+col, (direction(rule, x.G, x.C)*x[col]).mean(), ">", 0)
            for col in ("flip", "p", "right_h"):
                require(x[col].nunique() == 2, "missing sensitivity stratum")
                for k, sub in x.groupby(col):
                    check(tests, prefix+f"{col}_{k}", (direction(rule, sub.G, sub.C)*sub.D).mean(), ">", 0)
            check(tests, prefix+"net", x.net.mean(), ">=", .05,
                  numerator=int(x.net.sum()), denominator=len(x))
        paths[rule] = dict(passed=all(v["passed"] for v in tests.values()), checks=tests)
    winners = [k for k, v in paths.items() if v["passed"]]
    require(len(winners) <= 1, "incompatible simultaneous winners")
    return dict(path=winners[0] if winners else None, hypotheses=paths)


class Intervals:
    """Reuse identical block multiplicities for every estimand; no row resampling."""
    def __init__(self):
        rng = np.random.Generator(np.random.PCG64(CONFIG["bootstrap_seed"]))
        self.weights = {}
        for n in (16, 8):
            draws = rng.integers(n, size=(CONFIG["draws"], n))
            boot = np.stack([(draws == j).sum(1) for j in range(n)], axis=1)
            self.weights[n] = np.vstack((np.ones(n), boot, 1-np.eye(n)))
        self.rows = []

    def store(self, name, values, n):
        boot = values[1:-n]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        self.rows.append(dict(metric=name, blocks=n, estimate=values[0], lo=lo, hi=hi,
                              draws_valid=np.isfinite(boot).sum(), loo_min=np.nanmin(values[-n:]),
                              loo_max=np.nanmax(values[-n:])))

    def table(self, name, data, columns, n=16):
        matrix = data.groupby("block")[columns].mean().reindex(range(n)).to_numpy(float)
        w = self.weights[n]
        valid = np.isfinite(matrix)
        with np.errstate(invalid="ignore", divide="ignore"):
            vals = (w @ np.nan_to_num(matrix)) / (w @ valid.astype(float))
        for col, v in zip(columns, vals.T):
            if np.isfinite(v[0]):
                self.store(name+"/"+col, v, n)

    def auc(self, name, group):
        # Weighted Mann-Whitney, including half credit for exact ties between blocks.
        groups = [g for _, g in group.groupby("block")]
        pos = [g.score[g.gold == 1].to_numpy() for g in groups]
        neg = [np.sort(g.score[g.gold == 0].to_numpy()) for g in groups]
        wins = np.array([[(np.searchsorted(y, x, "left")+np.searchsorted(y, x, "right")).sum()/2
                          for y in neg] for x in pos])
        w = self.weights[16]
        self.store(name+"/AUROC", ((w @ wins)*w).sum(1) /
                   ((w @ list(map(len, pos)))*(w @ list(map(len, neg)))), 16)


def contrasts(df, ci, out):
    """Walsh coefficients on E,T,G,C within R. M, L, F, MC and q are named aliases.
    p is fixed within block, so only a between-block difference can be identified.
    """
    rows = []
    for (b, R), sub in df.groupby(["block", "R"]):
        t = sub[sub.role == "t"].set_index("program")
        u = sub[sub.role == "u"].set_index("program").loc[t.index]
        signals = {"t": t.score, "u": u.score, "specific": t.score - u.score}
        basis = {k: 2*t[k]-1 for k in CUES if k != "p"}
        for n in range(1, 5):
            for keys in itertools.combinations("ETGC", n):
                basis["*".join(keys)] = (2*t[list(keys)]-1).prod(axis=1)
        for role, signal in signals.items():
            rec = dict(block=b, R=R, role=role, p=int(t.p.iloc[0]), intercept=signal.mean())
            for key, col in basis.items():
                rec[key] = (signal * col).mean()
                if key in CUES:
                    gap = signal[col > 0].to_numpy()[:, None] - signal[col < 0].to_numpy()
                    rec["rank_"+key] = ((gap > EPS) + .5*(np.abs(gap) <= EPS)).mean()
            rows.append(rec)
    table = pd.DataFrame(rows)
    table.to_csv(out/"factorial_blocks.csv", index=False)
    for (R, role), d in table.groupby(["R", "role"]):
        label = f"factorial/{role}/R{R}"
        ci.table(label, d, list(table.columns[4:]))
        w = ci.weights[16]
        y, p = d.intercept.to_numpy(), d.p.to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            effect = ((w @ (y*p))/(w @ p) - (w @ (y*(1-p)))/(w @ (1-p)))/2
            gap = y[:, None] - y[None, :]
            win = ((gap > EPS) + .5*(np.abs(gap) <= EPS))*p[:, None]*(1-p[None, :])
            rank = ((w @ win)*w).sum(1)/((w @ p)*(w @ (1-p)))
        ci.store(label+"/p_between_blocks", effect, 16)
        ci.store(label+"/rank_p_between_blocks", rank, 16)


def cue_values(row, role):
    if role == "t":
        return {k: row[k] for k in CUES}
    n = row["N"]
    return dict(M=n, L=n ^ row["G"], F=row["Fu"], MC=n ^ row["C"],
                E=row["Eu"], T=row["Tu"], p=row["pu"], q=row["qu"])


def equivalences(rows, df, ci, out):
    lookup = {(s.program, s.role): s for s in df.itertuples()}
    records = []
    for kind, left, right in equivalent(rows):
        for role in "tu":
            a, b = [lookup[r["id"], role] for r in (left, right)]
            require(a.target == b.target and a.gold == b.gold, "changed target or gold")
            delta = b.score - a.score
            rec = dict(block=a.block, kind=kind, role=role, target=a.target, gold=a.gold,
                       before=a.program, after=b.program, before_score=a.score, after_score=b.score,
                       before_pred=a.pred, after_pred=b.pred, delta=delta, abs_delta=abs(delta),
                       flip=int(min(a.pred, b.pred) >= 0 and a.pred != b.pred),
                       tied=int(min(a.pred, b.pred) < 0), correct_to_wrong=a.correct*(1-b.correct),
                       wrong_to_correct=(1-a.correct)*b.correct)
            first, last = cue_values(left, role), cue_values(right, role)
            for k in CUES:
                # No signed prediction when the cue stays fixed. Also score the
                # rule's two absolute predictions, including invariant pairs.
                direction_k = last[k]-first[k]
                rec["change_"+k] = direction_k
                rec["agreement_"+k] = (1+sign(delta)*direction_k)/2 if direction_k else np.nan
                rec["both_"+k] = int(a.pred == first[k] and b.pred == last[k])
            records.append(rec)
    pairs = pd.DataFrame(records)
    pairs.to_csv(out/"equivalence_pairs.csv", index=False)
    cols = list(pairs.loc[:, "delta":].columns)
    blocks = pairs.groupby(["block", "kind", "role"])[cols].mean().reset_index()
    blocks.to_csv(out/"equivalence_blocks.csv", index=False)
    summary = pairs.groupby(["kind", "role"]).agg(
        pairs=("block", "size"), flips=("flip", "sum"), flip_rate=("flip", "mean"),
        mean_abs_delta=("abs_delta", "mean"), ties=("tied", "sum"),
        correct_to_wrong=("correct_to_wrong", "sum"), wrong_to_correct=("wrong_to_correct", "sum"))
    summary.to_csv(out/"equivalence_summary.csv")
    for (kind, role), sub in blocks.groupby(["kind", "role"]):
        ci.table(f"equivalence/{kind}/{role}", sub, cols)


def analyze_qf(rows, answers, out, primary=True):
    out.mkdir(exist_ok=True)
    df = frame(rows, answers)
    e = edges(df)
    cells, effects = block_effects(e)
    decision = gate_one(e, effects) if primary else None
    e.to_csv(out/"edges.csv", index=False)
    cells.to_csv(out/"cells.csv", index=False)
    effects.to_csv(out/"block_effects.csv", index=False)
    e.groupby(["role", "R", "G", "C"]).agg(
        edges=("delta", "size"), mean_delta=("delta", "mean"),
        median_delta=("delta", "median"), D=("D", "mean")).to_csv(out/"direction.csv")
    ci = Intervals()
    contrasts(df, ci, out)
    equivalences(rows, df, ci, out)
    for R in (0, 1):
        ci.table(f"effects/R{R}", effects[effects.R == R], list(effects.columns[2:]))
        for rule in ("M", "L"):
            x = e[(e.R == R) & (e.role == "t")]
            x = x[direction(rule, x.G, x.C) != direction("F", x.G, x.C)]
            ci.table(f"conflict/{rule}/R{R}", x, ["net"])
    for (R, g, c, role), sub in cells.groupby(["R", "G", "C", "role"]):
        ci.table(f"cell/{role}/R{R}/{g}{c}", sub,
                 ["D", "win", "mean_delta", "map1", "map2", "wide"])
    for role in "tu":
        for R in ("all", 0, 1):
            group = df[df.role == role].copy()
            if R != "all":
                group = group[group.R == R]
            label = f"behavior/{role}/R{R}"
            # Both classes occur equally often in each block within each R.
            group["BA"] = group.correct
            group["yes"] = group.pred == 1
            group["tie"] = group.pred == -1
            ci.table(label, group, ["BA", "yes", "tie", "agree"])
            ci.auc(label, group)
    pd.DataFrame(ci.rows).to_csv(out/"intervals.csv", index=False)
    return decision


def replication(rows, primary, plain, out):
    """Matched wording changes, reported separately from either gate."""
    left, right = [frame(rows, group).set_index(["program", "role"]) for group in (primary, plain)]
    right = right.loc[left.index]
    matched = left[["block", "R", "target", "gold"]].copy()
    matched["primary"] = left.score
    matched["plain"] = right.score
    matched["delta"] = right.score - left.score
    matched["flip"] = (left.score*right.score < 0).astype(int)
    matched["accuracy_change"] = right.correct - left.correct
    matched["yes_change"] = (right.pred == 1).astype(int) - (left.pred == 1).astype(int)
    matched = matched.reset_index()
    matched.to_csv(out/"replication.csv", index=False)
    ci = Intervals()
    for (role, R), group in matched.groupby(["role", "R"]):
        ci.table(f"plain_minus_primary/{role}/R{R}", group,
                 ["delta", "flip", "accuracy_change", "yes_change"])
    pd.DataFrame(ci.rows).to_csv(out/"replication_intervals.csv", index=False)


def diagnose(rows, primary, answers, path, out):
    require(path in ("M", "L"), "no passing primary path")
    out.mkdir(exist_ok=True)
    direct = {(s["program"], s["role"]): s["pred"] for s in primary}
    lookup = {(s["program"], s["task"], s["cell"]): s["pred"] for s in answers}
    require(len(lookup) == len(answers) == 128*13, "incomplete diagnosis")
    results, execution = [], []
    for r in rows:
        if not r["diagnostic"]:
            continue
        pid = r["id"]

        def get(task, i=None):
            return lookup[pid, task, i]

        base = {k: r[k] for k in ("block", "R", "G", "C", "F", "Fu", "L", "M", "t", "u")}
        base["program"] = pid
        y = [get("f", i) for i in range(8)]
        ii = witness_indices(r)
        for i, bits in enumerate(BITS):
            execution.append(dict(**base, cell=i, bits="".join(map(str, bits)), witness=int(i in ii),
                                  gold=r["truth_table"][i], pred=y[i], correct=int(y[i] == r["truth_table"][i])))

        def indirect(pairs):
            if any(y[j] < 0 for pair in pairs for j in pair):
                return -1
            return int(any(y[a] != y[b] for a, b in pairs))

        # The other six calls cannot change any of the v1.0 gates.
        witness_F = indirect([ii])
        whole_F = indirect([(i, i+4) for i in range(4)])
        whole_u = indirect([(i, i+2) for i in (0, 1, 4, 5)])
        h_ok = all(get("h", i) == r["h_table"][i] for i in ii)
        f_ok = all(y[i] == r["truth_table"][i] for i in ii)
        conflict = r[path] != r["F"]
        qf = direct[pid, "t"]
        same = conflict and get("M") == r["M"] and h_ok and f_ok and qf >= 0 and qf != r["F"]
        results.append(dict(**base, conflict=int(conflict), QF=qf, QF_u=direct[pid, "u"],
                            QF_ok=int(qf == r["F"]), M_pred=get("M"), M_ok=int(get("M") == r["M"]),
                            h_ok=int(h_ok), f_ok=int(f_ok), W_pred=get("W"), V_pred=get("V"),
                            W_ok=int(get("W") == r["F"]), V_ok=int(get("V") == r["F"]),
                            predicted_table="".join("?" if x < 0 else str(x) for x in y),
                            all8=int(y == r["truth_table"]), witness_F=witness_F, full_F=whole_F,
                            full_Fu=whole_u, witness_ok=int(witness_F == r["F"]),
                            full_ok=int(whole_F == r["F"]), full_u_ok=int(whole_u == r["Fu"]),
                            same=int(same)))
    df = pd.DataFrame(results)
    ex = pd.DataFrame(execution)
    df.to_csv(out/"cross_items.csv", index=False)
    ex.to_csv(out/"execution.csv", index=False)
    tests, counts, cross = {}, [], []
    ci = Intervals()
    for R in ("all", 0, 1):
        g = df if R == "all" else df[df.R == R]
        x = ex if R == "all" else ex[ex.R == R]
        prefix = f"R{R}/"

        def rate(name, values, minimum=None):
            n, total = int(values.sum()), len(values)
            value = n/total if total else None
            counts.append(dict(R=R, metric=name, numerator=n, denominator=total, value=value))
            if minimum is not None:
                require(total, "empty diagnostic stratum")
                check(tests, prefix+name, value, ">=", minimum, numerator=n, denominator=total)
            return value

        for col, factor, cutoff in (("M_ok", "M", .85), ("h_ok", "L", .75),
                                    ("f_ok", "F", .70), ("V_ok", "F", .85), ("W_ok", "F", None)):
            rates = [rate(f"{col}_{factor}{v}", g.loc[g[factor] == v, col]) for v in (0, 1)]
            require(g[factor].mean() == .5, "unbalanced diagnostics")
            rate(col+"_balanced", g[col], cutoff if R != "all" else None)
            require(math.isclose(np.mean(rates), g[col].mean()), "BA mismatch")
        rate("conflict_f", g.loc[g.conflict == 1, "f_ok"], .60 if R != "all" else None)
        rate("same", g.same)
        check(tests, prefix+"same", int(g.same.sum()), ">=", 8 if R == "all" else 3,
              numerator=int(g.same.sum()), denominator=len(g))
        for i, sub in x.groupby("cell"):
            rate(f"exec_{i:03b}", sub.correct)
        rate("exec_micro", x.correct)
        for col in ("QF_ok", "witness_ok", "full_ok", "full_u_ok", "all8"):
            rate(col, g[col])
        rate("QF_error_given_all8", 1-g.loc[g.all8 == 1, "QF_ok"])
        for key, q, gold in (("witness_F", "QF", "F"), ("full_F", "QF", "F"), ("full_Fu", "QF_u", "Fu")):
            for a, b in itertools.product((-1, 0, 1), repeat=2):
                cross.append(dict(R=R, indirect=key, direct=q, indirect_pred=a, direct_pred=b,
                                  numerator=int(((g[key] == a) & (g[q] == b)).sum()), denominator=len(g)))
            for a, b in itertools.product((False, True), repeat=2):
                rate(f"{key}_correct_{a}_direct_correct_{b}",
                     ((g[key] == g[gold]) == a) & ((g[q] == g[gold]) == b))
        ci.table(prefix.rstrip("/"), g, ["M_ok", "h_ok", "f_ok", "W_ok", "V_ok", "all8",
                                        "QF_ok", "witness_ok", "full_ok", "full_u_ok", "same"], 8)
    pd.DataFrame(cross).to_csv(out/"cross_counts.csv", index=False)
    pd.DataFrame(ci.rows).to_csv(out/"intervals.csv", index=False)
    atomic_json(out/"counts.json", counts)
    return dict(passed=all(v["passed"] for v in tests.values()), checks=tests)
