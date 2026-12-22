"""Section 5.3 behavioural metrics from {split}_behavior.parquet.

Score per (program, task, input) = (m - m') / 2 where m = logP(A)-logP(B) under A=Yes and
m' the same difference under B=Yes. Positive -> Yes; zero -> tie, counted wrong.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from experiment import load_config, require_test_lock  # noqa: E402


def paired(df):
    a = df[df.answer_mapping == "AyesBno"].set_index(["program_id", "task", "queried_input"])
    b = df[df.answer_mapping == "ByesAno"].set_index(["program_id", "task", "queried_input"])
    if not a.index.is_unique or not b.index.is_unique or set(a.index) != set(b.index) or len(a) + len(b) != len(df):
        raise ValueError("Expected exactly one row per item and answer mapping")
    b = b.loc[a.index]
    keys = ["block_id", "family", "split", "variant", "slot", "gold"]
    if not a[keys].equals(b[keys]) or not np.isfinite(df.margin_AminusB).all():
        raise ValueError("Mismatched item metadata or nonfinite answer margin")
    out = a[keys].copy()
    out["m"] = a.margin_AminusB
    out["m_swap"] = b.margin_AminusB
    out["score"] = (a.margin_AminusB - b.margin_AminusB) / 2
    out["pred_yes"] = np.where(out.score > 0, 1, np.where(out.score < 0, 0, -1))  # -1 tie
    out["correct"] = (out.pred_yes == out.gold).astype(int)
    out["enc1_yes"] = np.where(a.margin_AminusB > 0, 1, np.where(a.margin_AminusB < 0, 0, -1))
    out["enc2_yes"] = np.where(b.margin_AminusB < 0, 1, np.where(b.margin_AminusB > 0, 0, -1))
    out["enc1_correct"] = (out.enc1_yes == out.gold).astype(int)
    out["enc2_correct"] = (out.enc2_yes == out.gold).astype(int)
    out["enc_agree"] = ((out.enc1_yes == out.enc2_yes) & (out.enc1_yes >= 0)).astype(int)
    return out.reset_index()


def ba(g):
    pos, neg = g[g.gold == 1], g[g.gold == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return 0.5 * ((pos.pred_yes == 1).mean() + (neg.pred_yes == 0).mean())


def ba_col(g, col):
    pos, neg = g[g.gold == 1], g[g.gold == 0]
    return 0.5 * ((pos[col] == 1).mean() + (neg[col] == 0).mean())


def subsets(p):
    main = p[p.variant.isin(["A", "B"]) & p.slot.isin(["u", "v"])]
    qs = p[(p.task == "QS") & (((p.variant.isin(["A", "A0"])) & (p.slot == "u")) | ((p.variant.isin(["B", "B0"])) & (p.slot == "v")))]
    return {
        "QF_main": main[main.task == "QF"],
        "QN_main": main[main.task == "QN"],
        "QS_struct": qs,
    }


def confusion(g):
    return {"tp": int(((g.gold == 1) & (g.pred_yes == 1)).sum()), "fn": int(((g.gold == 1) & (g.pred_yes != 1)).sum()),
            "tn": int(((g.gold == 0) & (g.pred_yes == 0)).sum()), "fp": int(((g.gold == 0) & (g.pred_yes != 0)).sum()),
            "ties": int((g.pred_yes == -1).sum()), "n": int(len(g)), "pos_rate_gold": float(g.gold.mean()),
            "pred_yes_rate": float((g.pred_yes == 1).mean())}


def metrics_for(p):
    """All Section 5.3 metrics for a frame restricted to one family (or several)."""
    s = subsets(p)
    m = {}
    for k, g in s.items():
        m[f"{k}_BA"] = ba(g)
        m[f"{k}_BA_enc1"] = ba_col(g, "enc1_yes")
        m[f"{k}_BA_enc2"] = ba_col(g, "enc2_yes")
        m[f"{k}_enc_agree"] = g.enc_agree.mean()
        m[f"{k}_n"] = len(g)
    main = p[p.variant.isin(["A", "B"])]
    conflict = main[((main.variant == "A") & (main.slot == "u")) | ((main.variant == "B") & (main.slot == "v"))]
    for task, wrong in (("QF", 1), ("QN", 0)):
        pred = conflict[conflict.task == task].pred_yes
        m[f"conflict_{task}_{'yes' if wrong else 'no'}_rate"] = (pred == wrong).mean()
        m[f"conflict_{task}_tie_rate"] = (pred == -1).mean()
        m[f"conflict_{task}_error_rate"] = (pred.isin((wrong, -1))).mean()
    m["conflict_n"] = int((conflict.task == "QF").sum())
    # policy pair all-correct (4 QN judgements A/B x u/v), and w both correct
    qn = main[main.task == "QN"]
    four = qn[qn.slot.isin(["u", "v"])].groupby("block_id").correct.agg(["sum", "count"])
    m["policy_pair_all_correct"] = float((four["sum"] == 4).mean())
    m["policy_pair_n_blocks"] = int(len(four))
    ww = qn[qn.slot == "w"].groupby("block_id").correct.agg(["sum", "count"])
    m["policy_w_both_correct"] = float((ww["sum"] == 2).mean())
    # same-function stability: A vs A0, B vs B0, per queried variable, QF and QN
    for task in ("QF", "QN"):
        t = p[p.task == task].set_index(["block_id", "variant", "slot"])
        agree, both = [], []
        for orig, ctl in (("A", "A0"), ("B", "B0")):
            o = t.xs(orig, level="variant")
            c = t.xs(ctl, level="variant").loc[o.index]
            agree.append((o.pred_yes.values == c.pred_yes.values) & (o.pred_yes.values >= 0))
            both.append((o.correct.values == 1) & (c.correct.values == 1))
        m[f"stability_{task}_agree"] = float(np.concatenate(agree).mean())
        m[f"stability_{task}_both_correct"] = float(np.concatenate(both).mean())
    # QF vs QN consistency (should be opposite answers)
    qf = p[p.task == "QF"].set_index(["program_id", "queried_input"])
    qn2 = p[p.task == "QN"].set_index(["program_id", "queried_input"]).loc[qf.index]
    opp = (qf.pred_yes.values != qn2.pred_yes.values) & (qf.pred_yes.values >= 0) & (qn2.pred_yes.values >= 0)
    m["QF_QN_opposite_rate"] = float(opp.mean())
    m["QF_QN_both_correct"] = float(((qf.correct.values == 1) & (qn2.correct.values == 1)).mean())
    mainmask = qf.variant.isin(["A", "B"]).values & qf.slot.isin(["u", "v"]).values
    m["QF_QN_opposite_rate_main"] = float(opp[mainmask].mean())
    m["QF_QN_both_correct_main"] = float(((qf.correct.values == 1) & (qn2.correct.values == 1))[mainmask].mean())
    return m


def table(p):
    rows = []
    for fam, g in p.groupby("family"):
        rows.append({"family": fam, **metrics_for(g)})
    fams = [r for r in rows]
    mean = {"family": "mean(" + "+".join(r["family"] for r in fams) + ")"}
    for k in fams[0]:
        if k != "family":
            mean[k] = float(np.mean([r[k] for r in fams]))
    rows.append(mean)
    return pd.DataFrame(rows)


def confusion_tables(p):
    out = {}
    for fam, g in list(p.groupby("family")) + [("all", p)]:
        for k, s in subsets(g).items():
            out[f"{fam}/{k}"] = confusion(s)
    for fam, g in list(p.groupby("family")) + [("all", p)]:
        for task in ("QS", "QF", "QN"):
            out[f"{fam}/{task}_all_items"] = confusion(g[g.task == task])
    return out


def intervention_candidates(p):
    qn = p[(p.task == "QN") & p.variant.isin(["A", "B"]) & p.slot.isin(["u", "v"])]
    s = qn.groupby(["family", "block_id"]).correct.sum()
    ok = s[s == 4].reset_index()
    return {"n_blocks": int(len(ok)), "per_family": ok.family.value_counts().to_dict(), "blocks": ok.block_id.tolist()}


def bootstrap(p, n=2000, seed=42):
    """Per family, resample 36 blocks with replacement; all questions/controls move with the block."""
    rng = np.random.default_rng(seed)
    out = []
    for fam, g in p.groupby("family"):
        blocks = sorted(g.block_id.unique())
        idx = rng.choice(len(blocks), size=(n, len(blocks)), replace=True)
        res = {"family": [fam] * n, "rep": np.arange(n)}
        for key, s in zip(("QF_BA", "QN_BA", "QS_BA"), ("QF_main", "QN_main", "QS_struct")):
            sub = subsets(g)[s]
            cnt = np.zeros((len(blocks), 4))  # tp, pos, tn, neg
            bi = {b: k for k, b in enumerate(blocks)}
            for b, gg in sub.groupby("block_id"):
                cnt[bi[b]] = [((gg.gold == 1) & (gg.pred_yes == 1)).sum(), (gg.gold == 1).sum(),
                              ((gg.gold == 0) & (gg.pred_yes == 0)).sum(), (gg.gold == 0).sum()]
            S = cnt[idx].sum(axis=1)
            res[key] = 0.5 * (S[:, 0] / S[:, 1] + S[:, 2] / S[:, 3])
        out.append(pd.DataFrame(res))
    return pd.concat(out, ignore_index=True)


def main():
    run = Path(sys.argv[1])
    split = sys.argv[2]
    if split == "test":
        require_test_lock(run)
    df = pd.read_parquet(run / f"{split}_behavior.parquet")
    p = paired(df)
    p.to_parquet(run / f"{split}_behavior_paired.parquet")
    t = table(p)
    t.to_csv(run / f"{split}_behavior_metrics.csv", index=False)
    (run / f"{split}_confusion.json").write_text(json.dumps(confusion_tables(p), indent=1))
    (run / f"{split}_intervention_candidates.json").write_text(json.dumps(intervention_candidates(p), indent=1))
    cfg = load_config(run)["probe"]["bootstrap"]
    bs = bootstrap(p, n=cfg["reps"], seed=cfg["seed"])
    bs.to_parquet(run / f"{split}_behavior_bootstrap_reps.parquet")
    with pd.option_context("display.width", 250, "display.max_columns", 80):
        print(t.T.to_string())
    print(intervention_candidates(p)["per_family"])


if __name__ == "__main__":
    main()
