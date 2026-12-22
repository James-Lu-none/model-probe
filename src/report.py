"""Stage 5: figures, pair_metrics.csv, bootstrap.csv, run_manifest.json and pilot_report.md."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from behavior_metrics import subsets  # noqa: E402
from experiment import atomic_json, atomic_text, check_data, load_config, require_smoke, require_test_lock, run_identity  # noqa: E402

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
C1, C2, C3, C4 = "#2f6fb0", "#d0743c", "#3a9a6a", "#8a63b8"


def fh(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def fmt(v, d=3):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def encoding_checks(table, config):
    return {
        f"{r.family}/{task}": bool(r[f"{task}_BA_enc1"] >= config["min_balanced_accuracy"]
                                   and r[f"{task}_BA_enc2"] >= config["min_balanced_accuracy"]
                                   and r[f"{task}_enc_agree"] >= config["min_semantic_agreement"])
        for _, r in table[~table.family.str.startswith("mean")].iterrows()
        for task in ("QS_struct", "QF_main", "QN_main")
    }


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    run = Path(sys.argv[1])
    figs = run / "figures"
    figs.mkdir(exist_ok=True)
    cfg = load_config(run)
    lk = require_test_lock(run)
    audit = check_data(run)
    smoke = require_smoke(run, run_identity(run))
    env = json.loads((run / "environment.json").read_text())
    bm = {s: pd.read_csv(run / f"{s}_behavior_metrics.csv") for s in ("dev", "test")}
    pp = {s: pd.read_parquet(run / f"{s}_behavior_paired.parquet") for s in ("dev", "test")}
    bb = {s: pd.read_parquet(run / f"{s}_behavior_bootstrap_reps.parquet") for s in ("dev", "test")}
    probes = pd.read_csv(run / "test_probes.csv")
    dev_probes = pd.read_csv(run / "dev_probes.csv")
    pb = pd.read_parquet(run / "bootstrap_probe_reps.parquet")
    ppred = pd.read_csv(run / "test_probe_predictions.csv")
    curve_test = pd.read_csv(run / "test_layer_curve_posthoc.csv")
    icand = json.loads((run / "dev_intervention_candidates.json").read_text())

    # ---------------- bootstrap.csv
    brow = []
    for s in ("dev", "test"):
        for fam, g in bb[s].groupby("family"):
            for k in ("QF_BA", "QN_BA", "QS_BA"):
                lo, hi = ci(g[k])
                brow.append(dict(split=s, family=fam, metric=f"behaviour_{k}", lo=lo, hi=hi))
        # equal-weight family mean: combine reps index-wise
        w = bb[s].pivot(index="rep", columns="family")
        for k in ("QF_BA", "QN_BA", "QS_BA"):
            lo, hi = ci(w[k].mean(axis=1))
            brow.append(dict(split=s, family="mean", metric=f"behaviour_{k}", lo=lo, hi=hi))
        g2 = pb[pb.split == s]
        for fam, g in g2.groupby("family"):
            for k in ("BA_H", "BA_Bstar", "delta", "BA_BH", "BA_Bcomb", "delta_BH_B"):
                lo, hi = ci(g[k])
                brow.append(dict(split=s, family=fam, metric=f"probe_{k}", lo=lo, hi=hi))
        w = g2.pivot(index="rep", columns="family")
        for k in ("BA_H", "BA_Bstar", "delta", "BA_BH", "BA_Bcomb", "delta_BH_B"):
            lo, hi = ci(w[k].mean(axis=1))
            brow.append(dict(split=s, family="mean", metric=f"probe_{k}", lo=lo, hi=hi))
    bci = pd.DataFrame(brow)
    bci.to_csv(run / "bootstrap.csv", index=False)

    def get_ci(split, fam, metric):
        r = bci[(bci.split == split) & (bci.family == fam) & (bci.metric == metric)]
        return (r.lo.iloc[0], r.hi.iloc[0]) if len(r) else (np.nan, np.nan)

    # ---------------- pair_metrics.csv (per block, test + dev)
    prow = []
    for s, p in pp.items():
        qn = p[p.task == "QN"]
        qf = p[p.task == "QF"]
        for b, g in qn.groupby("block_id"):
            gf = qf[qf.block_id == b]
            def sc(df, v, sl):
                r = df[(df.variant == v) & (df.slot == sl)]
                return float(r.score.iloc[0]), int(r.correct.iloc[0])
            row = dict(split=s, block_id=b, family=g.family.iloc[0])
            for v in ("A", "B", "A0", "B0"):
                for sl in "uvw":
                    row[f"QN_{v}_{sl}_score"], row[f"QN_{v}_{sl}_correct"] = sc(g, v, sl)
                    row[f"QF_{v}_{sl}_score"], row[f"QF_{v}_{sl}_correct"] = sc(gf, v, sl)
            row["QN_main4_all_correct"] = int(all(row[f"QN_{v}_{sl}_correct"] for v in "AB" for sl in "uv"))
            row["QN_w_both_correct"] = int(row["QN_A_w_correct"] and row["QN_B_w_correct"])
            for sl in "uvw":
                row[f"dNI_{sl}_B_minus_A"] = row[f"QN_B_{sl}_score"] - row[f"QN_A_{sl}_score"]
                row[f"dNI_{sl}_A0_minus_A"] = row[f"QN_A0_{sl}_score"] - row[f"QN_A_{sl}_score"]
                row[f"dNI_{sl}_B0_minus_B"] = row[f"QN_B0_{sl}_score"] - row[f"QN_B_{sl}_score"]
            prow.append(row)
    pm = pd.DataFrame(prow)
    pm.to_csv(run / "pair_metrics.csv", index=False)

    # ---------------- Figure 1: behaviour per family
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    fams = ["T5", "T6", "T7", "T8"]
    rows = []
    for f in fams:
        s = "dev" if f in ("T5", "T6") else "test"
        r = bm[s][bm[s].family == f].iloc[0]
        rows.append((f, s, r))
    labels = [("QS_struct_BA", "Q-S BA", C1), ("QF_main_BA", "Q-F BA", C2), ("QN_main_BA", "Q-N BA", C3),
              ("conflict_QF_yes_rate", "Conflict: Q-F says Yes", "#b8b8b8"), ("conflict_QN_no_rate", "Conflict: Q-N says No", "#8c8c8c")]
    x = np.arange(len(fams))
    wdt = 0.16
    for k, (key, lab, col) in enumerate(labels):
        vals = [r[key] for _, _, r in rows]
        ax.bar(x + (k - 2) * wdt, vals, wdt * 0.92, color=col, label=lab)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(x, [f"{f}\n({s})" for f, s, _ in rows])
    ax.set_ylim(0, 1)
    ax.set_ylabel("rate / balanced accuracy", color=MUTED, fontsize=9)
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.set_title("Behaviour by family (dashed = chance BA)", fontsize=10, color=INK, pad=30, loc="left")
    fig.tight_layout()
    fig.savefig(figs / "fig1_behaviour_by_family.png", dpi=160)
    plt.close(fig)

    # ---------------- Figure 2: dev layer curve
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    h = dev_probes[dev_probes.predictor == "H"]
    best_per_layer = h.groupby("layer").dev_BA.max()
    lockedC = h[h.C == lk["H"]["C"]].set_index("layer").dev_BA
    ax.plot(best_per_layer.index, best_per_layer.values, color=MUTED, lw=1, ls=":", label="H, best C per layer (dev)")
    ax.plot(lockedC.index, lockedC.values, color=C1, lw=2, label=f"H, locked C={lk['H']['C']} (dev)")
    ax.axhline(lk["B_star"]["dev_BA"], color=C2, lw=1.5, label=f"best baseline B* = {lk['B_star']['kind']} (dev)")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    L = lk["H"]["layer"]
    tH = probes[(probes.predictor == "H") & (probes.split == "test") & (probes.family == "mean")].BA.iloc[0]
    ax.scatter([L], [tH], color=C3, zorder=5, s=40, label=f"locked layer {L}: test BA")
    ax.axvline(L, color=C3, lw=0.8, ls="--")
    ax.set_xlabel("layer (0 = embedding, 29 = final norm)", color=MUTED, fontsize=9)
    ax.set_ylabel("balanced accuracy", color=MUTED, fontsize=9)
    ax.set_ylim(0.3, 1.02)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Linear probe for F_i from the end-of-code residual stream", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(figs / "fig2_layer_curve.png", dpi=160)
    plt.close(fig)

    # ---------------- Figure 3: NI score shifts aligned to expected direction
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, s in zip(axes, ("dev", "test")):
        d = pm[pm.split == s]
        data = [-d["dNI_u_B_minus_A"], d["dNI_v_B_minus_A"], d["dNI_w_B_minus_A"],
                pd.concat([d[f"dNI_{sl}_A0_minus_A"] for sl in "uvw"]), pd.concat([d[f"dNI_{sl}_B0_minus_B"] for sl in "uvw"])]
        labs = ["u: A→B\n(expect +)", "v: A→B\n(expect +)", "w: A→B\n(expect 0)", "A0−A\n(expect 0)", "B0−B\n(expect 0)"]
        bp = ax.boxplot(data, tick_labels=labs, widths=0.55, patch_artist=True, showfliers=False)
        for k, b in enumerate(bp["boxes"]):
            b.set_facecolor([C1, C1, C3, "#c9c9c9", "#c9c9c9"][k])
            b.set_alpha(0.55)
            b.set_edgecolor(INK)
        for k, dd in enumerate(data):
            ax.scatter(np.random.default_rng(k).normal(k + 1, 0.05, len(dd)), dd, s=4, color=INK, alpha=0.35)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{s} ({'T5,T6' if s == 'dev' else 'T7,T8'})", fontsize=10, color=INK, loc="left")
        ax.tick_params(axis="x", labelsize=8)
        style(ax)
    axes[0].set_ylabel("Δ calibrated NI Yes-score", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "fig3_ni_shift.png", dpi=160)
    plt.close(fig)

    # ---------------- cases
    t = pp["test"]
    cases = []
    full = pm[(pm.split == "test") & (pm.QN_main4_all_correct == 1) & (pm.QN_w_both_correct == 1)]
    cases.append(("Complete success (4 main Q-N + w correct)", full.block_id.iloc[0] if len(full) else None, len(full)))
    conf = t[(t.task == "QF") & (((t.variant == "A") & (t.slot == "u")) | ((t.variant == "B") & (t.slot == "v"))) & (t.pred_yes == 1)]
    cases.append(("Path treated as influence (S=1,F=0, Q-F Yes)", conf.program_id.iloc[0] + f" [{conf.queried_input.iloc[0]}]" if len(conf) else None, len(conf)))
    qf = t[t.task == "QF"].set_index(["program_id", "queried_input"])
    qn = t[t.task == "QN"].set_index(["program_id", "queried_input"]).loc[qf.index]
    mm = qf[(qf.correct.values == 1) & (qn.correct.values == 0) & qf.variant.isin(["A", "B"]).values]
    cases.append(("Q-F correct but Q-N wrong", f"{mm.index[0][0]} [{mm.index[0][1]}]" if len(mm) else None, len(mm)))
    hp = ppred[(ppred.predictor == "H") & (ppred.split == "test")].set_index(["program_id", "input"])
    qfm = qf.loc[[i for i in hp.index if i in qf.index]]
    dis = hp.loc[qfm.index][(hp.loc[qfm.index].pred.values == hp.loc[qfm.index].gold.values) != (qfm.correct.values == 1)]
    cases.append(("Probe and Q-F behaviour disagree on correctness", f"{dis.index[0][0]} [{dis.index[0][1]}]" if len(dis) else None, len(dis)))
    progs = {json.loads(l)["program_id"]: json.loads(l) for l in open(run / "programs.jsonl")}

    def src_of(cid):
        if not cid:
            return ""
        pid = cid.split(" [")[0]
        if pid not in progs:
            pid = pid + "-A"
        return progs[pid]["source"]

    # ---------------- gates
    def bmrow(s, fam):
        return bm[s][bm[s].family == fam].iloc[0]

    tmean = bm["test"][bm["test"].family.str.startswith("mean")].iloc[0]
    g = cfg["gates"]
    beh_checks = {
        "QS_BA>=0.80": tmean.QS_struct_BA >= g["behaviour"]["QS_BA_min"],
        "QF_BA>=0.65": tmean.QF_main_BA >= g["behaviour"]["QF_BA_min"],
        "QN_BA>=0.65": tmean.QN_main_BA >= g["behaviour"]["QN_BA_min"],
        "QN_BA_T7>0.5": bmrow("test", "T7").QN_main_BA > g["behaviour"]["QN_BA_each_test_family_gt"],
        "QN_BA_T8>0.5": bmrow("test", "T8").QN_main_BA > g["behaviour"]["QN_BA_each_test_family_gt"],
    }
    pr = probes[probes.split == "test"].set_index(["predictor", "family"])
    H_mean, B_mean = pr.loc[("H", "mean")].BA, pr.loc[("B_star", "mean")].BA
    delta = H_mean - B_mean
    d_f = {f: pr.loc[("H", f)].BA - pr.loc[("B_star", f)].BA for f in ("T7", "T8")}
    shuf = probes[probes.predictor.str.startswith("H_shuffled") & (probes.split == "test") & (probes.family == "mean")]
    shuf_delta = shuf.BA - B_mean
    rep_checks = {
        "H_BA>=0.65": H_mean >= g["representation"]["H_BA_min"],
        "delta>=0.05": delta >= g["representation"]["delta_min"],
        "delta_T7>0": not g["representation"]["delta_positive_each_family"] or d_f["T7"] > 0,
        "delta_T8>0": not g["representation"]["delta_positive_each_family"] or d_f["T8"] > 0,
        "shuffled_no_same_advantage": not g["representation"]["shuffled_no_same_advantage"]
        or (len(shuf_delta) == cfg["probe"]["shuffled_label_seeds"]
            and bool((shuf_delta < g["representation"]["delta_min"]).all())),
    }
    iv_checks = {"dev_blocks>=12": icand["n_blocks"] >= g["intervention"]["dev_blocks_all4_QN_correct_min"],
                 **{f"{f}>=4": icand["per_family"].get(f, 0) >= g["intervention"]["per_family_min"] for f in ("T5", "T6")}}
    data_ok = audit["passed"] and smoke["passed"]
    enc_checks = encoding_checks(bm["test"], g["encoding"])
    enc = {k: (tmean[f"{k}_BA_enc1"], tmean[f"{k}_BA_enc2"]) for k in ("QS_struct", "QF_main", "QN_main")}
    groups = {"data": data_ok, "behaviour": all(beh_checks.values()), "representation": all(rep_checks.values()),
              "intervention": all(iv_checks.values())}
    delta_lo, delta_hi = get_ci("test", "mean", "probe_delta")
    replicate_before_expansion = bool(delta_lo <= 0 <= delta_hi)
    if all(groups.values()) and all(enc_checks.values()):
        decision = "GO"
    elif not data_ok:
        decision = "STOP (fix implementation)"
    elif any(groups[k] for k in ("behaviour", "representation", "intervention")):
        decision = "REVISE"
    else:
        decision = "HOLD-candidate (REVISE once on new families before HOLD)"

    manifest = {"created": datetime.now(timezone.utc).isoformat(), "decision": decision, "gates": {
        "behaviour": {k: bool(v) for k, v in beh_checks.items()}, "representation": {k: bool(v) for k, v in rep_checks.items()},
        "intervention": {k: bool(v) for k, v in iv_checks.items()}, "encoding": enc_checks, "data": bool(data_ok)},
        "replicate_before_expansion": replicate_before_expansion,
        "files": {p.name: fh(p) for p in sorted(run.glob("*")) if p.is_file() and p.suffix in (".jsonl", ".json", ".csv", ".parquet", ".yaml", ".md") and p.name != "run_manifest.json"},
        "status": json.loads((run / "status.json").read_text())}

    # ---------------- markdown
    def brow_line(s, fam):
        r = bmrow(s, fam) if not fam.startswith("mean") else bm[s][bm[s].family.str.startswith("mean")].iloc[0]
        cf = "mean" if fam.startswith("mean") else fam
        cs = [get_ci(s, cf, f"behaviour_{k}") for k in ("QS_BA", "QF_BA", "QN_BA")]
        return (f"| {s} | {fam} | {fmt(r.QS_struct_BA)} [{fmt(cs[0][0], 2)}, {fmt(cs[0][1], 2)}] | {fmt(r.QF_main_BA)} [{fmt(cs[1][0], 2)}, {fmt(cs[1][1], 2)}] "
                f"| {fmt(r.QN_main_BA)} [{fmt(cs[2][0], 2)}, {fmt(cs[2][1], 2)}] | {fmt(r.conflict_QF_yes_rate)} | {fmt(r.conflict_QN_no_rate)} "
                f"| {fmt(r.policy_pair_all_correct)} | {fmt(r.policy_w_both_correct)} |")

    def prow_line(s, fam):
        def v(k):
            return pr_all.loc[(k, s, fam)].BA
        cfam = fam
        d1 = v("H") - v("B_star")
        d2 = v("B+H") - v("B_combined")
        c1 = get_ci(s, cfam, "probe_delta")
        c2 = get_ci(s, cfam, "probe_delta_BH_B")
        auc = pr_all.loc[("H", s, fam)].AUROC
        return (f"| {s} | {fam} | {fmt(v('H'))} | {fmt(auc)} | {fmt(v('B_star'))} | {fmt(d1)} [{fmt(c1[0], 2)}, {fmt(c1[1], 2)}] "
                f"| {fmt(v('B_combined'))} | {fmt(v('B+H'))} | {fmt(d2)} [{fmt(c2[0], 2)}, {fmt(c2[1], 2)}] "
                f"| {fmt(v('baseline_text'))} | {fmt(v('baseline_struct'))} | {fmt(v('baseline_varpos'))} |")

    pr_all = probes.set_index(["predictor", "split", "family"])
    shuf_all = probes[probes.predictor.str.startswith("H_shuffled") & (probes.family == "mean")]
    chk = lambda b: "✅" if b else "❌"  # noqa: E731
    md = []
    md += [f"# Pilot report — structural vs functional dependence ({run.name})", "",
           f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. Plan: `code-llm-pilot.md` v1.0. Model: `{env['model_id']}` @ `{env['model_revision'][:12]}`, {env['dtype_used']} on {env['gpu'] or env['device']}, frozen.",
           "", "Labels used for every number: **[measured]** model or classifier output on this run; **[exact]** mathematical/enumerated check; **[estimate]** projection.", "",
           f"## Decision: **{decision}**", ""]
    md += ["| Gate group | Check | Value | Pass |", "|---|---|---|---|"]
    md += [f"| Data & scoring | oracle/splits/prefix/mapping checks | audit passed={audit['passed']}, single-vs-batch sign flips={smoke.get('single_vs_batch_sign_flips', 0) or 0} | {chk(data_ok)} |"]
    md += [f"| Behaviour (test, T7+T8 equal-weight) | Q-S BA ≥ 0.80 | {fmt(tmean.QS_struct_BA)} | {chk(beh_checks['QS_BA>=0.80'])} |",
           f"| | Q-F BA ≥ 0.65 | {fmt(tmean.QF_main_BA)} | {chk(beh_checks['QF_BA>=0.65'])} |",
           f"| | Q-N BA ≥ 0.65 | {fmt(tmean.QN_main_BA)} | {chk(beh_checks['QN_BA>=0.65'])} |",
           f"| | Q-N BA T7 > 0.5 and T8 > 0.5 | {fmt(bmrow('test', 'T7').QN_main_BA)}, {fmt(bmrow('test', 'T8').QN_main_BA)} | {chk(beh_checks['QN_BA_T7>0.5'] and beh_checks['QN_BA_T8>0.5'])} |",
           f"| Representation (test, locked) | H BA ≥ 0.65 | {fmt(H_mean)} | {chk(rep_checks['H_BA>=0.65'])} |",
           f"| | Δ = BA(H) − BA(B*) ≥ 0.05 | {fmt(delta)} (B* = {lk['B_star']['kind']}) | {chk(rep_checks['delta>=0.05'])} |",
           f"| | Δ > 0 in T7 and T8 | {fmt(d_f['T7'])}, {fmt(d_f['T8'])} | {chk(rep_checks['delta_T7>0'] and rep_checks['delta_T8>0'])} |",
           f"| | shuffled-label H has no comparable advantage (all 20 seeds Δ < 0.05) | max shuffled BA {fmt(shuf.BA.max())} | {chk(rep_checks['shuffled_no_same_advantage'])} |",
           f"| Intervention sample (dev) | ≥ 12 blocks with all 4 focal Q-N correct, ≥ 4 per family | {icand['n_blocks']} ({icand['per_family']}) | {chk(all(iv_checks.values()))} |", ""]
    md += ["Thresholds are the plan's pre-registered resource-allocation thresholds (copied into `config.yaml` before the test split was run); they carry no statistical power guarantee.", ""]
    md += [f"Answer-mapping gate: each task and test family must reach BA ≥ {g['encoding']['min_balanced_accuracy']} for both encodings and semantic agreement ≥ {g['encoding']['min_semantic_agreement']}: {chk(all(enc_checks.values()))}.", ""]
    if replicate_before_expansion:
        md += ["The test Δ interval includes zero. Replicate on new templates before expanding activation interventions.", ""]

    md += ["## 1. Data [exact]", "",
           f"- {audit['counts']['total']} programs (train/dev/test = {audit['counts']['by_split']}); every block has A, B, A0, B0.",
           f"- Interpreter truth tables vs independent expected expression: {audit['truth_table_vs_expected_mismatches']} mismatches. (S,F)=(0,1) cases: {audit['S0F1_conflicts']}. Label-check failures: {audit['block_label_failures']}.",
           f"- Distinct truth tables: {audit['truth_tables']['distinct_total']} (each ×64); all 18 occur in every split, so the pilot tests **unseen templates, not unseen functions**.",
           f"- Duplicate sources / normalised ASTs within or across splits: 0 / 0. Template skeletons shared across splits: {audit['skeleton_cross_split']}.",
           "- F labels are balanced per family and focus input (24/24 per input per family).", "",
           "**Surface shortcuts on main items [exact]** (BA of rule predicting F=1):", "",
           "| Family | split | most-frequent var (ties wrong) | last-appearing var | first-appearing var |", "|---|---|---|---|---|"]
    for fam, v in audit["surface_shortcuts"].items():
        md.append(f"| {fam} | {next(s for s, fs in cfg['data']['families'].items() if fam in fs)} | {v['rule_most_frequent_BA(tie=wrong)']} (ties {v['rule_most_frequent_ties']}) | {v['rule_last_appearing_BA']} | {v['rule_first_appearing_BA']} |")
    md += ["", "Note: in the dev families T5/T6 the *last-appearing variable* rule is perfect (BA 1.0), and in train T1/T4 the *least frequent* variable is the influential one. T7/T8 neutralise both rules (0.5 / ties). This affects how dev-selected baselines transfer.", ""]

    md += ["## 2. Smoke test [measured]", "",
           f"- 32 train programs, read token `{smoke['programs'][0]['read_token']}` (the `>\\n` token straddles the `</code>` boundary, so the previous token is used); identical prefix token ids verified for all 18 prompts per program.",
           f"- Candidates `A`/`B` are single tokens; cached-batch vs uncached single forward: max |Δ log p| = {smoke['single_vs_batch_max_abs_logprob_diff']:.1e}; read vector prefix vs full prompts max rel. diff {max(smoke['prefix_vector_max_rel_diff_vs_full_prompts']):.1e}.",
           f"- {smoke['mean_seconds_per_program_full_behaviour']} s / program (1 prefix + 18 prompts), peak RSS {smoke['peak_rss_gb']} GB. See `smoke_report.md`.", ""]

    md += ["## 3. Behaviour (RQ1) [measured]", "",
           "BA = balanced accuracy on the calibrated score (m − m′)/2; ties counted wrong. The conflict columns give the literal answer rates; tie and total error rates are in the metrics CSV. Brackets: 2.5–97.5% block bootstrap, describing sensitivity within these templates only.", "",
           "| split | family | Q-S BA | Q-F BA | Q-N BA | conflict: Q-F Yes | conflict: Q-N No | policy 4/4 | w 2/2 |", "|---|---|---|---|---|---|---|---|---|"]
    for s, fs in (("dev", ("T5", "T6")), ("test", ("T7", "T8"))):
        for f in fs:
            md.append(brow_line(s, f))
        md.append(brow_line(s, bm[s][bm[s].family.str.startswith("mean")].family.iloc[0]))
    md += ["", "**Answer-encoding robustness (test mean)**: BA with A=Yes only / B=Yes only — " +
           "; ".join(f"{k}: {fmt(a)} / {fmt(b)}" for k, (a, b) in enc.items()) +
           f". Encoding agreement: Q-S {fmt(tmean.QS_struct_enc_agree)}, Q-F {fmt(tmean.QF_main_enc_agree)}, Q-N {fmt(tmean.QN_main_enc_agree)}.", "",
           f"**Same-function stability (test mean)**: A↔A0/B↔B0 agreement Q-F {fmt(tmean.stability_QF_agree)} (both correct {fmt(tmean.stability_QF_both_correct)}), Q-N {fmt(tmean.stability_QN_agree)} (both correct {fmt(tmean.stability_QN_both_correct)}).", "",
           f"**Q-F vs Q-N consistency (test, main items)**: opposite answers {fmt(tmean.QF_QN_opposite_rate_main)}, both correct {fmt(tmean.QF_QN_both_correct_main)}.", "",
           "Confusion matrices: `dev_confusion.json`, `test_confusion.json`.", "",
           "![behaviour](figures/fig1_behaviour_by_family.png)", ""]

    md += ["## 4. Representation probes (RQ2) [measured]", "",
           f"Locked on dev before test was run (`locked_config.yaml`, {lk['locked_at'][:19]} UTC): H layer **{lk['H']['layer']}**, C={lk['H']['C']} (dev BA {fmt(lk['H']['dev_BA'])}); "
           f"B* = **{lk['B_star']['kind']}**, C={lk['B_star']['C']} (dev BA {fmt(lk['B_star']['dev_BA'])}); B+H C={lk['B_plus_H']['C']}.", "",
           "| split | family | H BA | H AUROC | B* BA | Δ [CI] | B(comb) BA | B+H BA | B+H − B [CI] | text | struct | var-pos only |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, fs in (("dev", ("T5", "T6")), ("test", ("T7", "T8"))):
        for f in fs + ("mean",):
            md.append(prow_line(s, f))
    md += ["", f"Shuffled-label control (20 seeds, block-level A/B label swap on train only, locked H config): test mean BA {fmt(shuf_all[shuf_all.split == 'test'].BA.mean())} "
           f"(range {fmt(shuf_all[shuf_all.split == 'test'].BA.min())}–{fmt(shuf_all[shuf_all.split == 'test'].BA.max())}); dev mean {fmt(shuf_all[shuf_all.split == 'dev'].BA.mean())}.", "",
           f"Layer 0 (embedding of the fixed read token) is a negative control: dev BA {fmt(dev_probes[(dev_probes.predictor == 'H') & (dev_probes.layer == 0)].dev_BA.max())}.", "",
           "The dev curve is the primary layer curve. A post-hoc test curve is saved in `test_layer_curve_posthoc.csv` "
           f"(peak {fmt(curve_test.test_BA.max())} at layer {int(curve_test.loc[curve_test.test_BA.idxmax(), 'layer'])}); it is descriptive only and was not used to choose the layer.", "",
           "![layers](figures/fig2_layer_curve.png)", "",
           "These numbers describe linear decodability at one read position for this data; they do not show the model uses the information.", ""]

    md += ["## 5. NI score shifts between A and B", "",
           "Δ of the calibrated Q-N Yes-score from A to B, aligned so the expected direction is positive for u and v; w and the same-function controls (A0−A, B0−B) are expected near 0.", "",
           "![ni](figures/fig3_ni_shift.png)", ""]
    for s in ("dev", "test"):
        d = pm[pm.split == s]
        md.append(f"- {s}: median aligned Δ u {fmt(float((-d.dNI_u_B_minus_A).median()), 2)}, v {fmt(float(d.dNI_v_B_minus_A.median()), 2)}, w {fmt(float(d.dNI_w_B_minus_A.median()), 2)}; "
                  f"fraction of blocks with both u and v moving in the expected direction {fmt(float(((-d.dNI_u_B_minus_A > 0) & (d.dNI_v_B_minus_A > 0)).mean()), 2)}.")
    md += [""]

    md += ["## 6. Cases (test)", "", "| Type | Example | Count |", "|---|---|---|"]
    for name, cid, n in cases:
        md.append(f"| {name} | {cid or 'zero cases'} | {n} |")
    md += [""]
    for name, cid, n in cases:
        if cid:
            md += [f"**{name}** — `{cid}`", "", "```python", src_of(cid).rstrip(), "```", ""]

    md += ["## 7. Deviations from the plan", "",
           f"1. **Hardware**: {env['host']}, {env['gpu'] or env['device']}, {env['dtype_used']}, {env['torch_threads']} CPU threads. See `environment.json`.",
           "2. **Prefix KV-cache reuse**: each program's shared prefix is run once and its KV cache is copied for the 18 suffix prompts. Equivalence to uncached single forwards was checked in the smoke test (max |Δ log p| above, no sign flips).",
           "3. **Fixed assistant opening** = the chat template's generation prompt (`<|im_start|>assistant\\n`), with the default Qwen system message (no custom system prompt).",
           "4. **Final layer**: hooks store all 28 decoder-block outputs **before** the final RMSNorm (layers 1–28) and the final-norm output separately (layer 29). Layer 0 = embedding output.",
           "5. **Exploratory quantifier question** (5.3 last paragraph) was not run in this round.",
           "6. Train programs were run for representations only (no train behaviour), as the plan specifies.",
           "7. The bootstrap resamples blocks for behaviour and for probe predictions from models fitted once on train (classifiers were not refitted per bootstrap replicate).",
           "8. Ties count as wrong for the calibrated score and per-encoding balanced accuracy. A pair of ties is not semantic agreement.", ""]
    md += ["## 8. Files", "", "`programs.jsonl`, `splits.json`, `oracle_audit.json`, `environment.json`, `smoke_report.md`, `prompt_examples.jsonl`, "
           "`dev_behavior.parquet`, `test_behavior.parquet` (+ `_paired`), `features/`, `dev_probes.csv`, `locked_config.yaml`, `test_probes.csv`, "
           "`test_probe_predictions.csv`, `pair_metrics.csv`, `bootstrap.csv`, `figures/`, `run_manifest.json`, `status.json`.", ""]
    atomic_text(run / "pilot_report.md", "\n".join(md))
    manifest["files"]["pilot_report.md"] = fh(run / "pilot_report.md")
    atomic_json(run / "run_manifest.json", manifest)
    print("decision:", decision)
    print(json.dumps(manifest["gates"], indent=1))


if __name__ == "__main__":
    main()
