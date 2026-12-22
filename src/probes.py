"""Stage 3/4 probes (Section 6.2, 6.3).

dev mode:  fit on train, sweep layers and C on dev, choose B*, lock config.
test mode: refit locked configs on train, evaluate dev+test, shuffled-label control, bootstrap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import features as FE  # noqa: E402
from programs import INPUTS  # noqa: E402
from runlog import RunLog  # noqa: E402
from experiment import atomic_text, check_data, code_hashes, load_config, lock_inputs, require_smoke, require_test_lock, run_identity  # noqa: E402

CONV_LOG = []


def file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def load(run):
    rows = [json.loads(l) for l in open(run / "programs.jsonl")]
    main = [r for r in rows if r["variant"] in ("A", "B")]
    return main


def items_for(main, split, i):
    """A/B programs of `split` where input i plays u or v; label F_i."""
    name = INPUTS[i]
    return [(k, r) for k, r in enumerate(main) if r["split"] == split and r["slot_map"]["w"] != name]


def ba(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return 0.5 * ((p[y == 1] == 1).mean() + (p[y == 0] == 0).mean())


def fit_lr(X, y, C, seed=42):
    for it in (5000, 50000):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = LogisticRegression(C=C, max_iter=it, random_state=seed)
            clf.fit(X, y)
        if not any(issubclass(x.category, ConvergenceWarning) for x in w):
            return clf
        CONV_LOG.append({"C": C, "max_iter": it, "converged": False})
    return clf


class FeatureBank:
    """Builds every predictor's design matrix with transforms fit on train only."""

    def __init__(self, run, main, splits):
        self.main = main
        self.src = [r["source"] for r in main]
        self.split = np.array([r["split"] for r in main])
        self.struct, self.varpos = FE.build(main)
        tr = self.split == "train"
        self.tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False).fit([s for s, t in zip(self.src, tr) if t])
        self.T = self.tfidf.transform(self.src)
        self.S = StandardScaler().fit(self.struct[tr]).transform(self.struct)
        self.V = StandardScaler().fit(self.varpos[tr]).transform(self.varpos)
        self.B = sp.hstack([self.T, sp.csr_matrix(self.S)]).tocsr()
        pos = {r["program_id"]: k for k, r in enumerate(main)}
        self.available = []
        H = None
        for s in splits:
            f = run / "features" / f"hidden_{s}.npy"
            arr = np.load(f)
            ids = json.loads((run / "features" / f"hidden_{s}_ids.json").read_text())
            expected = {r["program_id"] for r in main if r["split"] == s}
            if arr.ndim != 3 or len(arr) != len(ids) or len(ids) != len(expected) or set(ids) != expected or not np.isfinite(arr).all():
                raise ValueError(f"Invalid feature array or ID manifest: {s}")
            if H is None:
                H = np.full((len(main),) + arr.shape[1:], np.nan, dtype=np.float32)
            for k, pid in enumerate(ids):
                H[pos[pid]] = arr[k]
            self.available.append(s)
        self.Hraw = H
        self._hcache = {}

    def H(self, layer):
        if layer not in self._hcache:
            X = np.asarray(self.Hraw[:, layer, :], dtype=np.float64)
            tr = self.split == "train"
            self._hcache = {layer: StandardScaler().fit(X[tr]).transform(X)}
        return self._hcache[layer]

    def matrix(self, kind, layer=None):
        if kind == "text":
            return self.T
        if kind == "struct":
            return self.S
        if kind == "varpos":
            return self.V
        if kind == "combined":
            return self.B
        if kind == "H":
            return self.H(layer)
        if kind == "B+H":
            return sp.hstack([self.B, sp.csr_matrix(self.H(layer))]).tocsr()
        raise KeyError(kind)


def fit_eval(bank, X, C, eval_splits, label_flip=None, seed=42):
    """Per input position: fit on train, predict on eval splits. Returns item-level frame."""
    out = []
    for i in range(3):
        tr = items_for(bank.main, "train", i)
        idx = [k for k, _ in tr]
        y = np.array([int(r["F"][i]) for _, r in tr])
        if label_flip is not None:
            flip = np.array([label_flip[r["block_id"]] for _, r in tr])
            y = np.where(flip, 1 - y, y)
        clf = fit_lr(X[idx], y, C, seed)
        for s in eval_splits:
            ev = items_for(bank.main, s, i)
            ei = [k for k, _ in ev]
            Xe = X[ei]
            if not sp.issparse(Xe):
                assert not np.isnan(Xe).any(), f"missing hidden states for split {s}"
            sc = clf.decision_function(Xe)
            for (k, r), d in zip(ev, sc):
                out.append(dict(program_id=r["program_id"], block_id=r["block_id"], family=r["family"], split=s,
                                variant=r["variant"], input=INPUTS[i],
                                slot=[a for a, b in r["slot_map"].items() if b == INPUTS[i]][0],
                                gold=int(r["F"][i]), score=float(d), pred=int(d > 0)))
    return pd.DataFrame(out)


def summarize(df):
    """BA per (family, input), family mean over inputs, overall equal-weight mean over families."""
    res = {}
    for fam, g in df.groupby("family"):
        per_in = {inp: ba(gg.gold, gg.pred) for inp, gg in g.groupby("input")}
        auc = {inp: roc_auc_score(gg.gold, gg.score) for inp, gg in g.groupby("input")}
        res[fam] = {"BA": float(np.mean(list(per_in.values()))), "AUROC": float(np.mean(list(auc.values()))),
                    **{f"BA_{k}": float(v) for k, v in per_in.items()}}
    res["mean"] = {"BA": float(np.mean([v["BA"] for v in res.values()])),
                   "AUROC": float(np.mean([v["AUROC"] for k, v in res.items() if k != "mean"]))}
    return res


def dev_mode(run, log):
    if (run / "locked_config.yaml").exists():
        raise ValueError("Dev selection is already locked; use a new run to change it")
    cs = load_config(run)["probe"]["C_grid"]
    main = load(run)
    bank = FeatureBank(run, main, ("train", "dev"))
    n_layers = bank.Hraw.shape[1]
    rows = []
    with log.step("3_dev_probes", inputs={"programs.jsonl": file_hash(run / "programs.jsonl"),
                                          "hidden_train.npy": file_hash(run / "features" / "hidden_train.npy"),
                                          "hidden_dev.npy": file_hash(run / "features" / "hidden_dev.npy")}):
        for kind in ("text", "struct", "varpos", "combined"):
            for C in cs:
                s = summarize(fit_eval(bank, bank.matrix(kind), C, ["dev"]))
                rows.append(dict(predictor=kind, layer=None, C=C, dev_BA=s["mean"]["BA"], dev_AUROC=s["mean"]["AUROC"],
                                 **{f"BA_{f}": s[f]["BA"] for f in ("T5", "T6")}))
        for L in range(n_layers):
            X = bank.matrix("H", L)
            for C in cs:
                s = summarize(fit_eval(bank, X, C, ["dev"]))
                rows.append(dict(predictor="H", layer=L, C=C, dev_BA=s["mean"]["BA"], dev_AUROC=s["mean"]["AUROC"],
                                 **{f"BA_{f}": s[f]["BA"] for f in ("T5", "T6")}))
            print("layer", L, max(r["dev_BA"] for r in rows if r["layer"] == L), flush=True)
        df = pd.DataFrame(rows)
        # constant / path rules
        dev_items = pd.concat([pd.DataFrame([dict(gold=int(r["F"][i]), family=r["family"]) for _, r in items_for(main, "dev", i)]) for i in range(3)])
        # every main item has S_i = 1, so "output S_i" and "always influence" both predict 1
        rules = {"always_influence": float(ba(dev_items.gold, np.ones(len(dev_items)))), "output_S_i": float(ba(dev_items.gold, np.ones(len(dev_items))))}
        # selection: H shares layer and C; ties -> shallower layer, then smaller C
        h = df[df.predictor == "H"].copy()
        h["key"] = list(zip(-h.dev_BA.round(10), h.layer, h.C))
        best_h = h.sort_values("key").iloc[0]
        base = df[df.predictor.isin(["text", "struct", "combined"])].copy()
        base["key"] = list(zip(-base.dev_BA.round(10), base.C))
        best_b = base.sort_values("key").iloc[0]
        bh = []
        for C in cs:
            s = summarize(fit_eval(bank, bank.matrix("B+H", int(best_h.layer)), C, ["dev"]))
            bh.append(dict(predictor="B+H", layer=int(best_h.layer), C=C, dev_BA=s["mean"]["BA"], dev_AUROC=s["mean"]["AUROC"],
                           **{f"BA_{f}": s[f]["BA"] for f in ("T5", "T6")}))
        df = pd.concat([df, pd.DataFrame(bh)], ignore_index=True)
        best_bh = sorted(bh, key=lambda r: (-round(r["dev_BA"], 10), r["C"]))[0]
        comb = df[(df.predictor == "combined")].sort_values("dev_BA", ascending=False).iloc[0]
        df.drop(columns=["key"], errors="ignore").to_csv(run / "dev_probes.csv", index=False)
        locked = {
            "locked_at": datetime.now(timezone.utc).isoformat(),
            "selection_metric": "dev BA, equal weight over inputs x,y,z and families T5,T6",
            "H": {"layer": int(best_h.layer), "C": float(best_h.C), "dev_BA": float(best_h.dev_BA)},
            "B_star": {"kind": str(best_b.predictor), "C": float(best_b.C), "dev_BA": float(best_b.dev_BA)},
            "B_combined_for_BplusH": {"C": float(comb.C), "dev_BA": float(comb.dev_BA)},
            "B_plus_H": {"layer": int(best_h.layer), "C": float(best_bh["C"]), "dev_BA": float(best_bh["dev_BA"])},
            "rules_dev_BA": rules,
            "layer_index_note": "0=embedding output at read token; 1..28=decoder block outputs (pre final norm); 29=final_norm output",
            "hashes": lock_inputs(run), "code_sha256": code_hashes(),
            "convergence_retries": CONV_LOG,
        }
        atomic_text(run / "locked_config.yaml", yaml.safe_dump(locked, sort_keys=False))
        print(yaml.safe_dump(locked, sort_keys=False))


def boot_idx(blocks_by_fam, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    return {fam: [rng.choice(bl, size=len(bl), replace=True) for _ in range(n)] for fam, bl in blocks_by_fam.items()}


def test_mode(run, log):
    lk = require_test_lock(run)
    cfg = load_config(run)["probe"]
    main = load(run)
    bank = FeatureBank(run, main, ("train", "dev", "test"))
    with log.step("4_test_probes", inputs={"locked_config.yaml": file_hash(run / "locked_config.yaml")}):
        L = lk["H"]["layer"]
        preds = {
            "H": fit_eval(bank, bank.matrix("H", L), lk["H"]["C"], ["dev", "test"]),
            "B_star": fit_eval(bank, bank.matrix(lk["B_star"]["kind"]), lk["B_star"]["C"], ["dev", "test"]),
            "B_combined": fit_eval(bank, bank.matrix("combined"), lk["B_combined_for_BplusH"]["C"], ["dev", "test"]),
            "B+H": fit_eval(bank, bank.matrix("B+H", L), lk["B_plus_H"]["C"], ["dev", "test"]),
        }
        for kind in ("text", "struct", "varpos", "combined"):
            bestC = pd.read_csv(run / "dev_probes.csv").query("predictor == @kind").sort_values(["dev_BA", "C"], ascending=[False, True]).iloc[0].C
            preds[f"baseline_{kind}"] = fit_eval(bank, bank.matrix(kind), float(bestC), ["dev", "test"])
        allp = pd.concat([d.assign(predictor=k) for k, d in preds.items()])
        allp.to_csv(run / "test_probe_predictions.csv", index=False)
        out = []
        for k, d in preds.items():
            for s in ("dev", "test"):
                sm = summarize(d[d.split == s])
                for fam, v in sm.items():
                    out.append(dict(predictor=k, split=s, family=fam, **v))
        # shuffled labels: 20 seeds, block-level A/B label swap on train only
        train_blocks = sorted({r["block_id"] for r in main if r["split"] == "train"})
        for sd in range(cfg["shuffled_label_seeds"]):
            rng = np.random.default_rng(1000 + sd)
            flip = dict(zip(train_blocks, rng.integers(0, 2, len(train_blocks)).astype(bool)))
            d = fit_eval(bank, bank.matrix("H", L), lk["H"]["C"], ["dev", "test"], label_flip=flip)
            for s in ("dev", "test"):
                sm = summarize(d[d.split == s])
                for fam, v in sm.items():
                    out.append(dict(predictor=f"H_shuffled_seed{sd}", split=s, family=fam, **v))
        res = pd.DataFrame(out)
        res.to_csv(run / "test_probes.csv", index=False)
        # post-hoc test layer curve (descriptive only)
        curve = []
        for LL in range(bank.Hraw.shape[1]):
            sm = summarize(fit_eval(bank, bank.matrix("H", LL), lk["H"]["C"], ["test"]))
            curve.append(dict(layer=LL, test_BA=sm["mean"]["BA"], T7=sm["T7"]["BA"], T8=sm["T8"]["BA"], post_hoc=True))
        pd.DataFrame(curve).to_csv(run / "test_layer_curve_posthoc.csv", index=False)
        # bootstrap: per family, resample 36 blocks, same indices for all predictors
        rows_b = []
        for s, fams in (("test", ("T7", "T8")), ("dev", ("T5", "T6"))):
            bl = {f: sorted({r["block_id"] for r in main if r["family"] == f}) for f in fams}
            idx = boot_idx(bl, n=cfg["bootstrap"]["reps"], seed=cfg["bootstrap"]["seed"])
            for f in fams:
                blocks = bl[f]
                bpos = {b: k for k, b in enumerate(blocks)}
                samp = np.array([[bpos[b] for b in smp] for smp in idx[f]])  # (n_rep, n_blocks)
                vals = {}
                for k in ("H", "B_star", "B+H", "B_combined"):
                    d = preds[k]
                    d = d[(d.split == s) & (d.family == f)]
                    cnt = np.zeros((len(blocks), 3, 4))  # block x input x (tp,pos,tn,neg)
                    for (b, inp), g in d.groupby(["block_id", "input"]):
                        cnt[bpos[b], INPUTS.index(inp)] = [((g.gold == 1) & (g.pred == 1)).sum(), (g.gold == 1).sum(),
                                                           ((g.gold == 0) & (g.pred == 0)).sum(), (g.gold == 0).sum()]
                    S = cnt[samp].sum(axis=1)  # rep x input x 4
                    with np.errstate(invalid="ignore", divide="ignore"):
                        bai = 0.5 * (S[..., 0] / S[..., 1] + S[..., 2] / S[..., 3])
                    vals[k] = np.nanmean(bai, axis=1)
                rows_b.append(pd.DataFrame(dict(split=s, family=f, rep=np.arange(len(samp)), BA_H=vals["H"], BA_Bstar=vals["B_star"],
                                                delta=vals["H"] - vals["B_star"], BA_BH=vals["B+H"], BA_Bcomb=vals["B_combined"],
                                                delta_BH_B=vals["B+H"] - vals["B_combined"])))
        bdf = pd.concat(rows_b, ignore_index=True)
        bdf.to_parquet(run / "bootstrap_probe_reps.parquet")
        print(res[~res.predictor.str.startswith("H_shuffled")].to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mode", choices=["dev", "test"], required=True)
    a = ap.parse_args()
    run = Path(a.run)
    check_data(run)
    require_smoke(run, run_identity(run))
    log = RunLog(run)
    (dev_mode if a.mode == "dev" else test_mode)(run, log)


if __name__ == "__main__":
    main()
