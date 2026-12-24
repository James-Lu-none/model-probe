"""CPU-only confirmation tests; no network, checkpoint or neural inference."""
import itertools
import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import lsf_confirm as run
import lsf_confirm_data as data
import lsf_confirm_stats as stats


class CharTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\nassistant"

    def __call__(self, text, **kwargs):
        return dict(input_ids=list(map(ord, text)))

    def decode(self, ids):
        return "".join(map(chr, ids))


def logp(q, value):
    pos, neg = {"numeric": "10", "AyesBno": "AB", "ByesAno": "BA"}[q["mapping"]]
    return {pos: -1.0 if value else -4.0, neg: -4.0 if value else -1.0}


class Confirm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = data.generate()
        cls.meta = {r["id"]: r for r in cls.rows}
        cls.plan = list(data.questions(cls.rows, "primary"))

    def fake(self, q, rule):
        row = self.meta[q["program"]]
        if q["task"] != "QF" or q["id"].startswith("plain/"):
            return logp(q, q["gold"])
        if rule == "yes":
            return logp(q, 1)
        if rule == "drift":
            return logp(q, row["M"])
        return logp(q, row[rule] if q["role"] == "t" else q["gold"])

    def panel(self, rule):
        return stats.paired(self.plan, {q["id"]: dict(logp=self.fake(q, rule)) for q in self.plan})

    def gate(self, rule):
        e = stats.edges(stats.frame(self.rows, self.panel(rule)))
        cells, effects = stats.block_effects(e)
        return stats.gate_one(e, effects), cells, effects

    def test_actual_python_oracle(self):
        for row in self.rows:
            ns = {"__builtins__": {}}
            # Execute only the test's locally generated source, independent of the AST interpreter.
            exec(row["source"], ns)
            y = [ns["f"](**dict(zip((row["t"], row["u"], row["z"]), bits))) for bits in data.BITS]
            self.assertEqual(y, row["truth_table"])
            for key, stride in (("F", 4), ("Fu", 2)):
                self.assertEqual(sum(y[i] != y[i ^ stride] for i in range(8)), 4*row[key])

    def test_seed_balance(self):
        self.assertEqual(len(self.meta), 512)
        self.assertEqual([sum(b[k] for b in data.layouts()) for k in data.CONFIG["layout"]],
                         [6, 7, 8, 10, 6, 6, 3])
        self.assertEqual(Counter((r["F"],r["Fu"]) for r in self.rows),
                         {key: 128 for key in itertools.product(range(2), repeat=2)})
        for b in range(16):
            group = [r for r in self.rows if r["block"] == b]
            self.assertEqual(len({tuple(r[k] for k in "RGCET") for r in group}), 32)
            self.assertEqual(sum(r["diagnostic"] for r in group), 16 if b < 8 else 0)

    def test_equivalent_pair_identity(self):
        pairs = data.equivalent(self.rows)
        self.assertEqual(Counter(k for k, _, _ in pairs), {"ET": 256, "RT": 256, "GC": 128})
        for k, a, b in pairs:
            self.assertEqual(a["truth_table"], b["truth_table"])
            self.assertEqual(a[k[0]], 0)
            self.assertEqual({x for x in "RGCET" if a[x] != b[x]}, set(k))
            if k == "RT":
                self.assertNotEqual(a["qu"], b["qu"])
            if k == "GC":
                self.assertEqual(a["M"], a["N"])
        with self.assertRaises(ValueError):
            data.equivalent([dict(self.rows[0], truth_table=[]), *self.rows[1:]])

    def test_prompt_and_caps(self):
        plans = {s: list(data.questions(self.rows, s)) for s in data.CONFIG["counts"]}
        self.assertEqual({s: len(qs) for s, qs in plans.items()}, data.CONFIG["counts"])
        self.assertEqual(len({q["id"] for qs in plans.values() for q in qs}), 6016)
        self.assertEqual(Counter(q["task"] for q in plans["diagnosis"]),
                         {"f": 1024, "h": 256, "V": 256, "W": 256, "M": 128})
        for a, b in zip(self.plan, plans["plain"]):
            self.assertIn("at least one fixed setting", a["message"])
            self.assertIn("With the other inputs fixed", b["message"])
            self.assertEqual(sum(i != j for i, j in zip(a["message"].splitlines(),
                                                         b["message"].splitlines())), 1)
        sample = [run.encode(CharTokenizer(), q) for q in self.plan]
        sample[0]["prompt_ids"].append(0)
        with self.assertRaises(ValueError):
            run.lengths(sample, self.rows)

    def test_M_L_F_signatures(self):
        for name in ("M", "L", "F", "MC"):
            gate, cells, effects = self.gate(name)
            self.assertEqual(gate["path"], name if name in ("M", "L") else None)
            for k in ("M", "L", "F", "MC"):
                self.assertTrue((effects["A_"+k] == int(k == name)).all())
            self.assertEqual(len(cells), 256)

    def test_E_T_p_q_and_MC(self):
        for rule in ("E", "T", "p", "q", "MC"):
            frame = stats.frame(self.rows, self.panel(rule))
            intervals = stats.Intervals()
            with tempfile.TemporaryDirectory() as tmp:
                stats.contrasts(frame, intervals, Path(tmp))
            table = {r["metric"]: r["estimate"] for r in intervals.rows}
            for R in (0, 1):
                name = rule if rule != "p" else "p_between_blocks"
                self.assertAlmostEqual(table[f"factorial/t/R{R}/"+name], 3)
            self.assertIsNone(self.gate(rule)[0]["path"])

    def test_constant_and_common_drift(self):
        for rule in ("yes", "drift"):
            gate, _, effects = self.gate(rule)
            self.assertIsNone(gate["path"])
            self.assertTrue((effects.A_M == 0).all())

    def test_equivalence_direction_and_target_control(self):
        frame = stats.frame(self.rows, self.panel("E"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stats.equivalences(self.rows, frame, stats.Intervals(), root)
            pairs = pd.read_csv(root/"equivalence_pairs.csv")
            self.assertEqual(len(pairs), 1280)
            changed = pairs[(pairs.kind == "ET") & (pairs.role == "t")]
            self.assertEqual(len(changed), 256)
            self.assertTrue((changed.agreement_E == 1).all())
            self.assertTrue((changed.flip == 1).all())
            self.assertEqual(changed.correct_to_wrong.sum(), 128)
            self.assertEqual(changed.wrong_to_correct.sum(), 128)
            self.assertTrue((pairs.loc[pairs.role == "u", "flip"] == 0).all())

    def test_pooled_auc_and_mapping_signs(self):
        frame = stats.frame(self.rows, self.panel("F"))
        self.assertTrue((frame.d1 == frame.d2).all())
        ci = stats.Intervals()
        for score, expected in ((frame.score, 1.), (-frame.score, 0.), (0., .5)):
            ci.auc("test", frame.assign(score=score))
            self.assertEqual(ci.rows[-1]["estimate"], expected)
            self.assertEqual(ci.rows[-1]["draws_valid"], 10000)

    def test_no_single_mapping_rescue(self):
        e = stats.edges(stats.frame(self.rows, self.panel("M")))
        _, effects = stats.block_effects(e)
        for col in ("map1", "map2", "wide"):
            self.assertIsNone(stats.gate_one(e.assign(**{col: 0}), effects)["path"])

    def test_exact_threshold_and_net_gate(self):
        e = stats.edges(stats.frame(self.rows, self.panel("M")))
        _, effects = stats.block_effects(e)
        for n in (12, 13):
            temp = effects.copy()
            temp.loc[(temp.block >= n) & (temp.R == 1), "A_M"] = .2
            test = stats.gate_one(e, temp)["hypotheses"]["M"]
            self.assertEqual(test["passed"], n == 13)
            expected = sum(math.comb(16, i) for i in range(n, 17))/2**16
            self.assertAlmostEqual(test["checks"]["joint_blocks"]["exact_one_sided"], expected)
        altered = self.panel("M")
        for r in altered:
            r.update(score=r["score"]+5, pred=1, correct=r["gold"])
        biased = stats.edges(stats.frame(self.rows, altered))
        self.assertIsNone(stats.gate_one(biased, effects)["path"])

    def test_missing_nonfinite_and_ties(self):
        raw = {q["id"]: dict(logp={"A": -1., "B": -1.}) for q in self.plan}
        self.assertTrue(all(r["pred"] == -1 and r["correct"] == 0 for r in stats.paired(self.plan, raw)))
        raw[self.plan[0]["id"]]["logp"]["A"] = float("nan")
        with self.assertRaises(ValueError):
            stats.paired(self.plan, raw)
        raw.pop(self.plan[0]["id"])
        with self.assertRaises(ValueError):
            stats.paired(self.plan, raw)

    def test_extra_calls_cannot_change_gate(self):
        plan = list(data.questions(self.rows, "diagnosis"))
        raw = {q["id"]: dict(logp=logp(q, q["gold"])) for q in plan}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            def analyze():
                return stats.diagnose(self.rows, self.panel("L"), stats.paired(plan, raw), "L", p)
            first = analyze()
            self.assertTrue(first["passed"])
            for q in plan:
                if q["task"] == "f" and q["cell"] not in data.witness_indices(self.meta[q["program"]]):
                    raw[q["id"]]["logp"] = logp(q, 1-q["gold"])
            self.assertEqual(analyze(), first)
            counts = {r["metric"]: r for r in run.read(p/"counts.json") if r["R"] == "all"}
            self.assertEqual(counts["all8"]["numerator"], 0)
            self.assertIsNone(counts["QF_error_given_all8"]["value"])
            self.assertEqual(counts["exec_micro"]["numerator"], 256)
            for q in plan:
                if q["task"] == "M":
                    raw[q["id"]]["logp"] = logp(q, 1-q["gold"])
            self.assertFalse(analyze()["passed"])

    def test_resume_and_corruption(self):
        plan = self.plan[:4]
        calls = []
        def scorer(q):
            calls.append(q["id"])
            return self.fake(q, "M")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            args = (p, "primary", plan, "frozen")
            run.stage_data(*args, lambda: scorer)
            (p/"primary.sha256").unlink()
            with self.assertRaisesRegex(ValueError, "stage seal"):
                run.stage_data(*args)
            raw = p/"raw/primary/0001.json"
            raw.unlink()
            run.stage_data(*args, lambda: scorer)
            self.assertEqual(calls, [q["id"] for q in plan]+[plan[1]["id"]])
            raw.write_text((p/"raw/primary/0000.json").read_text())
            with self.assertRaises(ValueError):
                run.stage_data(*args)

    def test_offline_reconstruction_and_invalid(self):
        def fake_tokenizer(spec):
            return CharTokenizer(), None, dict(tokenizer_revision=spec.revision)

        for rule in ("F", "M"):
            with tempfile.TemporaryDirectory() as tmp, \
                    patch.object(run, "tokenizer", side_effect=fake_tokenizer), \
                    patch.object(run, "cuda_scorer", return_value=(lambda q: self.fake(q, rule), {})):
                root = Path(tmp)/"run"
                run.execute("freeze", root)
                run.execute("run", root)
                decision = run.read(root/"decision.json")
                self.assertEqual(decision["status"], "GO" if rule == "M" else "NO_GO")
                self.assertEqual((root/"raw/plain").exists(), rule == "M")
                self.assertEqual(sum(decision["counts"].values()), 6016 if rule == "M" else 2048)
                csv = root/"analysis/primary/intervals.csv"
                old = csv.read_bytes()
                csv.unlink()
                run.execute("analyze", root)
                self.assertEqual(run.read(root/"decision.json"), decision)
                self.assertEqual(csv.read_bytes(), old)
                stage = "plain" if rule == "M" else "primary"
                (root/f"raw/{stage}/0000.json").unlink()
                with self.assertRaises(ValueError):
                    run.execute("analyze", root)
                self.assertEqual(run.read(root/"decision.json")["status"], "INVALID")


if __name__ == "__main__":
    unittest.main()
