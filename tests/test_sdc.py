"""No network, GPU, real tokenizer or model required."""
from collections import Counter
from contextlib import redirect_stdout
import io
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_lsf_confirm import CharTokenizer, logp
import sdc_data as data
import sdc_stats as stats
import sdc_pilot as run
from lsf_confirm_stats import paired
from lsf_confirm_io import read


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = data.generate()
        cls.meta = {r["id"]: r for r in cls.rows}
        cls.plans = {stage: list(data.questions(cls.rows, stage)) for stage in data.STAGES}

    def simulate(self, stage, rule=lambda q, r: q["gold"], constant_a=False):
        plan = self.plans[stage]
        raw = {q["id"]: dict(logp=logp(q, (q["mapping"] == "AyesBno")
               if constant_a and q["mapping"] != "numeric" else rule(q, self.meta[q["program"]])))
               for q in plan}
        with tempfile.TemporaryDirectory() as tmp:
            info = stats.analyze(stage, self.rows, paired(plan, raw), Path(tmp),
                                 {str(d): stats.fraction([True]) for d in (-1, 0, 1)})
        return info

    def test_a0_exhaustive_derivative_and_equivalence(self):
        for a,b,c,d,op in itertools.product(*([data.BITS]*4), data.OPS):
            zero = c*d if op == "and" else c != d
            one = (a != c)*(b != d) if op == "and" else (a != c) != (b != d)
            self.assertEqual(data.baseline(op,a,b,c,d), one != zero)
            rows = [self.meta[f"a0-{a}{b}{c}{d}-{op}-{v}"] for v in data.VARIANTS]
            for row in rows:
                self.assertEqual(row["table"], rows[0]["table"])
                self.assertEqual(row["witness"]["out_t"], [0] if zero != one else [])
                self.assertEqual(row["witness"]["out_u"], [0])

    def test_non_affine_and_minimal_changes(self):
        masks = data.pool()
        self.assertEqual(len(masks), 56)
        for a in masks:
            self.assertTrue(any(a[i]^a[j]^a[i^j]^a[0] for i in range(8) for j in range(8)))
        self.assertEqual(Counter(data.overlap(a,b) for a in masks for b in masks),
                         {0:56, 1:672, 2:1680, 3:672, 4:56})
        for b, op, c, e in itertools.product(range(12), data.OPS, data.BITS, data.BITS):
            rows = [self.meta[f"b-{b:02}-{j}-{op}-{e}{c}"] for j in range(5)]
            pair = [r for r in rows if r["balanced"]]
            self.assertEqual(len(pair), 2)
            self.assertEqual(sum(x != y for x,y in zip(*(r["right"] for r in pair))), 2)
            self.assertEqual(sorted(len(r["witness"]["out_t"]) for r in pair),
                             [0, 1 if op == "and" else 2])
            for r in rows:
                self.assertEqual(sum(v["out"] for v in r["table"]), 16)
                self.assertEqual(len(r["witness"]["h_t"]), 4)
                self.assertEqual(len(r["witness"]["k_t"]), 4)
            other = self.meta[f"b-{b:02}-2-{op}-{1-e}{c}"]
            self.assertFalse(set(rows[2]["witness"]["out_t"]) & set(other["witness"]["out_t"]))

    def test_panels_and_mapping(self):
        self.assertEqual(sum(s["scores"] for s in data.audit(self.rows).values()), 9584)
        self.assertEqual(self.rows, data.generate())
        for plan in self.plans.values():
            for _, g in itertools.groupby(plan, lambda q:q["question"]):
                group = list(g)
                self.assertEqual(len(set(q["gold"] for q in group)), 1)
                if group[0]["mapping"] != "numeric":
                    self.assertEqual([q["mapping"] for q in group], ["AyesBno", "ByesAno"])
                    self.assertEqual(len({q["message"].rsplit("\n",1)[0] for q in group}), 1)
        for op in data.OPS:
            for task in ("dep", "threshold"):
                qs = [q for q in self.plans["B"] if q["task"] == task
                      and self.meta[q["program"]]["op"] == op]
                if task == "dep":
                    self.assertEqual(sum(q["gold"] for q in qs), .8*len(qs))
                    qs = [q for q in qs if self.meta[q["program"]]["balanced"]]
                self.assertEqual(sum(q["gold"] for q in qs), len(qs)//2)

    def test_a0_baseline_blind(self):
        info = self.simulate("A0", lambda q,r: data.baseline(r["op"],r["a"],r["b"],0,0)
                             if q["task"] == "dep" and q["role"] == "t" else q["gold"])
        self.assertEqual(info["by_operator"]["xor"]["ba"],1)
        self.assertEqual(info["baseline_control"]["-1"]["rate"],0)
        self.assertEqual(info["baseline_control"]["1"]["rate"],0)
        self.assertEqual(info["both_dependencies"]["rate"],1)

    def test_bias_and_ties(self):
        self.assertEqual(self.simulate("A", constant_a=True)["status"],"ANSWER_BIAS")
        for g in (0,1):
            info = self.simulate("B",lambda q,r:g if q["task"] == "dep" else q["gold"])
            self.assertEqual(info["status"],"ANSWER_BIAS")
            self.assertEqual(info["balanced"]["ba"],.5)
            self.assertEqual(info["joint_direction"]["rate"],0)
        self.assertEqual(self.simulate("A",lambda q,r:1)["status"],"ANSWER_BIAS")

    def test_common_edit_drift_and_mask_similarity_shortcuts(self):
        drift = self.simulate("B",lambda q,r:r["e"] if q["task"] == "dep" else q["gold"])
        self.assertEqual(drift["intervals"]["V"]["estimate"],0)
        self.assertEqual(drift["intervals"]["U"]["estimate"],6)
        same = self.simulate("B",lambda q,r: int(0 < r["j"] < 4) if q["task"] == "dep" else q["gold"])
        self.assertEqual(same["balanced"]["ba"],1)
        self.assertEqual(same["endpoints"]["ba"],.5)
        self.assertNotEqual(same["status"],"POSITIVE_COMPOSITION")

    def test_execution_and_target_failure(self):
        for stage in ("A","B"):
            info = self.simulate(stage,lambda q,r:q["gold"] ^ int(q["task"] == "local"))
            self.assertEqual(info["both_paths"]["rate"],0)
            self.assertEqual(info["status"],"LOCAL_EXECUTION_FAILURE")
        info = self.simulate("A",lambda q,r: int(bool(r["witness"]["out_t"]))
                             if q["task"] == "dep" else q["gold"])
        self.assertEqual(info["targets"]["rate"],0)
        self.assertEqual(info["status"],"CAPABILITY_FAILURE")

    def test_inversion_and_insufficient_support(self):
        inv = self.simulate("B", lambda q,r: q["gold"] ^ int(q["task"] in ("dep","placebo")))
        self.assertEqual(inv["status"], "INCONCLUSIVE")
        def sparse(q, r):
            if q["task"] in ("dep", "placebo"):
                return r["e"]
            return q["gold"] ^ int(q["task"] == "exec" and q["cell"] == 0)
        info = self.simulate("B", sparse)
        self.assertEqual(info["supported"]["direct"]["total"], 0)
        self.assertEqual(info["status"], "INCONCLUSIVE")

    def test_witness_count_does_not_identify_witness(self):
        def first_n(q, r):
            if q["task"] == "witness":
                return int(q["cell"] < len(r["witness"]["out_t"]))
            return q["gold"]
        info = self.simulate("B", first_n)
        self.assertEqual(info["balanced"]["ba"], 1)
        self.assertEqual(info["witness_identity_pairs"]["xor"]["changed"]["rate"], 0)
        self.assertEqual(info["status"], "INCONCLUSIVE")

    def test_composition_failure_needs_specific_rescue(self):
        for affected, expected in [(("dep","placebo"), "COMPOSITION_GAP"),
                                   (("dep",), "INCONCLUSIVE")]:
            info = self.simulate("B", lambda q,r: r["e"] if q["task"] in affected else q["gold"])
            self.assertEqual(info["status"],expected)
            self.assertEqual(info["supported"]["direct"],dict(n=16,total=32,rate=.5))
            self.assertEqual(info["gains"]["paths_vs_direct"]["low"],.5)


class Replay(unittest.TestCase):
    def trial(self, bias):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)/"test"
        def fake(q):
            return logp(q, 1 if bias else q["gold"])
        with patch.object(run,"tokenizer", side_effect=lambda s: (CharTokenizer(),None,
                          dict(tokenizer_revision=s.revision))), patch.object(
                run,"cuda_scorer", return_value=(fake,dict(mock=True))), redirect_stdout(io.StringIO()):
            run.execute(root,"freeze")
            run.execute(root,"run")
        return root

    def test_full_oracle_replay_and_corruption(self):
        root = self.trial(False)
        decision = read(root/"decision.json")
        self.assertEqual(decision["status"],"POSITIVE_COMPOSITION")
        self.assertEqual(decision["counts"], data.COUNTS)
        self.assertEqual(decision["stages"]["B"]["four_exact"]["rate"],1)
        self.assertEqual(decision["stages"]["A0"]["by_operator"]["and"]["positive"]["total"],30)
        before = {p:run.sha256(p) for p in (root/"analysis").rglob("*") if p.is_file()}
        with patch.object(run,"cuda_scorer", side_effect=AssertionError), redirect_stdout(io.StringIO()):
            run.execute(root,"analyze")
            run.execute(root,"run")
        self.assertEqual(read(root/"decision.json"),decision)
        self.assertTrue(all(run.sha256(p) == h for p,h in before.items()))
        path = root/"raw"/"A0"/"0000.json"
        path.write_text(path.read_text().replace("-4.0","-8.0"))
        with self.assertRaisesRegex(ValueError,"corrupt"):
            run.execute(root,"analyze")
        self.assertEqual(read(root/"decision.json")["status"],"INVALID")
        path.unlink()
        with self.assertRaisesRegex(ValueError,"missing IDs"):
            run.execute(root,"run")
        self.assertEqual(read(root/"decision.json")["status"],"INVALID")

    def test_stop_and_reject_excess(self):
        root = self.trial(True)
        self.assertEqual(read(root/"decision.json")["status"],"ANSWER_BIAS")
        self.assertFalse((root/"raw"/"B").exists())
        (root/"raw"/"B").mkdir()
        with self.assertRaisesRegex(ValueError,"after failed gate"), redirect_stdout(io.StringIO()):
            run.execute(root,"analyze")
        self.assertEqual(read(root/"decision.json")["status"],"INVALID")
        (root/"A.plan.jsonl").write_text("[]")
        with self.assertRaisesRegex(ValueError,"mutated"):
            run.execute(root,"analyze")
