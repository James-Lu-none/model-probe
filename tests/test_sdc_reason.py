"""CPU-only. No cached tokenizer, GPU, or historical archive required."""
from contextlib import nullcontext, redirect_stdout
from types import SimpleNamespace

import numpy as np
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_lsf_confirm import CharTokenizer, logp
import sdc_reason as run
import sdc_reason_design as design
import sdc_reason_stats as stats
from sdc_reason_backend import readout_prompts, split_response, Backend
from lsf_confirm_io import read, digest, seal


class Tokens(CharTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["role"]+"\n"+m["content"]+"<end>\n" for m in messages)+"assistant\n"

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def work(r):
    return "".join(k.upper()+": "+"".join(str(v[k]) for v in r["table"])+"\n"
                   for k in ("h", "k", "out"))


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.items = design.dataset()
        cls.lookup = {it["pair"][0]["question"]: it["pair"] for it in cls.items}
        cls.oracle = [run.score_item(pair, [logp(q,q["gold"]) for q in pair])
                      for pair in cls.lookup.values()]

    def test_complete_no_b(self):
        self.assertEqual(len(self.items), 3536)
        self.assertEqual(sum(map(len, self.lookup.values())),4720)
        self.assertEqual(set(r["stage"] for r in self.rows.values()), {"A0","A"})
        self.assertEqual(sorted(i for batch in run.batches(self.items) for i in batch), list(range(3536)))
        for batch in run.batches(self.items):
            self.assertEqual(len({self.items[i]["pair"][0]["task"] for i in batch}),1)

    def test_truth_tables_all_queries(self):
        for pair in self.lookup.values():
            q = pair[0]
            if len(pair) == 1:
                continue
            r = self.rows[q["program"]]
            parsed = design.table_result(work(r), r, q)
            self.assertTrue(parsed["exact"])
            self.assertEqual(parsed["indirect"], q["gold"])
        q = next(p[0] for p in self.lookup.values() if p[0]["task"] == "dep")
        r = self.rows[q["program"]]
        for bad in ("", work(r)+"H: 0101", work(r).replace("OUT:", "not:"), work(r).replace("0", "x")):
            self.assertIsNone(design.table_result(bad, r, q))

    def test_free_answer_is_separate(self):
        tok = Tokens()
        for text in ["FINAL: No", "abc\nFINAL: Yes\nFINAL: No", "abc\nFINAL: X",
                     "abc\nFINAL: 0", "abc\nFINAL: No\nother"]:
            self.assertEqual(design.parse(text,False,False)[1],-1)
        self.assertEqual(design.parse("abc\nFINAL: YES",True,False)[1],-1)
        for value in ("Yes","No"):
            ids = design.tokens(tok,"abc\nFINAL: "+value)+[0,0,0]
            r = split_response(tok,ids,[0],128,False)
            self.assertEqual(r["work_ids"],design.tokens(tok,"abc\n"))
            self.assertEqual(r["natural"],int(value=="Yes"))
            self.assertFalse(r["truncated"])
        self.assertTrue(split_response(tok,[47]*8,[0],8,True)["truncated"])
        with self.assertRaises(ValueError):
            split_response(tok,[47]*7,[0],8,True)

    def test_unmarked_answer_never_enters_work(self):
        tok = Tokens()
        text = "Output was computed. **FINAL: Yes**"
        sample = split_response(tok,design.tokens(tok,text)+[0],[0],128,False)
        self.assertEqual(sample["work_ids"],[])
        self.assertEqual(sample["natural"],-1)

    def test_same_work_mapping_and_neutral_length(self):
        tok = Tokens()
        item = next(i for i in self.items if len(i["pair"]) == 2)
        for mode in design.MODES:
            p = design.plan_item(tok,self.rows,item,mode)
            self.assertNotIn("means Yes",p["rendered"])
            prefix = design.tokens(tok,"private estimate\n")
            jobs = readout_prompts(p,prefix,[41,42])
            self.assertEqual(len(jobs),4)
            for i in (0,1):
                self.assertEqual(len(jobs[i][0]),len(jobs[i+2][0]))
                self.assertIn("private estimate",tok.decode(jobs[i][0]))
                self.assertNotIn("private estimate",tok.decode(jobs[i+2][0]))
                self.assertTrue(tok.decode(jobs[i][0]).endswith(p["tails"][i]["rendered"]))
            self.assertNotEqual(jobs[0][0],jobs[1][0])

    def test_finite_panel_and_paired_orientations(self):
        info, panels, _ = stats.capabilities(self.rows,self.oracle)
        self.assertEqual(info["nonconstant_execution"],dict(n=24,total=24,rate=1))
        self.assertEqual(len(panels["witness"]),58)
        summary, directions, equivalents = stats.edits(self.rows,self.oracle)
        self.assertEqual(len(directions),10)
        self.assertEqual(len(equivalents),90)
        for edit in ("c","d"):
            self.assertEqual(summary[edit]["V"],6)
            self.assertEqual(summary[edit]["U"],0)
        drift = [dict(q, score=self.rows[q["program"]].get("c",0)) for q in self.oracle]
        summary, _, _ = stats.edits(self.rows,drift)
        self.assertEqual(summary["c"]["U"],1)
        self.assertEqual(summary["c"]["V"],0)

    def test_bad_probabilities_and_format_failure(self):
        p = next(p for p in self.lookup.values() if len(p) == 2)
        with self.assertRaises(ValueError):
            run.score_item(p,[dict(A=0,B=0)]*2)
        info, _, _ = stats.capabilities(self.rows,self.oracle)
        checks = stats.checks(self.rows,[dict(q,valid=False) for q in self.oracle])
        self.assertFalse(checks["format"]["passed"])
        self.assertEqual(checks["selection"]["rate"],0)
        self.assertEqual(checks["nonconstant_execution"]["rate"],0)

    def test_batched_generation_handles_left_padding_and_early_eos(self):
        backend = Backend.__new__(Backend)
        backend.tok = Tokens()
        backend.tok.pad_token_id = 7
        backend.config = object()
        backend.stops = [0]
        backend.torch = SimpleNamespace(tensor=lambda v, device: np.array(v), inference_mode=nullcontext)

        def generate(input_ids, attention_mask, generation_config, max_new_tokens):
            self.assertIs(generation_config, backend.config)
            self.assertEqual(max_new_tokens, 64)
            self.assertEqual(input_ids.tolist(), [[7,7,1], [2,3,4]])
            self.assertEqual(attention_mask.tolist(), [[0,0,1], [1,1,1]])
            samples = [design.tokens(backend.tok,s)+[0] for s in
                       ("short\nFINAL: 1", "another line\nFINAL: 0")]
            samples[0].extend([7]*(len(samples[1])-len(samples[0])))
            return np.column_stack((input_ids, samples))

        backend.net = SimpleNamespace(generate=generate, device="cpu",
                                      config=SimpleNamespace(max_position_embeddings=128))
        outputs = backend.generate([dict(prompt_ids=ids,budget=64,tails=[{}]) for ids in ([1],[2,3,4])])
        self.assertEqual([r["natural"] for r in outputs],[1,0])
        self.assertTrue(all(r["generated_ids"][-1] == 0 for r in outputs))

    def test_backend_grouping_without_weights(self):
        backend = Backend.__new__(Backend)
        backend.score = lambda net, jobs, n: list(range(len(jobs)))
        backend.net = None
        backend.generate = lambda plans: [dict(work_ids=[1,2])]
        plans = [design.plan_item(Tokens(),self.rows,self.items[0],"R1")]
        sample = backend.collect("R1",plans,[1])[0]
        self.assertEqual(sample["scores"],[0,1])
        self.assertEqual(sample["neutral"],[2,3])

    def test_frozen_resume_and_replay(self):
        tok = Tokens()
        lookup, rows = self.lookup,self.rows
        calls = []
        class CPU:
            hardware = dict(eos=[0],gpu="fake")
            def __init__(self,*args):
                pass
            def collect(self,mode,plans,neutral):
                calls.append((mode,plans[0]["question"]))
                if len(calls) == 2:
                    raise RuntimeError("simulated interruption")
                results = []
                for p in plans:
                    pair = lookup[p["question"]]
                    q = pair[0]
                    yes = q["gold"] if mode == "R2" else 0
                    result = dict(scores=[logp(t,yes) for t in pair])
                    if mode != "P":
                        text = work(rows[q["program"]]) if len(pair)==2 and mode=="R2" else "Calculation.\n"
                        text += "FINAL: "+(str(yes) if len(pair)==1 else ("Yes" if yes else "No"))
                        result.update(split_response(tok,design.tokens(tok,text)+[0],[0],p["budget"],len(pair)==1))
                        result["neutral"] = [logp(t,0) for t in pair]
                    results.append(result)
                return results

        history = {s:{q["id"]:dict(id=q["id"],logp=logp(q,0)) for it in self.items if it["stage"]==s
                      for q in it["pair"]} for s in design.STAGES}
        synthetic = [v for h in history.values() for v in h.values()]
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), \
              patch.object(run,"R0_SEALS",{s:digest(h) for s,h in history.items()}), \
              patch.object(run,"baseline",return_value=synthetic), patch.object(run,"Backend",CPU), \
              patch.object(run,"tokenizer",side_effect=lambda s:(tok,None,dict(
                  tokenizer_revision=s.revision,template="test"))):
            root = Path(td)/"trial"
            seal(Path(td),dict(runtime=dict(template="test")))
            run.execute(root,"freeze",Path(td))
            with self.assertRaisesRegex(RuntimeError,"simulated interruption"):
                run.execute(root,"run")
            self.assertEqual(read(root/"decision.json")["status"],"INVALID")
            run.execute(root,"run")
            self.assertEqual(len(calls),3*442+1)
            self.assertEqual(calls.count(calls[0]),1)
            self.assertEqual(read(root/"decision.json")["status"],"R2_ONLY")
            before = {p:run.sha256(p) for p in [root/"decision.json",root/"SUMMARY.md",
                      *(root/"analysis").iterdir()]}
            with patch.object(run,"Backend",side_effect=AssertionError):
                run.execute(root,"analyze")
            self.assertTrue(all(run.sha256(p)==h for p,h in before.items()))
            bad = root/"raw"/"P"/"0000.json"
            bad.write_text(bad.read_text().replace("-4.0","-8.0"))
            with self.assertRaisesRegex(ValueError,"corrupt checkpoint"):
                run.execute(root,"analyze")
            bad.unlink()
            with self.assertRaisesRegex(ValueError,"missing"):
                run.execute(root,"run")
            self.assertEqual(read(root/"decision.json")["status"],"INVALID")
            (root/"R2.plan.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError,"mutated"):
                run.execute(root,"analyze")

    def test_shards_match_single_run(self):
        """K/N shards plus an unsharded finalizing run give byte-identical outputs."""
        tok = Tokens()
        lookup, rows = self.lookup, self.rows
        calls = []

        class CPU:
            hardware = dict(eos=[0], gpu="fake")

            def __init__(self, *args):
                pass

            def collect(self, mode, plans, neutral):
                calls.append(mode)
                results = []
                for p in plans:
                    pair = lookup[p["question"]]
                    q = pair[0]
                    yes = q["gold"] if mode == "R2" else 0
                    result = dict(scores=[logp(t, yes) for t in pair])
                    if mode != "P":
                        text = work(rows[q["program"]]) if len(pair) == 2 and mode == "R2" else "Calculation.\n"
                        text += "FINAL: "+(str(yes) if len(pair) == 1 else ("Yes" if yes else "No"))
                        result.update(split_response(tok, design.tokens(tok, text)+[0], [0], p["budget"], len(pair) == 1))
                        result["neutral"] = [logp(t, 0) for t in pair]
                    results.append(result)
                return results

        history = {s: {q["id"]: dict(id=q["id"], logp=logp(q, 0)) for it in self.items if it["stage"] == s
                       for q in it["pair"]} for s in design.STAGES}
        synthetic = [v for h in history.values() for v in h.values()]

        def tree(root):
            return {str(p.relative_to(root)): run.sha256(p) for p in sorted(root.rglob("*"))
                    if p.is_file() and not p.name.startswith((".", "shard-"))}

        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), \
                patch.object(run, "R0_SEALS", {s: digest(h) for s, h in history.items()}), \
                patch.object(run, "baseline", return_value=synthetic), patch.object(run, "Backend", CPU), \
                patch.object(run, "tokenizer", side_effect=lambda s: (tok, None, dict(
                    tokenizer_revision=s.revision, template="test"))):
            seal(Path(td), dict(runtime=dict(template="test")))
            single, sharded = Path(td)/"single", Path(td)/"sharded"
            for root in (single, sharded):
                run.execute(root, "freeze", Path(td))
            run.execute(single, "run")
            calls.clear()
            with self.assertRaisesRegex(ValueError, "run only"):
                run.execute(sharded, "analyze", shard=(0, 3))
            for k in range(3):
                run.execute(sharded, "run", shard=(k, 3))
            self.assertEqual(len(calls), 3*442)
            self.assertFalse((sharded/"decision.json").exists())
            self.assertFalse(any((sharded/f"{m}.sha256").exists() for m in ("P", *design.MODES)))
            run.execute(sharded, "run", shard=(1, 3))  # idempotent: nothing left to do
            self.assertEqual(len(calls), 3*442)
            with patch.object(run, "Backend", side_effect=AssertionError):
                run.execute(sharded, "run")
            self.assertEqual(tree(single), tree(sharded))
            # A missing shard is completed by the finalizing run, never silently skipped.
            partial = Path(td)/"partial"
            run.execute(partial, "freeze", Path(td))
            run.execute(partial, "run", shard=(0, 2))
            with self.assertRaisesRegex(ValueError, "missing"):
                run.execute(partial, "analyze")
            run.execute(partial, "run")
            self.assertEqual(tree(single), tree(partial))
