"""CPU-only checks of legacy preservation, offsets and supplementary replay."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from test_sdc_reason import Tokens, work, logp
from lsf_confirm_io import digest, read, seal
from experiment import sha256
import sdc_reason as old
import sdc_reason_design as design
from sdc_reason_backend import split_response
import sdc_recover as run
import sdc_recover_score as supplement
from sdc_recover_parse import answer, parse_table


class EndToEnd(unittest.TestCase):
    def test_legacy_read_only_resume_replay(self):
        tok = Tokens()
        rows, items = design.dataset()
        pairs = {it["pair"][0]["question"]: it["pair"] for it in items}
        old_id = old.identity()
        old_id["commit"] = run.PREVIOUS
        old_id["sources"] = {k:v for k,v in old_id["sources"].items() if "sdc_recover" not in k}
        history = {s:{q["id"]:dict(id=q["id"],logp=logp(q,0)) for it in items if it["stage"]==s
                      for q in it["pair"]} for s in design.STAGES}
        synthetic = [v for h in history.values() for v in h.values()]
        calls = []

        class Legacy:
            hardware = dict(eos=[0],gpu="cpu")

            def __init__(self,*args):
                pass

            def collect(self,mode,plans,neutral):
                results = []
                for p in plans:
                    pair = pairs[p["question"]]
                    q = pair[0]
                    result = dict(scores=[logp(t,q["gold"]) for t in pair])
                    if mode != "P":
                        text = work(rows[q["program"]]) if len(pair)==2 and mode=="R2" else "Work.\n"
                        label = str(q["gold"]) if len(pair)==1 else ("Yes" if q["gold"] else "No")
                        if mode == "R1":
                            text += "No final statement here."
                        elif q["task"] == "dep":
                            text += "**Final Answer: "+label+".**"
                        else:
                            text += "FINAL: "+label
                        result.update(split_response(tok,design.tokens(tok,text)+[0],[0],p["budget"],len(pair)==1))
                        result["neutral"] = [logp(t,0) for t in pair]
                    results.append(result)
                return results

        class Recovery:
            hardware = Legacy.hardware
            net = None

            def __init__(self,*args):
                pass

            def score(self, net, prompts, n):
                calls.append("repair")
                return [dict(A=-1.,B=-3.) for _ in prompts]

        def position(engine, prefix, candidates):
            calls.append("position")
            if calls.count("position") == 10:
                raise RuntimeError("interrupt")
            return [[dict(token=t, logit=i, logp=-3.+i, argmax=candidates[1][0]) for t in seq]
                    for i,seq in enumerate(candidates)]

        def fake_tok(spec):
            return tok, None, dict(tokenizer_revision=spec.revision,template="test")

        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), \
                patch.object(old,"R0_SEALS",{s:digest(h) for s,h in history.items()}), \
                patch.object(old,"baseline",return_value=synthetic), patch.object(old,"Backend",Legacy), \
                patch.object(old,"tokenizer",side_effect=fake_tok), patch.object(run,"tokenizer",side_effect=fake_tok), \
                patch.object(run,"Backend",Recovery), patch.object(supplement,"position_logits",side_effect=position):
            first, root = Path(td)/"v1", Path(td)/"v2"
            seal(Path(td),dict(runtime=dict(template="test")))
            with patch.object(old,"identity",return_value=old_id):
                old.execute(first,"freeze",Path(td))
                old.execute(first,"run")
            before = {p:sha256(p) for p in first.rglob("*") if p.is_file()}
            run.execute(root,"freeze",first)
            self.assertEqual(read(root/"manifest.json")["counts"]["R2"]["readout_scores"],896)
            self.assertEqual(read(root/"parsing"/"R2.json")["table_exact_all"]["n"],1184)
            self.assertEqual(read(root/"parsing"/"R2.json")["natural_all"]["n"],3536)
            self.assertEqual(read(root/"parsing"/"R1.json")["reasoning_available"]["n"],0)
            with self.assertRaisesRegex(RuntimeError,"interrupt"):
                run.execute(root,"run")
            self.assertEqual(read(root/"decision.json")["status"],"INVALID")
            run.execute(root,"run")
            decision = read(root/"decision.json")
            self.assertEqual(decision["strict"],read(first/"decision.json"))
            self.assertEqual(decision["status"],decision["strict"]["status"])
            self.assertEqual(decision["secondary"]["R1"]["reasoning_available"]["n"],0)
            self.assertEqual(decision["secondary"]["R2"]["position_coverage"]["n"],3536)
            self.assertEqual(decision["secondary"]["R2"]["table_parseable"]["n"],1184)
            self.assertEqual(calls.count("position"),3538)
            self.assertEqual(calls.count("repair"),450)
            self.assertTrue(all(sha256(p)==h for p,h in before.items()))
            output = {p:sha256(p) for p in [root/"decision.json",root/"SUMMARY.md",*(root/"analysis").iterdir(),*(root/"parsing").iterdir()]}
            with patch.object(run,"Backend",side_effect=AssertionError), patch.object(run,"tokenizer",side_effect=AssertionError):
                run.execute(root,"analyze")
                self.assertTrue(all(sha256(p)==h for p,h in output.items()))
            bad = root/"raw"/"R1"/"0000.json"
            bad.write_text(bad.read_text().replace('"batch": 0','"batch": 1'))
            with self.assertRaisesRegex(ValueError,"corrupt supplemental"):
                run.execute(root,"analyze")
            self.assertEqual(read(root/"decision.json")["status"],"INVALID")
            bad.unlink()
            with self.assertRaisesRegex(ValueError,"missing checkpoint"):
                run.execute(root,"run")
            (root/"source"/"R1.sha256").write_text("bad")
            with self.assertRaisesRegex(ValueError,"source seal changed"):
                run.execute(root,"analyze")


class Parsing(unittest.TestCase):
    def test_strict_and_relaxed(self):
        for last in ("FINAL: Yes", "Final: yes", "FINAL: Yes.", "**FINAL: Yes**",
                     "FINAL: **Yes**", "Final Answer: Yes", "The answer is Yes.",
                     "Therefore, the answer is Yes.", "Answer: `Yes`", "**Final Answer**: YES!"):
            text = "Computation.\n"+last
            result = answer(text,False,False)
            self.assertEqual(result["natural"],1,last)
            self.assertEqual(text[:result["boundary"]],"Computation.\n")
            self.assertEqual(text[result["answer_start"]:result["answer_end"]].lower(),"yes")
            self.assertEqual(result["status"], "STRICT" if last in ("FINAL: Yes","Final: yes") else "RELAXED")
        self.assertEqual(answer("work\nFINAL: **0**",False,True)["natural"],0)
        self.assertEqual(answer("work\nThe answer is NO.",False,False)["natural"],0)

    def test_clause_punctuation_and_valueless_heads(self):
        # Mid-work conclusions followed by punctuation are answers; the work stops there.
        text = "Compute.\nSo the answer is yes, because x matters.\nFINAL: Yes"
        r = answer(text,False,False)
        self.assertEqual((r["natural"], r["status"]), (1, "RELAXED"))
        self.assertEqual(text[:r["boundary"]], "Compute.\n")
        self.assertEqual(text[r["answer_start"]:r["answer_end"]], "Yes")
        for last in ('FINAL: "Yes"', "FINAL: (Yes)", '**Answer:** "Yes".', "FINAL: 'yes'"):
            self.assertEqual(answer("work\n"+last,False,False)["natural"],1,last)
        self.assertEqual(answer("work\nThe answer is 1, so\nFINAL: 1",False,True)["natural"],1)
        # Heads without a value stay in the work and do not invalidate the answer.
        text = "The final answer is determined by w.\nwork\nFINAL: No"
        r = answer(text,False,False)
        self.assertEqual(r["natural"],0)
        self.assertEqual(text[:r["boundary"]], "The final answer is determined by w.\nwork\n")
        r = answer("The answer is: it depends.\nFINAL:",False,False)
        self.assertEqual(r["reason"],"empty_answer")
        self.assertTrue(r["reasoning_available"])
        # Still unresolved: conflicts, non-terminal last answers, illegal values.
        for text in ("work\nthe answer is yes, but\nFINAL: No", "work\nFINAL: Yes, because",
                     "work\nAnswer: it depends", "work\nFINAL: Yes\nThe answer is: see above",
                     "work\nThe answer is 1,\nFINAL: Yes"):
            self.assertEqual(answer(text,False,False)["natural"],-1,text)

    def test_unresolved(self):
        for text in ("work\nmight be Yes", "work\nFinal: 1", "work\nAnswer: yes or no",
                     "work\nFinal: yes\nAnswer: No", "work\nFinal: Yes\nbut actually No",
                     "work\n**FINAL: Yes.**\nFINAL: No", "work\nFINAL: Yes, No"):
            r = answer(text,False,False)
            self.assertEqual(r["natural"],-1,text)
            self.assertFalse(r["reasoning_available"],text)
        self.assertEqual(answer("work\nFinal: Yes",True,False)["reason"],"truncated")
        self.assertFalse(answer("FINAL: No",False,False)["reasoning_available"])
        self.assertTrue(answer("FINAL: No",False,False)["answer_parseable"])
        r = answer("work\nFINAL:",False,False)
        self.assertTrue(r["reasoning_available"])
        self.assertFalse(r["answer_parseable"])

    def test_tables(self):
        canonical = "H: 0011\nK: 0101\nOUT: 0110"
        for text in (canonical, "H: 0 0 1 1\nK: 0 1 0 1\nOUT: 0 1 1 0",
                     "**h** = [0, 0, 1, 1]\nk = (0,1,0,1)\noutput = `0110`",
                     "|h|0011|\n|k|0101|\n|out|0110|"):
            self.assertEqual(parse_table(text,"x","y",1),canonical)
        for text in (canonical+"\nh=1111", canonical.replace("0110","011"), canonical.replace("0101","2101"),
                     canonical.replace("0011","[0, 0, 1, 1)"), canonical.replace("OUT","z")):
            self.assertIsNone(parse_table(text,"x","y",1))

    def test_keyed_markdown(self):
        text = ("| y | x | k | h | out |\n|---|---|---|---|---|\n"
                "|1|1|1|1|0|\n|0|0|0|0|0|\n|1|0|1|0|1|\n|0|1|0|1|1|")
        self.assertEqual(parse_table(text,"x","y",1),"H: 0011\nK: 0101\nOUT: 0110")
        for bad in (text.replace("|1|1|1|1|0|","|0|0|1|1|0|"), text.rsplit("\n",1)[0],
                    text.replace(" x "," y "), text.replace("1|1|0|","1|1|2|"),text+"\n"+text):
            self.assertIsNone(parse_table(bad,"x","y",1))
        rows, items = design.dataset()
        q = next(i["pair"][0] for i in items if i["pair"][0]["task"] == "witness")
        r = rows[q["program"]]
        header = "|w|"+r["t"]+"|"+r["u"]+"|h|k|out|\n"
        grid = "\n".join("|"+"|".join(str(v[k]) for k in ("w","x","y","h","k","out"))+"|"
                         for v in reversed(r["table"]))
        self.assertEqual(parse_table(header+grid,r["t"],r["u"],4),work(r).strip())

    def test_table_independent_from_final(self):
        rows, items = design.dataset()
        pair = items[0]["pair"]
        r = rows[pair[0]["program"]]
        text = work(r)+"unfinished"
        sample = dict(text=text,generated_ids=design.tokens(Tokens(),text),truncated=True,work_ids=[])
        job = supplement.prepare(Tokens(),"R2",r,pair,sample)
        self.assertTrue(job["table_parseable"])
        self.assertFalse(job["answer_parseable"])
        self.assertFalse(job["repair"])
        self.assertEqual(job["position"]["skip"],"unparsed")

    def test_polarity_and_witness_from_wrong_table(self):
        rows, items = design.dataset()
        for it in items:
            pair = it["pair"]
            if len(pair) == 1:
                continue
            q = pair[0]
            r = rows[q["program"]]
            vector = parse_table(work(r),r["t"],r["u"],r["size"])
            self.assertEqual(design.table_result(vector,r,q)["indirect"],q["gold"])
            zeros = "\n".join(k+": "+"0"*len(r["table"]) for k in ("H","K","OUT"))
            self.assertEqual(design.table_result(zeros,r,q)["indirect"],int(q["task"]=="negative"))


class Scoring(unittest.TestCase):
    def test_original_prefix_and_space_token(self):
        class Space(Tokens):
            def decode(self,ids,**kwargs):
                return "".join({301:" Yes",302:" No"}.get(i,chr(i)) for i in ids)
            def __call__(self,text,**kwargs):
                if text in (" Yes"," No"):
                    return dict(input_ids=[301 if text==" Yes" else 302])
                return super().__call__(text,**kwargs)
        tok = Space()
        start = "計算\nFINAL:"
        ids = design.tokens(tok,start)+[301,46]
        text = tok.decode(ids)
        pos = supplement.position(tok,ids,text,answer(text,False,False))
        self.assertEqual(pos["candidates"],[[302],[301]])
        self.assertEqual(pos["index"],len(start))
        job = dict(position=pos,repair=False)
        with patch.object(supplement,"position_logits",return_value=[]) as call:
            supplement.score(None,job,dict(prompt_ids=[900]),dict(generated_ids=ids+[0]),[2])
        self.assertEqual(call.call_args.args[1],[900]+ids[:-2])

    def test_multi_token_and_unaligned(self):
        tok = Tokens()
        for label in ("no","YES","Yes","1","0"):
            text = "work\nFINAL: "+label+"."
            ids = design.tokens(tok,text)
            pos = supplement.position(tok,ids,text,answer(text,False,label.isdigit()))
            self.assertEqual(tok.decode(ids[:pos["index"]]),"work\nFINAL: ")
            self.assertEqual(tok.decode(pos["candidates"][int(label.lower() in ("yes","1"))]),label)
        text = "work\nFINAL: Yes"
        ids = design.tokens(tok,text)
        ids[-1] = 1
        self.assertEqual(supplement.position(tok,ids,text,answer(text,False,False))["skip"],"unaligned_answer")

    def test_no_generation_and_minimal_repair(self):
        tok = Tokens()
        rows, items = design.dataset()
        pair = items[0]["pair"]
        plan = design.plan_item(tok,rows,items[0],"R1")
        r = rows[pair[0]["program"]]
        for last,repair in (("FINAL: Yes",False),("FINAL: Yes.",False),("**FINAL: Yes**",True)):
            ids = design.tokens(tok,"work\n"+last)+[0]
            sample = split_response(tok,ids,[0],128,False)
            job = supplement.prepare(tok,"R1",r,pair,sample)
            self.assertEqual(job["repair"],repair)
            self.assertEqual(job["neutral"],repair)
            self.assertEqual(tok.decode(job["work_ids"]),"work\n")
            engine = SimpleNamespace(net=None,score=lambda net,p,n:list(range(len(p))))
            with patch.object(supplement,"position_logits",return_value=[]):
                data = supplement.score(engine,job,plan,sample,[8])
            self.assertEqual("scores" in data,repair)
            self.assertEqual("neutral" in data,repair)
            self.assertIn("position",data)

    def test_candidate_sum_and_integrity(self):
        job = dict(natural=1,position=dict(candidates=[[4],[5,6]]))
        result = dict(position=[[dict(token=4,logit=1,logp=-3.,argmax=5)],
                                [dict(token=5,logit=3,logp=-1.,argmax=5),
                                 dict(token=6,logit=0,logp=-4.,argmax=8)]])
        stats = supplement.position_metrics(job,result)
        self.assertEqual(stats["first_margin"],2)
        self.assertEqual(stats["score"],-2)
        self.assertFalse(stats["reproduces_greedy"])
        result["position"][1][0]["token"] = 10
        with self.assertRaises(ValueError):
            supplement.position_metrics(job,result)

    def test_teacher_forcing_shared_first_step(self):
        from contextlib import nullcontext
        import numpy as np

        seen = []
        class Net:
            config = SimpleNamespace(max_position_embeddings=100)
            device = "cpu"
            def forward(self, input_ids, use_cache, logits_to_keep):
                seen.append(input_ids.tolist()[0])
                vec = np.array([1., 2., 3., 4., 5.])
                class Result:
                    def __getitem__(self, idx):
                        return SimpleNamespace(float=lambda:vec)
                return SimpleNamespace(logits=Result())
            __call__ = forward
        torch = SimpleNamespace(tensor=lambda data,**kw:np.array(data), long=None,
                                inference_mode=nullcontext,
                                log_softmax=lambda x,dim:x-np.log(np.exp(x).sum()))
        got = supplement.position_logits(SimpleNamespace(torch=torch,net=Net()),[5,6],[[0,1],[4]])
        self.assertEqual(seen, [[5,6],[5,6,0]])
        self.assertEqual(got[1][0]["argmax"],4)
        self.assertEqual(got[0][1]["logit"],2.)
        self.assertAlmostEqual(got[1][0]["logp"]-got[0][0]["logp"],4.)
