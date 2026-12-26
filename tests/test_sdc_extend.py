"""CPU-only end-to-end check of the exploratory numeric budget extension."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_sdc_reason import Tokens, work, logp
from lsf_confirm_io import digest, read, seal
from experiment import sha256
import sdc_reason as old
import sdc_reason_design as design
from sdc_reason_backend import split_response
import sdc_recover as rec
import sdc_recover_score as supplement
import sdc_extend as ext


class EndToEnd(unittest.TestCase):
    def test_extend_truncated_numeric_only(self):
        tok = Tokens()
        rows, items = design.dataset()
        pairs = {it["pair"][0]["question"]: it["pair"] for it in items}
        index = {it["pair"][0]["question"]: i for i, it in enumerate(items)}
        old_id = old.identity()
        history = {s:{q["id"]:dict(id=q["id"],logp=logp(q,0)) for it in items if it["stage"]==s
                      for q in it["pair"]} for s in design.STAGES}
        synthetic = [v for h in history.values() for v in h.values()]

        def cut(i, pair):
            return len(pair) == 1 and i % 5 == 0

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
                        label = str(q["gold"]) if len(pair)==1 else ("Yes" if q["gold"] else "No")
                        if cut(index[p["question"]], pair):
                            ids = design.tokens(tok, "W"*p["budget"])
                        else:
                            text = work(rows[q["program"]]) if len(pair)==2 and mode=="R2" else "Work.\n"
                            ids = design.tokens(tok, text+"FINAL: "+label)+[0]
                        result.update(split_response(tok,ids,[0],p["budget"],len(pair)==1))
                        result["neutral"] = [logp(t,0) for t in pair]
                    results.append(result)
                return results

        class Recovery:
            hardware = Legacy.hardware
            net = None

            def __init__(self,*args):
                pass

            def score(self, net, prompts, n):
                return [dict(A=-1.,B=-3.) for _ in prompts]

        def position(engine, prefix, candidates):
            return [[dict(token=t, logit=i, logp=-3.+i, argmax=candidates[1][0]) for t in seq]
                    for i,seq in enumerate(candidates)]

        calls = []

        class Fake(ext.Extender):
            def __init__(self, runtime, hardware):
                assert hardware == Legacy.hardware
                self.backend = Recovery()
                self.backend.tok, self.backend.stops = tok, [0]
                # Only numeric samples are extended; their candidates are "1" and "0".
                self.backend.score = lambda net, prompts, n: [{"1": -1.0, "0": -4.0} for _ in prompts]

            def prefix_check(self, prompt, prefix):
                return dict(agree=len(prefix), total=len(prefix), first_mismatch=None)

            def continue_batch(self, entries):
                calls.append(len(entries))
                out = []
                for plan, sample in entries:
                    q = pairs[plan["question"]][0]
                    tail = design.tokens(tok, "\nFINAL: "+str(q["gold"]))+[0]
                    full = sample["generated_ids"]+tail
                    full += [0]*(ext.EXTEND["budget"]-len(full))
                    out.append(split_response(tok, full, [0], ext.EXTEND["budget"], True))
                return out

        def fake_tok(spec):
            return tok, None, dict(tokenizer_revision=spec.revision,template="test")

        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), \
                patch.object(old,"R0_SEALS",{s:digest(h) for s,h in history.items()}), \
                patch.object(old,"baseline",return_value=synthetic), patch.object(old,"Backend",Legacy), \
                patch.object(old,"tokenizer",side_effect=fake_tok), patch.object(rec,"tokenizer",side_effect=fake_tok), \
                patch.object(rec,"Backend",Recovery), patch.object(supplement,"position_logits",side_effect=position), \
                patch.object(ext,"Extender",Fake):
            first, second, root = Path(td)/"v1", Path(td)/"v2", Path(td)/"v3"
            seal(Path(td),dict(runtime=dict(template="test")))
            old.execute(first,"freeze",Path(td))
            old.execute(first,"run")
            rec.execute(second,"freeze",first)
            rec.execute(second,"run")
            before = {p:sha256(p) for p in [*first.rglob("*"), *second.rglob("*")] if p.is_file()}
            expected = {m: sum(cut(i, it["pair"]) for i, it in enumerate(items)) for m in design.MODES}
            self.assertTrue(all(expected.values()))
            ext.execute(root,"freeze",second)
            self.assertEqual(read(root/"manifest.json")["counts"], expected)
            ext.execute(root,"run")
            self.assertEqual(sum(calls), sum(expected.values()))
            self.assertTrue(all(n <= design.BATCH for n in calls))
            decision = read(root/"decision.json")
            self.assertEqual(decision["original_strict"], read(first/"decision.json"))
            self.assertEqual(decision["status"], decision["original_strict"]["status"])
            self.assertFalse(decision["promotion"])
            for m in design.MODES:
                e = decision["extension"][m]
                self.assertEqual((e["extended"], e["still_truncated"], e["strict_valid"]),
                                 (expected[m], 0, expected[m]))
                self.assertGreater(decision["strict_extended"]["checks"][m]["format"]["rate"],
                                   decision["original_strict"]["checks"][m]["format"]["rate"])
                self.assertEqual(decision["relaxed_extended"][m]["truncated"]["n"], 0)
            self.assertTrue(all(sha256(p)==h for p,h in before.items()))
            output = {p:sha256(p) for p in [root/"decision.json", root/"SUMMARY.md", *(root/"analysis").iterdir()]}
            with patch.object(ext,"Extender",side_effect=AssertionError):
                ext.execute(root,"analyze")
            self.assertTrue(all(sha256(p)==h for p,h in output.items()))
            bad = root/"raw"/"R1"/"0000.json"
            bad.write_text(bad.read_text().replace('"mode": "R1"','"mode": "R2"'))
            with self.assertRaisesRegex(ValueError,"corrupt checkpoint"):
                ext.execute(root,"analyze")
            self.assertEqual(read(root/"decision.json")["status"],"INVALID")
            bad.unlink()
            with self.assertRaisesRegex(ValueError,"missing"):
                ext.execute(root,"analyze")


if __name__ == "__main__":
    unittest.main()
