import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import lsf_levels as gen
import lsf_levels_audit as qa
import lsf_levels_run as run


class Levels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = gen.generate()

    def test_oracle_and_baselines(self):
        report = qa.audit(self.rows)
        self.assertEqual(report['sources'],1680)
        self.assertEqual(len(report['baselines']),48)
        self.assertFalse(report['diagnostic_flags'])
        self.assertEqual(report['balanced_groups']['joint'],1536)

    def test_bad_oracle(self):
        r = dict(self.rows[0],N=1-self.rows[0]['N'])
        with self.assertRaisesRegex(ValueError,'oracle mismatch'):
            qa.verify(r)

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,'duplicate'):
            qa.invariants([self.rows[0]]+self.rows)

    def test_leakage(self):
        row = next(r for r in self.rows if r['panel']=='F')
        with self.assertRaisesRegex(ValueError,'source appears|block split'):
            qa.invariants([dict(r,split='bad') if r is row else r for r in self.rows])

    def test_constant_shortcut(self):
        # Adding a neutral constant to only F=1 must still be detected.
        data = copy.deepcopy(self.rows)
        row = next(r for r in data if r['panel']=='F' and r['F']==1)
        row['source']=row['source'].replace('return ','return 0 ^ (').rstrip()+')\n'
        row['program_id']=gen.uid(row['source'],row['target'])
        row['source_id']=gen.uid(row['source'])
        qa.verify(row)
        with self.assertRaises(ValueError):
            qa.invariants(data)

    def test_questions_and_aggregation(self):
        def encode(tok,s,candidates):
            self.assertNotIn('program_id',s)
            return [42], {'A':[32],'B':[33]}
        def score(model,prompts,batch):
            return [dict(A=-1.,B=-1.) for _ in prompts]
        raw = pd.DataFrame(run.answer(self.rows,None,None,encode,score))
        self.assertEqual(len(raw),12876)
        with tempfile.TemporaryDirectory() as tmp:
            run.report(self.rows,raw,Path(tmp))
            pairs = pd.read_parquet(Path(tmp)/'paired.parquet')
            self.assertEqual(len(pairs),6438)
            self.assertTrue((pairs.pred_yes==-1).all())
            self.assertEqual(pairs.correct.sum(),0)

    def test_synthetic_activations(self):
        # Synthetic positive control, never used as scientific evidence.
        ids = run.unique_core(self.rows)
        X = np.zeros((len(ids),2,3))
        idx = {r['source_id']:i for i,r in enumerate(ids)}
        for r in self.rows:
            if r['panel']=='F':
                X[idx[r['source_id']],1,'xyz'.index(r['target'])]=2*r['F']-1
        with tempfile.TemporaryDirectory() as tmp:
            run.probe_scores(self.rows,X,Path(tmp))
            scores = pd.read_csv(Path(tmp)/'probe_scores.csv')
            self.assertEqual(len(scores),16)
            self.assertTrue((scores.BA==1.).all())
            self.assertTrue((scores.layer==1).all())
            preds = pd.read_parquet(Path(tmp)/'predictions.parquet')
            self.assertEqual(set(preds[preds.within.eq('test') & preds.scheme.eq('split')].program_id),
                             set(preds[preds.split.eq('test') & preds.scheme.eq('within')].program_id))


if __name__=='__main__':
    unittest.main()
