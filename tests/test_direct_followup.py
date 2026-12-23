"""CPU-only coverage and label checks. Fake scores are never model results."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import build_followup_holdout as holdout
import direct_followup as direct
import programs


class TestFollowup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [r for r in programs.generate() if r['split'] == 'dev']

    def fixture(self, tie=False):
        def encode(tok, text, answers):
            self.assertEqual(answers, ('A', 'B'))
            self.assertIn('</code>', text)
            return [0], {'A': [1], 'B': [2]}

        def score(model, prompts, batch):
            for meta, _ in direct.questions(self.rows):
                first = bool(meta['gold']) == (meta['answer_mapping'] == 'AyesBno')
                yield {'A': -1., 'B': -1.} if tie else (
                    {'A': -1., 'B': -3.} if first else {'A': -3., 'B': -1.})

        return pd.DataFrame(direct.infer(self.rows, None, None, 1, 'qwen32', encode, score))

    def test_both_mappings(self):
        raw = self.fixture()
        paired, summaries = direct.aggregate(raw, self.rows, 'qwen32')
        self.assertEqual((len(raw), len(paired)), (5184, 2592))
        self.assertEqual(len(summaries), 3)
        for result in summaries:
            for metric in ('QS_struct_BA', 'QF_main_BA', 'QN_main_BA',
                           'policy_pair_all_correct', 'QF_QN_opposite_rate_main'):
                self.assertEqual(result[metric], 1.0)
        self.assertEqual(summaries[0]['policy_pair_n_blocks'], 72)

    def test_ties_and_reversed_answers(self):
        p, summaries = direct.aggregate(self.fixture(tie=True), self.rows, 'qwen32')
        self.assertTrue((p.pred_yes == -1).all())
        self.assertEqual(summaries[0]['QN_main_BA'], 0)
        raw = self.fixture()
        raw[['logp_A', 'logp_B']] = raw[['logp_B', 'logp_A']].to_numpy()
        raw['margin_AminusB'] *= -1
        _, summaries = direct.aggregate(raw, self.rows, 'qwen32')
        self.assertEqual(summaries[0]['QF_QN_both_correct_main'], 0)

    def test_reject_wrong_source_or_coverage(self):
        raw = self.fixture()
        for broken in (raw.iloc[:-1], raw.assign(model_id='parent_7b'),
                       raw.assign(answer_mapping='AyesBno'), raw.assign(margin_AminusB=0.0)):
            with self.assertRaises(ValueError):
                direct.aggregate(broken, self.rows, 'qwen32')

    def test_holdout(self):
        rows = list(holdout.generate())
        result = holdout.audit(rows)
        self.assertEqual(result['blocks'], 120)
        self.assertEqual(len(result['new_tables']), 12)
        self.assertEqual(sum(r['family'] in holdout.EXTRA and r['new_function'] for r in rows), 96)


if __name__ == '__main__':
    unittest.main()
