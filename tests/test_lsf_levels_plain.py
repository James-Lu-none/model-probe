import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import lsf_levels as gen
import lsf_levels_plain as plain


class Plain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = gen.generate()

    def test_items_unchanged(self):
        import hashlib
        self.assertEqual(hashlib.sha256(gen.dump(self.rows).encode()).hexdigest(), plain.LEVELS_SHA)

    def test_only_question_sentence_changes(self):
        from lsf_controls import message as old
        r = next(x for x in self.rows if x['panel'] == 'F')
        a, b = old(r, 'QF', 'AyesBno').splitlines(), plain.message(r, 'QF', 'AyesBno').splitlines()
        self.assertEqual(len(a), len(b))
        self.assertEqual([i for i, (x, y) in enumerate(zip(a, b)) if x != y], [len(a) - 2])
        self.assertIn(r['target'], b[-2])

    def test_counts_and_gold(self):
        def encode(tok, s, c):
            return [1], {'A': [32], 'B': [33]}
        def score(model, p, b):
            return [dict(A=-1., B=-2.) for _ in p]
        raw = pd.DataFrame(plain.answer(self.rows, None, None, encode, score))
        self.assertEqual(len(raw), 12684)
        by = {r['program_id']: r for r in self.rows}
        for rec in raw.itertuples():
            self.assertEqual(rec.gold, by[rec.program_id][plain.PLAIN[rec.task][0]])
        with tempfile.TemporaryDirectory() as tmp:
            s = plain.report(self.rows, raw, Path(tmp))
            self.assertEqual(len(s), 6342)
            # A always preferred -> answer flips with mapping -> score 0 tie for every item
            self.assertTrue((s.pred_yes == -1).all())


if __name__ == '__main__':
    unittest.main()
