import sys
from importlib.util import find_spec
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import lsf_behavior as behavior
import lsf_controls as controls
import lsf_probes as probes
import lsf_run
import programs
from behavior_metrics import paired


class Tokenizer:
    """One character per token for CPU boundary tests."""
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]['content'] + '\nassistant'

    def __call__(self, text, **kwargs):
        return dict(input_ids=list(map(ord, text)), offset_mapping=[(i, i+1) for i in range(len(text))])


class TestControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = programs.generate()
        cls.rows = list(controls.generate(cls.original))

    def test_labels_and_design(self):
        self.assertEqual(controls.audit(self.rows)['quartets'], 576)
        self.assertEqual(len({r['source'] for r in self.rows}), 2304)
        for r in self.rows:
            self.assertEqual(r['F'], int(r['witness'] is not None))
            self.assertEqual(r['N'], 1 - r['F'])
        self.assertEqual(len({r['truth_table'] for r in self.rows[:4]}), 2)
        self.assertTrue(all(r['target'] not in r['source'].split(':', 1)[1]
                            for r in self.rows if r['variant'] == '000'))

    def test_matched_rhs_and_lookup(self):
        for start in range(0, len(self.rows), 4):
            group = self.rows[start:start+4]
            self.assertEqual(len({controls.masked_key(r) for r in group}), 1)
            self.assertEqual(len({r['source'].splitlines()[-1] for r in group}), 1)
            expr = [tuple(line.split(' = ')[1] for line in r['source'].splitlines()[1:4])
                    for r in group]
            for lo, hi in [(1, 2), (2, 3)]:
                self.assertCountEqual(expr[lo], expr[hi])
                self.assertEqual(sum(x != y for x, y in zip(expr[lo], expr[hi])), 2)
        for edge in controls.masked_lookup(self.rows).values():
            for split in ('dev', 'test'):
                self.assertEqual(edge[split], dict(n=288, correct=144, BA=.5))

    def test_legacy_return_switch_is_rejected_even_when_gold_is_valid(self):
        g = {r['variant']: r.copy() for r in self.rows[:4]}
        row = g['111']
        # Old shortcut: keep the assignments of 110, return the other expression.
        source = g['110']['source'].replace('return a ^ z', 'return c ^ z')
        self.assertEqual(controls.label(source, row['target']), ('111', row['truth_table'], row['witness']))
        row.update(source=source, returned='c', return_position=2)
        with self.assertRaisesRegex(ValueError, 'masked key'):
            controls.check_quartet(('example', 'u'), g)

    def test_boundary_and_wording(self):
        for r in (self.rows[1], self.original[0]):
            ids, meta, examples = lsf_run.prefix(Tokenizer(), r)
            self.assertTrue(''.join(map(chr, ids)).endswith('</code>'))
            self.assertNotEqual(examples[0], examples[1])
            self.assertEqual(meta['position'], len(ids)-1)
        self.assertEqual(controls.ASK['QLEAK'][0], 'F')
        self.assertEqual(controls.ASK['QINV'][0], 'N')

    def test_margin_direction_and_ties(self):
        def encode(tok, text, labels):
            return [0], {'A': [1], 'B': [2]}

        def score(model, prompts, batch):
            for r in self.rows[:4]:
                for key, _ in controls.ASK.values():
                    for a_yes in (True, False):
                        yield {'A': -1., 'B': -2.} if a_yes == bool(r[key]) else {'A': -2., 'B': -1.}
        raw = pd.DataFrame(behavior.ask(self.rows[:4], None, None, encode, score))
        p = paired(raw)
        d = behavior.margins(p)
        self.assertEqual(len(d), 18)
        self.assertTrue((d.delta == d.expected_change.astype(int)*2).all())
        self.assertTrue(d.pair_correct.all())
        self.assertEqual(d.same_positive.sum(), 0)
        with self.assertRaises(ValueError):
            paired(raw.iloc[1:])
        p = paired(raw.assign(margin_AminusB=0.))
        self.assertFalse(behavior.margins(p).same_answer.any())

    @unittest.skipUnless(find_spec('torch') and find_spec('transformers'), 'requires PyTorch/Transformers')
    def test_tiny_qwen_capture(self):
        # Offline: no tokenizer or weight download. Check shape and hook cleanup.
        from transformers import Qwen2Config, Qwen2ForCausalLM
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=256, hidden_size=16, intermediate_size=32,
                                             num_attention_heads=2, num_key_value_heads=2,
                                             num_hidden_layers=2, max_position_embeddings=1024)).eval()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lsf_run.capture_all([self.original[0], self.rows[1]], root, Tokenizer(), model)
            h = np.load(root/'hidden.npy')
            self.assertEqual(h.shape, (2, 4, 16))
            np.testing.assert_array_equal(h[0, 0], h[1, 0])
            self.assertTrue(np.isfinite(h).all())
            self.assertFalse(model.model.norm._forward_hooks)

    def test_synthetic_probe_pipeline(self):
        # Synthetic states test the pipeline only. They must never enter an experiment.
        rows = [r for r in self.original if r['variant'] in ('A', 'B')] + self.rows
        h = np.zeros((len(rows), 3, 3), dtype=np.float32)
        for i, r in enumerate(rows):
            if r['variant'] in ('A', 'B'):
                h[i, 1] = list(map(int, r['F']))
            else:
                h[i, 1] = [r[k] for k in 'LSF']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probes.run(rows, h, root, grid=(0.1,), shuffles=1)
            results = pd.read_csv(root/'probe_scores.csv')
            means = results[(results.family == 'mean') & (results.split == 'test')]
            self.assertEqual(len(means[means.predictor == 'H']), 4)
            self.assertTrue((means[means.predictor == 'H'].BA == 1).all())
            self.assertTrue((means[means.predictor == 'embedding'].BA == .5).all())


if __name__ == '__main__':
    unittest.main()
