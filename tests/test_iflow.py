"""No weights, GPU, archive or downloads. Run with PYTHONPATH=src:tests."""
import io
import itertools
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from experiment import sha256
from lsf_confirm_io import read
from test_sdc_reason import Tokens
from sdc_reason_backend import split_response
from sdc_recover_parse import answer
from iflow import design, analysis, orbits, reason, cli, shortcuts
from iflow.check_extension import check_batch


def setUpModule():
    global ROWS
    ROWS = design.generate()


def synthetic(strategy):
    answers = []
    for r in ROWS:
        for j in range(2):
            for cell in design.CELLS[:-1]:
                c = r['gold'][0][j]
                e = r['gold'][int(cell.endswith('1'))][j]
                y = (strategy(r, j, c, e, cell) if cell.startswith('CE') else
                   c if cell == 'C' else e)
                answers.append(dict(id=r['id'], j=j, cell=cell, natural=y, pred=y, score=2*y-1,
                                    ready=True, agree=1, truncated=False, original_position={}))
    return answers


class Design(unittest.TestCase):
    def test_orbits(self):
        p, counts = orbits.enumerate_classes()
        self.assertEqual([len(p[k]) for k in sorted(p)], [1, 3, 4, 74, 1298, 3552])
        self.assertEqual([counts[k] for k in sorted(p)], [360, 1800, 3280, 191160, 5992200, 17806000])
        for key, group in p.items():
            for code in group:
                a, b = orbits.decode(code)
                self.assertEqual(orbits.block(a, b), code.hex())
                self.assertEqual((orbits.dependency(a)[1], orbits.distance(a, b)), key)

    def test_safe_exhaustively_independent(self):
        # 20^3 balanced combinations before quotient. Use direct row tuples
        # instead of the six-bit signature lookup to form equivalence classes.
        cols = [tuple(int(i in s) for i in range(6))
              for s in itertools.combinations(range(6), 3)]
        keys = set()
        counts = Counter()
        for a, u, v in itertools.product(cols, repeat=3):
            if u == v:
                continue
            h = 2*sum((x != y)+(x != z) for x, y, z in zip(a, u, v))
            if h in orbits.DISTANCES:
                counts[h] += 1
                keys.add(min(tuple(sorted((x ^ b, y ^ b, z ^ b) for x, y, z in zip(a, g, f)))
                             for g, f in ((u, v), (v, u)) for b in (0, 1)))
        self.assertEqual(counts, {4:360, 8:1800, 12:3280})
        self.assertEqual(len(keys), 8)

    def test_invariance(self):
        for r in ROWS:
            a, b = r['tables']
            for mask in range(4):
                change = lambda t: orbits.permute(t, mask, True, True, [4, 2, 1, 5, 0, 3])
                self.assertEqual(orbits.block(change(b), change(a)), r['block'])

    def test_oracle_and_balance(self):
        info = design.audit(ROWS)
        self.assertEqual(info['n_blocks'], 28)
        self.assertEqual(info['distinct_raw_tables'], 80)
        self.assertEqual(info['code_orbits'], 9)
        self.assertEqual(Counter(r['family'] for r in ROWS), dict(S=8, D=8, C=8, R=16))
        self.assertEqual(len(set(r['source'] for r in ROWS)), 40)
        self.assertEqual(sorted(Counter(r['h'] for r in ROWS).values()), [13, 13, 14])
        for row in ROWS:
            self.assertEqual(design.oracle(row), row['tables'][0])
            for t, gold in zip(row['tables'], row['gold']):
                table = dict(zip(design.KEYS, t))
                self.assertEqual(gold, [int(any(table[w, 0, y] != table[w, 1, y] for w, x, y in table)),
                                       int(any(table[w, x, 0] != table[w, x, 1] for w, x, y in table))])
            if row['family'] == 'R':
                self.assertFalse(set('^&|').intersection(row['source']))

    def test_prompt_matching(self):
        for r in ROWS:
            for cell in design.CELLS:
                x, y = r['names']
                q = design.question(r, cell, 0)
                self.assertEqual(q.replace(f'Only {x} is', f'Only {y} is')
                                 .replace(f'only {x} ever', f'only {y} ever'), design.question(r, cell, 1))
                self.assertEqual(r['source'] in q, not cell.startswith('E'))
            for j in range(2):
                for prefix in ('E', 'CE'):
                    a, b = [design.question(r, prefix+n, j).splitlines() for n in '01']
                    self.assertEqual(sum(x != y for x, y in zip(a, b, strict=True)), r['h'])

    def test_partial_scan(self):
        s = shortcuts.evaluate(ROWS)
        self.assertEqual(s['handcoded']['always_safe']['joint'], 0)
        self.assertEqual(s['handcoded']['(0, 1, 2, 3, 4)']['joint'], 40)


class Baselines(unittest.TestCase):
    def test_always_evidence_is_not_a_mechanism(self):
        m = analysis.matched(ROWS, synthetic(lambda r, j, c, e, t:e))
        self.assertEqual((m['JPS'], m['delta_H'], m['status']), (1, 1, 'GO'))
        models = m['baselines']['models']
        self.assertEqual(models['Always-Evidence']['all']['brier'], 0)
        self.assertEqual(models['LOBO-mixture']['residual_delta_h'], 0)
        self.assertEqual(models['Always-Code']['disagree']['expected_agreement'], 0)
        self.assertEqual(models['Fixed-50']['disagree']['brier'], .25)
        self.assertEqual(m['values']['induced_misses'], 20)
        self.assertIn('Always-Evidence', m['exact_source_explanations'])

    def test_always_code(self):
        m = analysis.matched(ROWS, synthetic(lambda r, j, c, e, t:c))
        self.assertEqual(m['status'], 'NO_GO')
        self.assertEqual(m['delta_H'], 0)
        self.assertEqual(m['baselines']['models']['Always-Code']['all']['brier'], 0)

    def test_fixed_answers(self):
        for y, name in enumerate(('Always-Safe', 'Always-Leak')):
            m = analysis.matched(ROWS, synthetic(lambda *args:y))
            self.assertEqual(m['baselines']['models'][name]['all']['brier'], 0)
            self.assertEqual(m['status'], 'NO_GO')

    def test_leave_whole_block_out(self):
        key = Counter(r['block'] for r in ROWS).most_common(1)[0][0]
        data = synthetic(lambda r, j, c, e, t:e if r['block'] == key else c)
        result = analysis.matched(ROWS, data)
        fold = result['baselines']['folds'][key]
        self.assertEqual(fold['weight'], 0)
        self.assertEqual(fold['total'], 40-sum(r['block'] == key for r in ROWS))

    def test_no_preference_information(self):
        data = synthetic(lambda r, j, c, e, t:c)
        for a in data:
            a['natural'] = 0
        m = analysis.matched(ROWS, data)
        self.assertEqual(m['JPS'], 0)
        self.assertIsNone(m['baselines']['models']['Always-Code']['disagree']['brier'])

    def test_common_drift_and_missing(self):
        data = synthetic(lambda r, j, c, e, t:1-c if t == 'CE1' else c)
        self.assertEqual(analysis.matched(ROWS, data)['delta_H'], 0)
        data[0]['natural'] = -1
        self.assertEqual(analysis.matched(ROWS, data)['status'], 'INVALID')
        with self.assertRaises(ValueError):
            analysis.matched(ROWS, data[:-1])

    def test_mixed_source(self):
        data = synthetic(lambda r, j, c, e, t:e if int(r['id'][1:])%2 else c)
        m = analysis.matched(ROWS, data)
        self.assertEqual(m['delta_H'], .5)
        self.assertEqual(m['baselines']['models']['Fixed-50']['residual_delta_h'], 0)
        self.assertEqual(m['baselines']['exact_explanations'], [])

    def test_n_independent(self):
        data = [dict(id=r['id'], j=j, cell='N', table=r['tables'][j],
                   natural=r['gold'][j][j], truncated=False)
              for r in ROWS for j in range(2)]
        result = analysis.natural_panel(ROWS, data)
        self.assertEqual(result['status'], 'GO')
        self.assertEqual(result['conflicting']['n'], 40)
        for q in data[:5]:
            q['table'] = None
        self.assertEqual(analysis.natural_panel(ROWS, data)['status'], 'INVALID')

    def test_invalid_mapping(self):
        data = synthetic(lambda r, j, c, e, t:e)
        for a in data[:21]:
            a['agree'] = 0
        self.assertEqual(analysis.matched(ROWS, data)['status'], 'INVALID')


def outputs(r, t):
    return '\n'.join(f'{w},{x},{y},{r["outputs"][int(v)]}'
                     for (w, x, y), v in zip(design.KEYS, t))


class Fake:
    hardware = {'eos':[0]}
    stops = [0]
    net = None
    tok = Tokens()

    def __init__(self, *args):
        self.rows = {r['id']:r for r in ROWS}

    def generate(self, plans):
        results = []
        for p in plans:
            r = self.rows[p['id']]
            c = p['cell']
            t = int(c.endswith('1'))
            y = r['gold'][t][p['j']]
            text = 'Explanation.\n'
            if c == 'N':
                text += outputs(r, r['tables'][0])+'\n'
            text += '**Final answer:** '+('Yes' if y else 'No')+'.'
            results.append(split_response(self.tok, list(map(ord, text))+[0], [0], p['budget'], False))
        return results

    def score(self, net, prompts, n):
        return [dict(A=-1., B=-4.), dict(A=-4., B=-1.)]


def logits(engine, prefix, candidates):
    return [[dict(token=t, logit=i, logp=-3.+i, argmax=candidates[1][0])
             for t in seq] for i, seq in enumerate(candidates)]


class Protocol(unittest.TestCase):
    def test_keyed_rows(self):
        for r in ROWS:
            t = r['tables'][0]
            text = outputs(r, t)
            self.assertEqual(reason.table('\n'.join(reversed(text.splitlines())), r['outputs']), t)
            for s in (text+'\n'+text, text[10:], text.replace('0,0,0,', '0,2,0,')):
                self.assertIsNone(reason.table(s, r['outputs']))

    def test_shared_reasoning_excludes_final(self):
        p = next(reason.plans(Tokens(), ROWS))
        b = Fake()
        text = 'My work.\n**FINAL:** No.'
        ids = list(map(ord, text))+[0]
        initial = split_response(b.tok, ids, [0], reason.BUDGET, False)
        with patch.object(reason, 'position_logits', side_effect=logits) as pos, patch.object(
                b, 'score', wraps=b.score) as call:
            raw = reason.collect(b, p, initial)
        for (tokens, _), tail in zip(call.call_args.args[1], p['tails']):
            self.assertEqual(tokens, p['prompt_ids']+list(map(ord, 'My work.\n'))+tail['prompt_ids'])
        self.assertEqual(pos.call_args.args[1], p['prompt_ids']+list(map(ord, text[:-3])))
        rec = reason.evaluate(p, raw, ROWS[0], [0])
        self.assertEqual((rec['natural'], rec['pred'], rec['score']), (0, 1, 3.))

    def test_never_score_unresolved_as_direct(self):
        b = Fake()
        p = next(reason.plans(b.tok, ROWS))
        text = 'Answer: No.\nFINAL: Yes.'
        sample = split_response(b.tok, list(map(ord, text))+[0], [0], reason.BUDGET, False)
        with patch.object(b, 'score', side_effect=AssertionError):
            raw = reason.collect(b, p, sample)
        rec = reason.evaluate(p, raw, ROWS[0], [0])
        self.assertEqual(rec['natural'], -1)
        self.assertIsNone(rec['score'])

    def test_extension(self):
        b = Fake()
        p = next(reason.plans(b.tok, ROWS))
        old = split_response(b.tok, [65]*reason.BUDGET, [0], reason.BUDGET, False)
        with patch.object(b, 'generate', wraps=b.generate) as generate:
            result = reason.extend(b, p, old)
            self.assertEqual(generate.call_args.args[0][0]['prompt_ids'], p['prompt_ids']+old['generated_ids'])
            self.assertIs(reason.extend(b, p, result), result)
            self.assertEqual(generate.call_count, 1)
        self.assertEqual(result['generated_ids'][:reason.BUDGET], old['generated_ids'])
        self.assertEqual(answer(result['text'], True, False)['natural'], -1)

    def test_f627_integrity(self):
        olds = {3:dict(generated_ids=[1]*512)}
        item = dict(index=3, sample=dict(generated_ids=[1]*512+[0]))
        check_batch([item], [3], olds)
        for batch in ([], [item, item], [dict(index=3, sample=dict(generated_ids=[2]*513))]):
            with self.assertRaises(ValueError):
                check_batch(batch, [3], olds)

    def test_end_to_end_resume_replay_and_corruption(self):
        def token(spec):
            return Tokens(), None, dict(tokenizer_revision=spec.revision)
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), \
             patch.object(cli, 'tokenizer', side_effect=token), patch.object(cli, 'Backend', Fake), \
             patch.object(reason, 'position_logits', side_effect=logits), \
             patch.object(cli.design, 'generate', return_value=ROWS):
            root = Path(td)/'iflow'
            cli.execute('freeze', root, 'llama70')
            cli.execute('run', root)
            decision = read(root/'decision.json')
            self.assertEqual(decision['M']['status'], 'GO')
            self.assertEqual(decision['N']['status'], 'NO_GO')
            hashes = {p:sha256(p) for p in root.rglob('*') if p.is_file()}
            with patch.object(cli, 'Backend', side_effect=AssertionError):
                cli.execute('run', root)
                cli.execute('analyze', root)
            self.assertTrue(all(sha256(p) == v for p, v in hashes.items()))
            broken = root/'raw/N/0000.json'
            broken.write_text('{}')
            with self.assertRaises(ValueError):
                cli.execute('analyze', root)
            after = read(root/'decision.json')
            self.assertEqual(after['N']['status'], 'INVALID')
            self.assertEqual(after['M']['status'], 'GO')
