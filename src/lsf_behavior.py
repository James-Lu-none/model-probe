"""Paired direct scores and within-block changes. The unit is a program, not a mapping."""
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd

from behavior_metrics import paired
from direct_followup import DATA_SHA, MODELS, aggregate
from lsf_controls import ASK, EDGES, message
from prompts import CANDIDATES, MAPPINGS

EPS = 1e-5


def ask(rows, tok, model, encode, score):
    requests = [(r, t, mp) for r in rows for t in ASK for mp in MAPPINGS]
    prompts = [encode(tok, message(r, t, mp), CANDIDATES) for r, t, mp in requests]
    values = score(model, prompts, 1)
    for (r, task, mp), (_, ids), lp in zip(requests, prompts, values, strict=True):
        yield dict(program_id=r['program_id'], block_id=r['block_id'], family=r['family'],
                   split=r['split'], variant=r['variant'], slot=r['slot'], queried_input=r['target'],
                   answer_mapping=mp, task=task, gold=r[ASK[task][0]],
                   token_ids_A=ids['A'], token_ids_B=ids['B'], logp_A=lp['A'], logp_B=lp['B'],
                   margin_AminusB=lp['A'] - lp['B'])


def margins(p, legacy=False):
    """Positive delta is toward dependence, including the inverted QN/QINV scores."""
    idx = ['split', 'family', 'block_id', 'slot', 'queried_input', 'task']
    if legacy:
        p = p[p.variant.isin(['A', 'B']) & p.slot.isin(['u', 'v']) & p.task.isin(['QF', 'QN'])].copy()
        p['variant'] = np.where((p.variant == 'A') == (p.slot == 'u'), '110', '111')
    table = p.pivot(index=idx, columns='variant', values=['score', 'gold', 'pred_yes'])
    if table.isna().any().any():
        raise ValueError('Missing member of paired comparison')
    out = []
    for edge, (lo, hi) in EDGES.items():
        if legacy and edge != 'F':
            continue
        d = table.index.to_frame(index=False)
        d['edge'] = edge
        sign = np.where(d.task.isin(['QN', 'QINV']), -1, 1)
        for state, suffix in [(lo, 'low'), (hi, 'high')]:
            for key in ('score', 'gold', 'pred_yes'):
                d[key + '_' + suffix] = table[key, state].to_numpy()
        d['delta'] = sign * (d.score_high - d.score_low)
        d['expected_change'] = d.gold_high != d.gold_low
        d['positive'] = d.delta > EPS
        d['negative'] = d.delta < -EPS
        d['near_zero'] = d.delta.abs() <= EPS
        d['same_answer'] = (d.pred_yes_low == d.pred_yes_high) & (d.pred_yes_low >= 0)
        d['same_positive'] = d.same_answer & d.positive
        d['pair_correct'] = (d.pred_yes_low == d.gold_low) & (d.pred_yes_high == d.gold_high)
        d['abs_delta'] = d.delta.abs()
        out.append(d)
    return pd.concat(out, ignore_index=True)


def write_margins(p, root, prefix, legacy=False):
    d = margins(p, legacy)
    d.to_csv(root / f'{prefix}_margins.csv', index=False)
    # Keep separate summaries per family. For invariant edges positive measures drift, not accuracy.
    stats = d.groupby(['split', 'family', 'edge', 'task', 'expected_change']).agg(
        pairs=('delta', 'size'), positive=('positive', 'sum'), negative=('negative', 'sum'),
        near_zero=('near_zero', 'sum'), mean_delta=('delta', 'mean'), median_delta=('delta', 'median'),
        mean_abs_delta=('abs_delta', 'mean'), same=('same_answer', 'sum'),
        same_positive=('same_positive', 'sum'), both_correct=('pair_correct', 'mean'))
    # Both focal variables and all wording variants travel with their block.
    rng = np.random.default_rng(42)
    intervals = []
    for (split, family), frame in d.groupby(['split', 'family']):
        blocks = sorted(frame.block_id.unique())
        draws = rng.integers(len(blocks), size=(2000, len(blocks)))
        for (edge, task), subset in frame.groupby(['edge', 'task']):
            groups = subset.groupby('block_id')
            if len(blocks) != 36 or len(groups) != len(blocks) or not groups.size().eq(2).all():
                raise ValueError(f'Incomplete blocks for {family}/{task}/{edge}')
            values = groups[['delta', 'positive']].mean().loc[blocks].to_numpy()
            low, high = np.quantile(values[draws].mean(axis=1), [.025, .975], axis=0)
            intervals.append(dict(split=split, family=family, edge=edge, task=task,
                                  mean_delta_lo=low[0], mean_delta_hi=high[0],
                                  positive_rate_lo=low[1], positive_rate_hi=high[1]))
    stats.reset_index().merge(pd.DataFrame(intervals), on=['split', 'family', 'edge', 'task'],
                              validate='one_to_one').to_csv(root / f'{prefix}_margin_summary.csv', index=False)


def report(raw, root, name, revision):
    if set(raw.model_id) != {name} or set(raw.model_revision) != {revision}:
        raise ValueError('Mixed model sources')
    if not np.array_equal(raw.logp_A - raw.logp_B, raw.margin_AminusB):
        raise ValueError('Invalid stored margin')
    p = paired(raw)
    if len(p) != 1152 * len(ASK) or set(p.task) != set(ASK):
        raise ValueError('Incomplete score matrix')
    p['model_id'], p['model_revision'] = name, revision
    p.to_parquet(root / 'paired.parquet', index=False)
    p.assign(yes=p.pred_yes == 1, tie=p.pred_yes < 0).groupby(
        ['split', 'family', 'variant', 'task']).agg(
            n=('gold', 'size'), yes_rate=('yes', 'mean'), ties=('tie', 'sum'),
            correct=('correct', 'mean'), mean_score=('score', 'mean'),
            mapping_agreement=('enc_agree', 'mean')).to_csv(root / 'by_state.csv')
    # Every pair is one positive and one negative for the label being queried.
    result = []
    for task, (label, _) in ASK.items():
        edge = 'F' if label == 'N' else label
        g = p[(p.task == task) & p.variant.isin(EDGES[edge])]
        for (s, f), a in g.groupby(['split', 'family']):
            if len(a) != 144 or a.gold.sum() != 72:
                raise ValueError('Unbalanced diagnostic')
            result.append(dict(split=s, family=f, task=task, edge=edge, n=len(a),
                               BA=a.correct.mean(), ties=(a.pred_yes < 0).sum(),
                               mapping_agreement=a.enc_agree.mean()))
    pd.DataFrame(result).to_csv(root / 'balanced.csv', index=False)
    write_margins(p, root, 'controls')
    w = p.pivot(index=['split', 'family', 'program_id', 'variant'], columns='task', values='pred_yes')
    checks = []
    for x, y, invert in [('QF', 'QLEAK', False), ('QINV', 'QN', False),
                         ('QF', 'QINV', True), ('QLEAK', 'QN', True), ('QF', 'QN', True)]:
        valid = (w[x] >= 0) & (w[y] >= 0)
        agree = valid & (w[x] == (1 - w[y] if invert else w[y]))
        checks.append(pd.DataFrame(dict(valid=valid, consistent=agree)).groupby(
            level=['split', 'family', 'variant']).agg(n=('valid', 'size'), valid=('valid', 'sum'),
            consistency=('consistent', 'mean')).reset_index().assign(first=x, second=y))
    pd.concat(checks).to_csv(root / 'wording.csv', index=False)


def original_scores(archive, key, original, output):
    """Recompute, don't re-infer, old A/B comparisons for this checkpoint."""
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read(f'{key}/manifest.json'))
        if manifest['programs_sha256'] != DATA_SHA or (manifest['model_id'], manifest['revision']) != MODELS[key]:
            raise ValueError('Previous direct run does not match')
        frames = []
        for split in ('dev', 'test'):
            path = f'{split}_behavior.parquet'
            payload = z.read(f'{key}/{path}')
            if hashlib.sha256(payload).hexdigest() != manifest['files'][path]:
                raise ValueError(f'Corrupt previous score file: {path}')
            raw = pd.read_parquet(io.BytesIO(payload))
            p, _ = aggregate(raw, [r for r in original if r['split'] == split], key)
            frames.append(p)
    write_margins(pd.concat(frames), output, 'original', legacy=True)
