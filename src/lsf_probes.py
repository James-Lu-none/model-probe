"""Separate, position-specific linear probes. Freeze all settings before scoring test."""
import ast
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from experiment import atomic_json
from features import var_position_features
from lsf_controls import EDGES
from probes import fit_lr, summarize
from programs import INPUTS

GRID = (0.01, 0.1, 1.0)


def items(rows, task):
    records = []
    for idx, r in enumerate(rows):
        if task == 'original_F':
            if r['variant'] not in ('A', 'B'):
                continue
            targets = [(r['slot_map'][k], int(r['F'][INPUTS.index(r['slot_map'][k])]))
                       for k in ('u', 'v')]
        else:
            if r['variant'] not in EDGES[task]:
                continue
            targets = [(r['target'], r[task])]
        for name, gold in targets:
            records.append(dict(idx=idx, input=name, gold=gold, **{
                k: r[k] for k in ('program_id', 'block_id', 'split', 'variant', 'family')}))
    data = pd.DataFrame(records)
    counts = data.groupby(['split', 'input', 'gold']).size()
    if len(counts) != 18 or any(n != (96 if s == 'train' else 48) for (s, _, _), n in counts.items()):
        raise ValueError(f'Invalid {task} samples: {counts}')
    return data


def syntax(source):
    """Counts and def-use distances from return, including multiple assignments."""
    body = ast.parse(source).body[0].body
    defs = {s.targets[0].id: s.value for s in body if isinstance(s, ast.Assign)}
    features = Counter(type(node).__name__ for s in body for node in ast.walk(s))
    features.update({f'pos{i}': n for i, n in enumerate(var_position_features(source))})

    def visit(node, depth):
        if isinstance(node, ast.Name):
            if node.id in defs:
                visit(defs[node.id], depth + 1)
            else:
                features[f'path_{node.id}_{depth}'] += 1
        else:
            for child in ast.iter_child_nodes(node):
                visit(child, depth + 1)
    visit(body[-1].value, 0)
    return dict(features)


def baselines(rows, data):
    ids = np.unique(data.idx)
    train = {i for i in ids if rows[i]['split'] == 'train'}
    active = set(ids)
    corpus = [r['source'] if i in active else '' for i, r in enumerate(rows)]
    tf = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), lowercase=False)
    text = tf.fit([corpus[i] for i in sorted(train)]).transform(corpus)
    counts = [syntax(x) if x else {} for x in corpus]
    vec = DictVectorizer().fit([counts[i] for i in sorted(train)])
    struct = vec.transform(counts)
    struct = StandardScaler(with_mean=False).fit(struct[sorted(train)]).transform(struct)
    return dict(text=text, structure=struct, combined=sp.hstack([text, struct], format='csr'))


def predict(data, X, c, split, flips=None):
    outputs = []
    for name in INPUTS:
        tr = data[(data.input == name) & (data.split == 'train')]
        ev = data[(data.input == name) & (data.split == split)].copy()
        y = tr.gold.to_numpy()
        if flips is not None:
            y = y ^ tr.block_id.map(flips).to_numpy(dtype=int)
        clf = fit_lr(X[tr.idx.to_numpy()], y, c)
        ev['score'] = clf.decision_function(X[ev.idx.to_numpy()])
        ev['pred'] = (ev.score > 0).astype(int)
        outputs.append(ev)
    return pd.concat(outputs, ignore_index=True)


def run(rows, hidden, out, grid=GRID, shuffles=20):
    if len(rows) != len(hidden) or hidden.ndim != 3:
        raise ValueError('Hidden state rows do not match the dataset')
    tasks = {k: items(rows, k) for k in ('original_F', *EDGES)}
    train = np.array([r['split'] == 'train' for r in rows])
    bases = {k: baselines(rows, data) for k, data in tasks.items()}

    def layer_x(layer):
        # Read one layer at a time. Fit each task's scaler only to its train inputs.
        h = np.asarray(hidden[:, layer, :], dtype='float64')
        if not np.isfinite(h).all():
            raise ValueError('Non-finite hidden activation')
        return h

    def scaled(task, h):
        ids = np.unique(tasks[task].idx)
        return StandardScaler().fit(h[ids[train[ids]]]).transform(h)

    history = []
    def sweep(task, kind, X, layer=-1):
        for c in grid:
            scores = summarize(predict(tasks[task], X, c, 'dev'))
            history.append(dict(task=task, kind=kind, layer=layer, C=c, BA=scores['mean']['BA'],
                                AUROC=scores['mean']['AUROC'], T5=scores['T5']['BA'], T6=scores['T6']['BA']))

    for task in tasks:
        for kind, X in bases[task].items():
            sweep(task, kind, X)
    for layer in range(hidden.shape[1]):
        h = layer_x(layer)
        for task in tasks:
            sweep(task, 'hidden', scaled(task, h), layer)
        print(f'Dev layer {layer}/{hidden.shape[1]-1}', flush=True)

    lock = {}
    for task in tasks:
        def best(kinds):
            return min((r for r in history if r['task'] == task and r['kind'] in kinds),
                       key=lambda r: (-round(r['BA'], 10), r['layer'], r['C'], r['kind']))
        chosen = best(['hidden'])
        layer = chosen['layer']
        X = scaled(task, layer_x(layer))
        sweep(task, 'combined+hidden', sp.hstack([bases[task]['combined'], X], format='csr'), layer)
        lock[task] = dict(H=chosen, B_star=best(bases[task]), B=best(['combined']),
                          BH=best(['combined+hidden']), embedding=best_embedding(history, task))
    pd.DataFrame(history).to_csv(out / 'dev_layers.csv', index=False)
    atomic_json(out / 'selection.json', lock)

    scores, predictions = [], []
    for task, data in tasks.items():
        X = scaled(task, layer_x(lock[task]['H']['layer']))
        matrices = dict(bases[task], hidden=X, embedding=scaled(task, layer_x(0)))
        matrices['combined+hidden'] = sp.hstack([bases[task]['combined'], X], format='csr')
        blocks = sorted(data.loc[data.split == 'train', 'block_id'].unique())
        def record(kind, spec, flips=None):
            for split in ('dev', 'test'):
                d = predict(data, matrices[spec['kind']], spec['C'], split, flips)
                if flips is None:
                    predictions.append(d.assign(task=task, predictor=kind))
                for family, stats in summarize(d).items():
                    scores.append(dict(task=task, split=split, predictor=kind, family=family, **stats))
        for kind, spec in lock[task].items():
            record(kind, spec)
        for seed in range(shuffles):
            rng = np.random.default_rng(1000 + seed)
            record(f'shuffled_{seed}', lock[task]['H'], dict(zip(blocks, rng.integers(2, size=len(blocks)))))
    detail = pd.concat(predictions, ignore_index=True)
    detail.to_parquet(out / 'probe_predictions.parquet', index=False)
    # Every block is balanced for each participating input. Preserve those pairs in resampling.
    detail['correct'] = (detail.pred == detail.gold).astype(float)
    intervals = []
    rng = np.random.default_rng(42)
    for (split, family), subset in detail.groupby(['split', 'family']):
        blocks = sorted(subset.block_id.unique())
        draws = rng.integers(len(blocks), size=(2000, len(blocks)))
        for task, group in subset.groupby('task'):
            table = group.pivot_table(index='block_id', columns='predictor', values='correct').loc[blocks]
            for a, b in [('H', 'B_star'), ('BH', 'B')]:
                values = (table[a] - table[b]).to_numpy()
                low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
                intervals.append(dict(split=split, family=family, task=task, comparison=f'{a}-{b}',
                                      delta=values.mean(), low=low, high=high, blocks=len(blocks)))
    pd.DataFrame(intervals).to_csv(out / 'paired_deltas.csv', index=False)
    pd.DataFrame(scores).to_csv(out / 'probe_scores.csv', index=False)


def best_embedding(history, task):
    rows = [r for r in history if r['task'] == task and r['kind'] == 'hidden' and r['layer'] == 0]
    return dict(min(rows, key=lambda r: (-r['BA'], r['C'])), kind='embedding')
