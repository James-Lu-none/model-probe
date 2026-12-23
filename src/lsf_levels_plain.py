"""Behaviour-only rerun of LSF Levels 1 with plain question wording.

Same items (lsf_levels.generate), same prompt prefix, chat template, A/B forced choice
and paired scoring as lsf_levels_run. Only the question sentence changes. L panel is
not asked (QL unchanged and out of scope). No hidden states are collected.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_metrics import paired, ba
from experiment import atomic_json, atomic_text, load_config, sha256
from lsf_levels import DESIGN as LEVELS_DESIGN, generate, dump
from lsf_run import load_checkpoint, MODELS, SUPPORTED
from prompts import MAPPINGS, PREFIX, CANDIDATES

DESIGN = 'lsf-levels-1-plain-q1'
LEVELS_SHA = '1542673183779703a8cf48bf9273bbcf3a0d7ceda67f16a894f54c0981ad054f'
PLAIN = {
    'QF': ('F', 'With the other inputs fixed, can changing {name} change the return value?'),
    'QN': ('N', 'With the other inputs fixed, does the return value always stay the same when {name} changes?'),
    'QS': ('S', 'Is {name} used in computing the return value, even if it has no effect?'),
}
PANEL_TASKS = {'F': ('QF', 'QN'), 'S': ('QS',), 'easy': ('QF',)}


def message(row, task, mapping):
    return PREFIX.format(source=row['source']) + '\n' + PLAIN[task][1].format(name=row['target']) + '\n' + MAPPINGS[mapping]


def questions(rows):
    for r in rows:
        for q in PANEL_TASKS.get(r['panel'], ()):
            for mp in MAPPINGS:
                yield r, q, mp, message(r, q, mp)


def answer(rows, tok, model, encode, score, batch_size=32):
    batch = []
    def run():
        encoded = [encode(tok, s, CANDIDATES) for *_, s in batch]
        for (r, q, m, _), (_, ids), v in zip(batch, encoded, score(model, encoded, 1), strict=True):
            yield dict(program_id=r['program_id'], block_id=r['block_id'], slot=r['slot'],
                       variant=r['variant'], family=r['family'], split=r['split'],
                       queried_input=r['target'], gold=r[PLAIN[q][0]], task=q, answer_mapping=m,
                       token_ids_A=ids['A'], token_ids_B=ids['B'],
                       logp_A=v['A'], logp_B=v['B'], margin_AminusB=v['A'] - v['B'])
    for req in questions(rows):
        batch.append(req)
        if len(batch) == batch_size:
            yield from run()
            batch.clear()
    if batch:
        yield from run()


def expected_items(rows):
    return sum(len(PANEL_TASKS.get(r['panel'], ())) for r in rows)


def report(rows, raw, out):
    meta = pd.DataFrame(rows)[['program_id', 'source_id', 'panel', 'level', 'within', 'context']]
    scores = paired(raw).merge(meta, on='program_id', validate='many_to_one')
    if len(scores) != expected_items(rows):
        raise ValueError('incomplete answers')
    scores.to_parquet(out / 'paired.parquet', index=False)
    records = []
    for (panel, level, task, family), g in scores.groupby(['panel', 'level', 'task', 'family']):
        both = np.nan
        if panel == 'F':
            both = g.groupby('source_id').correct.min().mean()
        records.append(dict(panel=panel, level=level, task=task, family=family, n=len(g),
                            accuracy=g.correct.mean(), BA=ba(g), ties=int((g.pred_yes == -1).sum()),
                            yes_rate=(g.pred_yes == 1).mean(), enc_agree=g.enc_agree.mean(),
                            both_targets_correct=both))
    pd.DataFrame(records).to_csv(out / 'behavior.csv', index=False)
    return scores


def collect(parent, root, key):
    if any(load_config(parent)['model'][k] != v for k, v in [('device', 'cuda'), ('dtype', 'bfloat16')]):
        raise ValueError('Expected original CUDA BF16 config')
    rows = generate()
    data = dump(rows)
    if hashlib.sha256(data.encode()).hexdigest() != LEVELS_SHA:
        raise ValueError('LSF Levels 1 items changed')
    root.mkdir(parents=True, exist_ok=False)
    atomic_text(root / 'inputs.jsonl', data)
    atomic_json(root / 'questions.json', dict(design=DESIGN, items_design=LEVELS_DESIGN, items_sha256=LEVELS_SHA,
                                              questions={k: dict(gold=v[0], text=v[1]) for k, v in PLAIN.items()},
                                              panel_tasks=PANEL_TASKS, mappings=MAPPINGS))
    from truth_cell_scores import encode_question, score_candidates
    tok, model = load_checkpoint(parent, root, key)
    raw = pd.DataFrame(answer(rows, tok, model, encode_question, score_candidates))
    if len(raw) != 2 * expected_items(rows):
        raise ValueError('raw count')
    raw.to_parquet(root / 'raw.parquet', index=False)
    report(rows, raw, root)
    atomic_json(root / 'collection.json', dict(
        design=DESIGN, model_key=key, checkpoint=list(MODELS[key]),
        files={str(p.relative_to(root)): sha256(p) for p in root.rglob('*') if p.is_file()},
        sources={p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parent', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--model', required=True, choices=SUPPORTED)
    a = ap.parse_args()
    collect(a.parent, a.output, a.model)
