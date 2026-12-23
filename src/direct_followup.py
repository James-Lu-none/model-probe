"""Score the three original direct questions on a pinned checkpoint, without probes."""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from behavior_metrics import (bootstrap, confusion_tables, intervention_candidates,
                              metrics_for, paired)
from experiment import (atomic_json, check_data, load_config, require_test_lock,
                        sha256)
from programs import INPUTS
from prompts import CANDIDATES, GOLD_FIELD, MAPPINGS, QUESTIONS, user_message

# Same snapshots as the truth-table comparison. 72B is the general Instruct variant.
MODELS = {
    'qwen7': ('Qwen/Qwen2.5-Coder-7B-Instruct', 'c03e6d358207e414f1eca0bb1891e29f1db0e242'),
    'qwen14': ('Qwen/Qwen2.5-Coder-14B-Instruct', 'aedcc2d42b622764e023cf882b6652e646b95671'),
    'qwen32': ('Qwen/Qwen2.5-Coder-32B-Instruct', '381fc969f78efac66bc87ff7ddeadb7e73c218a7'),
    'devstral24': ('mistralai/Devstral-Small-2505', 'c2a9d81a2989af566682b4cecc828c84556076c5'),
    'qwen72': ('Qwen/Qwen2.5-72B-Instruct', '495f39366efef23836d0cfae4fbe635880d2be31'),
}
DATA_SHA = 'a88aad181b6b6221e85e7090aec5cd819274473f112126d840dddd8578c6828c'


def questions(rows):
    for row in rows:
        slots = {name: slot for slot, name in row['slot_map'].items()}
        for task in QUESTIONS:
            for i, name in enumerate(INPUTS):
                for mapping in MAPPINGS:
                    meta = {k: row[k] for k in ('program_id', 'block_id', 'family', 'split', 'variant')}
                    meta.update(task=task, queried_input=name, slot=slots[name],
                                answer_mapping=mapping, gold=int(row[GOLD_FIELD[task]][i]))
                    yield meta, user_message(row['source'], task, name, mapping)


def infer(rows, tok, model, batch, key, encode, score):
    # Keep the candidate scores and their actual token IDs, never read parent predictions.
    items = list(questions(rows))
    prompts = [encode(tok, text, CANDIDATES) for _, text in items]
    scores = score(model, prompts, batch)
    name, revision = MODELS[key]
    for (meta, _), (_, ids), lp in zip(items, prompts, scores, strict=True):
        yield dict(meta, model_id=name, model_revision=revision,
                   token_ids_A=ids['A'], token_ids_B=ids['B'],
                   logp_A=lp['A'], logp_B=lp['B'], margin_AminusB=lp['A'] - lp['B'])


def aggregate(raw, rows, key):
    name, rev = MODELS[key]
    if set(raw.model_id) != {name} or set(raw.model_revision) != {rev}:
        raise ValueError('Checkpoint mismatch in direct predictions')
    if len(rows) != 288 or len(raw) != 5184 or len({r['program_id'] for r in rows}) != 288:
        raise ValueError('Expected 288 programs and 5184 direct prompts per split')
    if not (raw.logp_A - raw.logp_B).equals(raw.margin_AminusB):
        raise ValueError('Stored score disagrees with candidate log probabilities')
    expected = pd.DataFrame([meta for meta, _ in questions(rows)])
    keys = list(expected.columns)
    if not raw[keys].sort_values(keys).reset_index(drop=True).equals(expected.sort_values(keys).reset_index(drop=True)):
        raise ValueError('Question coverage, mapping or label mismatch')
    p = paired(raw)
    p['model_id'], p['model_revision'] = name, rev
    results = []
    for family, group in [('all', p), *p.groupby('family')]:
        metrics = metrics_for(group)
        if family == 'all' and (metrics['policy_pair_n_blocks'] != 72 or
                                any(metrics[k + '_n'] != 288 for k in ('QS_struct', 'QF_main', 'QN_main'))):
            raise ValueError('Invalid main evaluation subsets')
        results.append(dict(model_id=name, model_revision=rev, split=rows[0]['split'],
                            family=family, **metrics))
    return p, results


def evaluate_split(rows, tok, model, batch, key, output, encode, score):
    split = rows[0]['split']
    records = []
    for i in range(0, len(rows), 12):
        records.extend(infer(rows[i:i+12], tok, model, batch, key, encode, score))
        print(f'{key} {split}: {len(records)}/5184', flush=True)
    raw = pd.DataFrame(records)
    p, metrics = aggregate(raw, rows, key)
    raw.to_parquet(output / f'{split}_behavior.parquet', index=False)
    p.to_parquet(output / f'{split}_behavior_paired.parquet', index=False)
    atomic_json(output / f'{split}_confusion.json', confusion_tables(p))
    atomic_json(output / f'{split}_intervention_candidates.json', intervention_candidates(p))
    bootstrap(p).to_parquet(output / f'{split}_bootstrap.parquet', index=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True, help='Locked original CUDA BF16 pilot')
    parser.add_argument('--output', type=Path, required=True, help='New directory for one checkpoint')
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--batch-size', type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    parent, output, key = args.parent, args.output, args.model
    check_data(parent)
    require_test_lock(parent)
    config = load_config(parent)
    if (config['model']['device'], config['model']['dtype']) != ('cuda', 'bfloat16'):
        parser.error('Use the locked CUDA BF16 comparison parent')
    if sha256(parent / 'programs.jsonl') != DATA_SHA:
        parser.error('Unexpected programs, use the original comparison dataset')
    programs = [json.loads(line) for line in (parent / 'programs.jsonl').read_text().splitlines()]
    from truth_cell_scores import encode_question, score_candidates
    from truth_table_diagnostic import load_truth_model, setup_model

    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    name, rev = MODELS[key]
    if key == 'qwen72':
        from sharded_truth_model import load_sharded_truth_model
        ctx, tok, model = load_sharded_truth_model(parent, output, name, rev, 2, 74)
    else:
        ctx = setup_model(parent, output, name, rev)
        tok, model = load_truth_model(ctx)
    env = json.loads((ctx / 'environment.json').read_text())
    if (env['model_id'], env['model_revision'], env['tokenizer_revision'], env['dtype_used']) != (
            name, rev, rev, 'bfloat16'):
        raise ValueError('Wrong model, tokenizer or precision')
    train = [next(r for r in programs if r['family'] == f'T{i}' and r['variant'] == 'A') for i in range(1, 5)]
    def run_smoke(batch):
        return list(infer(train, tok, model, batch, key, encode_question, score_candidates))
    smoke = run_smoke(1)
    smoke_info = {'n': len(smoke), 'batch_comparison': None}
    if args.batch_size > 1:
        other = run_smoke(args.batch_size)
        diff = max(abs(a[k]-b[k]) for a, b in zip(smoke, other, strict=True) for k in ('logp_A', 'logp_B'))
        flips = int((paired(pd.DataFrame(smoke)).pred_yes != paired(pd.DataFrame(other)).pred_yes).sum())
        smoke_info['batch_comparison'] = dict(max_difference=diff, flips=flips)
        if flips or diff > config['smoke']['bfloat16']['max_logprob_diff']:
            raise ValueError(f'Batch check failed, retry with batch 1 in a new directory: {smoke_info}')
    atomic_json(output / 'smoke.json', smoke_info)
    metrics = []
    for split in ('dev', 'test'):
        rows = [r for r in programs if r['split'] == split]
        metrics.extend(evaluate_split(rows, tok, model, args.batch_size, key, output,
                                      encode_question, score_candidates))
    pd.DataFrame(metrics).to_csv(output / 'direct_by_family.csv', index=False)
    sources = [Path(__file__).with_name(s + '.py') for s in
               ('direct_followup', 'truth_cell_scores', 'truth_table_diagnostic', 'prompts',
                'behavior_metrics', 'model_run', 'sharded_truth_model')]
    atomic_json(output / 'manifest.json', dict(
        model_id=name, revision=rev, batch=args.batch_size, seconds=time.monotonic()-started,
        scope='Direct questions on previously evaluated dev/test families. No probes.',
        programs_sha256=DATA_SHA, parent_lock_sha256=sha256(parent / 'locked_config.yaml'),
        sources={p.name: sha256(p) for p in sources},
        files={str(p.relative_to(output)): sha256(p) for p in output.rglob('*') if p.is_file()}))


if __name__ == '__main__':
    main()
