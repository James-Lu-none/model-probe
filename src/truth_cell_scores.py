"""Infer a truth table from eight independent, forced-choice output questions."""
from __future__ import annotations

import argparse
import collections
import inspect
import json
import math
import os
import re
import time
from pathlib import Path

import torch

from experiment import atomic_json, atomic_text, check_data, load_config, require_test_lock, sha256
from programs import ASSIGNMENTS
from prompts import PREFIX, candidate_ids
from truth_table_diagnostic import MistralChat, ORDER, direct_records, evaluate, load_truth_model, setup_model, summarize


QUESTION = 'For this call, x = {x}, y = {y}, and z = {z}. What integer does the function return? Answer with 0 or 1 only.'
ANSWERS = ('0', '1')


def encode_question(tok, message, answers=ANSWERS):
    """Verify candidate tokens extend the real chat prefix for this model."""
    if isinstance(tok, MistralChat):
        from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        user = UserMessage(content=message)
        prefix = tok.tokenizer.encode_chat_completion(ChatCompletionRequest(messages=[user])).tokens
        candidates = {}
        for answer in answers:
            request = ChatCompletionRequest(messages=[user, AssistantMessage(content=answer, prefix=True)])
            full = tok.tokenizer.encode_chat_completion(request).tokens
            if full[:len(prefix)] != prefix:
                raise ValueError('Devstral answer changes prompt tokenization')
            candidates[answer] = full[len(prefix):]
    else:
        chat = tok.apply_chat_template([{'role': 'user', 'content': message}], tokenize=False,
                                       add_generation_prompt=True)
        prefix = tok(chat, add_special_tokens=False)['input_ids']
        candidates = {answer: candidate_ids(tok, chat, answer) for answer in answers}
    if not prefix or any(not seq or tok.decode(seq, skip_special_tokens=True).strip() != answer
                         for answer, seq in candidates.items()):
        raise ValueError(f'Candidate token sequences do not decode to {answers}: {candidates}')
    if len(candidates) != 2 or candidates[answers[0]] == candidates[answers[1]]:
        raise ValueError('The two answers have identical token sequences')
    return prefix, candidates


@torch.inference_mode()
def score_candidates(model, prompts, batch_size):
    """Sum teacher-forced log P over the complete continuation, without EOS or sampling."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, (prefix, candidates) in enumerate(prompts):
        for label, ids in candidates.items():
            if not prefix or not ids:
                raise ValueError('Prompt and candidate tokens must be nonempty')
            context = tuple(prefix) + tuple(ids[:-1])
            if len(context) + 1 > model.config.max_position_embeddings:
                raise ValueError('Question and answer exceed model context')
            groups[len(context), len(ids)][context].append((i, label, ids))

    result = [dict() for _ in prompts]
    supports_last_logits = 'logits_to_keep' in inspect.signature(model.forward).parameters
    for (_, length), contexts in groups.items():
        items = list(contexts.items())
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            inputs = torch.tensor([context for context, _ in batch], dtype=torch.long, device=model.device)
            kwargs = {'logits_to_keep': length} if supports_last_logits else {}
            logits = model(input_ids=inputs, use_cache=False, **kwargs).logits[:, -length:].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            requests = [(b, i, label, target) for b, (_, mappings) in enumerate(batch)
                        for i, label, target in mappings]
            indexes = torch.tensor([r[0] for r in requests], device=log_probs.device)
            targets = torch.tensor([r[3] for r in requests], device=log_probs.device)
            steps = torch.arange(length, device=log_probs.device)
            values = log_probs[indexes[:, None], steps[None, :], targets].sum(1).tolist()
            for (_, i, label, _), value in zip(requests, values, strict=True):
                if not math.isfinite(value):
                    raise ValueError(f'Nonfinite answer score for question {i}')
                result[i][label] = value
    return result


def reduce_cells(row, cells, direct):
    if [c['input'] for c in cells] != list(ORDER):
        raise ValueError('Cell inputs must appear in truth-table order')
    answer = ''.join(c['prediction'] if c['prediction'] is not None else '?' for c in cells)
    result = evaluate(row, answer, [], direct)
    result['format'] = 'complete' if '?' not in answer else 'tied'
    result['correct_bits'] = sum(c['prediction'] == gold for c, gold in zip(cells, row['truth_table'], strict=True))
    result['cells'] = cells
    return result


def metrics(rows):
    stats = summarize(rows)
    stats['cells'] = 8 * len(rows)
    stats['tied_cells'] = sum(c['prediction'] is None for row in rows for c in row['cells'])
    stats['complete_tables'] = sum(row['predicted'] is not None for row in rows)
    return stats


def smoke_check(tok, model, row, batch_size, tolerance):
    prompts = [encode_question(tok, PREFIX.format(source=row['source']) + '\n' + QUESTION.format(x=x, y=y, z=z))
               for x, y, z in ASSIGNMENTS]
    single = score_candidates(model, prompts, 1)
    batched = score_candidates(model, prompts, batch_size)
    max_diff = max(abs(a[label] - b[label]) for a, b in zip(single, batched, strict=True) for label in ANSWERS)
    if max_diff > tolerance:
        raise ValueError(f'Batched log probability differs from singleton by {max_diff:.4g} > {tolerance}')
    def verdict(lp):
        return (lp['1'] > lp['0']) - (lp['1'] < lp['0'])
    return dict(program_id=row['program_id'], cells=len(prompts), max_abs_logprob_diff=max_diff,
                tolerance=tolerance, changed_verdicts=sum(verdict(a) != verdict(b) for a, b in zip(single, batched)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--model-id')
    parser.add_argument('--revision')
    parser.add_argument('--shard-gpus', type=int, default=1)
    parser.add_argument('--memory-limit-gib', type=int, default=74, help='per-GPU weight-placement limit when sharding')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if (args.model_id is None) != (args.revision is None) or (args.revision and not re.fullmatch(r'[0-9a-f]{40}', args.revision)):
        parser.error('--model-id and a full 40-character --revision are required together')
    if args.shard_gpus < 1 or args.memory_limit_gib < 1:
        parser.error('--shard-gpus and --memory-limit-gib must be positive')
    if args.shard_gpus > 1 and args.model_id is None:
        parser.error('Sharding requires --model-id and --revision')

    parent = args.parent
    check_data(parent)
    require_test_lock(parent)
    programs = list(map(json.loads, (parent / 'programs.jsonl').read_text().splitlines()))
    rows = [r for r in programs if r['split'] in ('dev', 'test') and r['variant'] in ('A', 'B')]
    counts = collections.Counter(r['split'] for r in rows)
    if counts != {'dev': 144, 'test': 144} or len({r['program_id'] for r in rows}) != len(rows):
        raise ValueError(f'Unexpected counts or duplicate program IDs: {counts}')
    direct = direct_records(parent, counts)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    if args.shard_gpus > 1:
        from sharded_truth_model import load_sharded_truth_model
        context, tok, model = load_sharded_truth_model(parent, args.output, args.model_id, args.revision,
                                                      args.shard_gpus, args.memory_limit_gib)
    else:
        context = setup_model(parent, args.output, args.model_id, args.revision)
        tok, model = load_truth_model(context)
    config = load_config(context)
    tolerance = config['smoke'][config['model']['dtype']]['max_logprob_diff']
    smoke = smoke_check(tok, model, next(r for r in programs if r['split'] == 'train'), args.batch_size, tolerance)
    print(f'Cell smoke: {smoke}', flush=True)
    records = []
    candidate_lengths = collections.Counter()
    for split in ('dev', 'test'):
        subset = [r for r in rows if r['split'] == split]
        encoded = [encode_question(tok, PREFIX.format(source=r['source']) + '\n' + QUESTION.format(x=x, y=y, z=z))
                   for r in subset for x, y, z in ASSIGNMENTS]
        for _, candidates in encoded:
            candidate_lengths[tuple(len(candidates[label]) for label in ANSWERS)] += 1
        scores = score_candidates(model, encoded, args.batch_size)
        for i, row in enumerate(subset):
            items = []
            for j, setting in enumerate(ORDER):
                index = 8 * i + j
                lp = scores[index]
                margin = lp['1'] - lp['0']
                items.append(dict(input=setting, prediction='1' if margin > 0 else '0' if margin < 0 else None,
                                  candidate_logprobs=lp, candidate_token_ids=encoded[index][1], margin=margin))
            records.append(reduce_cells(row, items, direct))
        print(f'{split}: scored {len(scores)} independent cells', flush=True)

    stats = {split: {'all': metrics([r for r in records if r['split'] == split]),
                     'families': {family: metrics([r for r in records if r['family'] == family])
                                  for family in sorted({r['family'] for r in records if r['split'] == split})}}
             for split in ('dev', 'test')}
    atomic_text(args.output / 'predictions.jsonl', ''.join(json.dumps(r) + '\n' for r in records))
    atomic_json(args.output / 'summary.json', dict(
        order=ORDER, question=QUESTION, strategy='independent prompts; teacher-forced log probability of 0 versus 1',
        scoring='Tied cells count as wrong for cell accuracy; any tied cell makes the whole table unresolved for Q-F/Q-N',
        batch_size=args.batch_size, smoke=smoke,
        candidate_token_lengths={f'{a},{b}': n for (a, b), n in candidate_lengths.items()},
        scope='Follow-up on previously evaluated dev and test splits',
        parent_sha256={name: sha256(parent / name) for name in ('programs.jsonl', 'config.yaml', 'environment.json',
                       'locked_config.yaml', 'dev_behavior_paired.parquet', 'test_behavior_paired.parquet')},
        source_sha256=sha256(Path(__file__)), environment=json.loads((context / 'environment.json').read_text()),
        model_settings_sha256=sha256(context / 'config.yaml'), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        peak_cuda_bytes={str(i): {'allocated': torch.cuda.max_memory_allocated(i),
                                  'reserved': torch.cuda.max_memory_reserved(i)} for i in range(args.shard_gpus)}
        if args.shard_gpus > 1 else None,
        seconds=round(time.monotonic() - started, 1), splits=stats))
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == '__main__':
    main()
