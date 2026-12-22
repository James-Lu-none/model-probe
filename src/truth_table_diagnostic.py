"""Ask the frozen pilot model to predict all eight outputs without labels or tools."""
from __future__ import annotations

import argparse
import collections
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from importlib.metadata import version

import pandas as pd
import torch
import yaml
from transformers import AutoModelForCausalLM, GenerationConfig

from experiment import atomic_json, atomic_text, check_data, load_config, require_test_lock, sha256
from model_run import load_model, runtime_packages, snapshot
from programs import ASSIGNMENTS, INPUTS, functional_deps
from prompts import PREFIX


ORDER = tuple(''.join(map(str, assignment)) for assignment in ASSIGNMENTS)
INSTRUCTION = (
    "Compute the return value for each of these eight (x, y, z) settings, in the given order: "
    + ", ".join(ORDER)
    + ". Return exactly one line consisting of the eight output bits in order, with no separators or explanation."
)
MAX_NEW_TOKENS = 32
NATIVE_MISTRAL = 'mistralai/Devstral-Small-2505'


def parse_output(text):
    """Accept bare bits or a line of eight separated bits; no extra text or input tuples."""
    value = text.strip()
    if re.fullmatch(r"[01]{8}", value):
        return value, "strict"
    if re.fullmatch(r"[01](?:[ \t,]+[01]){7}", value):
        return re.sub(r"[ \t,]", "", value), "separated"
    return None, "invalid"


def evaluate(row, text, tokens, direct):
    predicted, fmt = parse_output(text)
    gold = row["truth_table"]
    if not re.fullmatch(r"[01]{8}", gold):
        raise ValueError(f"Invalid gold truth table for {row['program_id']}")
    if functional_deps(gold)[0] != row["F"]:
        raise ValueError(f"Inconsistent gold dependence for {row['program_id']}")
    inferred = functional_deps(predicted)[0] if predicted is not None else None
    queries = []
    for slot in ('u', 'v'):
        name = row['slot_map'][slot]
        index = INPUTS.index(name)
        f = int(row["F"][index])
        n = int(row["N"][index])
        qf, qn = (direct[(row["program_id"], task, name)] for task in ("QF", "QN"))
        if qf[0] != f or qn[0] != n or n != 1 - f:
            raise ValueError(f"Direct-question labels do not match oracle: {row['program_id']} / {name}")
        pred = int(inferred[index]) if inferred is not None else None
        queries.append(dict(slot=slot, input=name, gold_f=f, gold_n=n, predicted_f=pred,
                            predicted_n=None if pred is None else 1 - pred, direct_f=qf[1], direct_n=qn[1]))
    return dict(program_id=row['program_id'], block_id=row['block_id'], split=row['split'],
                family=row['family'], variant=row['variant'], raw_output=text, output_token_ids=tokens,
                format=fmt, predicted=predicted, expected=gold, predicted_f=inferred, expected_f=row['F'],
                correct_bits=sum(a == b for a, b in zip(predicted, gold)) if predicted is not None else 0,
                exact=predicted == gold, queries=queries)


def balanced_accuracy(queries, prediction, gold):
    recalls = []
    for label in (0, 1):
        group = [q for q in queries if q[gold] == label]
        if not group:
            return None
        recalls.append(sum(q[prediction] == label for q in group) / len(group))
    return sum(recalls) / 2


def summarize(rows):
    queries = [q for row in rows for q in row['queries']]
    valid = [row for row in rows if row['predicted'] is not None]
    valid_queries = [q for row in valid for q in row['queries']]
    blocks = collections.defaultdict(list)
    for row in rows:
        blocks[row['block_id']].append(row)
    if any(sorted(row['variant'] for row in block) != ['A', 'B'] for block in blocks.values()):
        raise ValueError("Incomplete or duplicate A/B block")
    def pair_correct(pred, gold):
        return sum(all(q[pred] == q[gold] for row in block for q in row['queries']) for block in blocks.values())

    return dict(programs=len(rows), blocks=len(blocks), formats=dict(collections.Counter(r['format'] for r in rows)),
                exact_tables=sum(r['exact'] for r in rows), bit_accuracy=sum(r['correct_bits'] for r in rows) / (8 * len(rows)),
                exact_f_vectors=sum(r['predicted_f'] == r['expected_f'] for r in rows),
                table_f_ba=balanced_accuracy(queries, 'predicted_f', 'gold_f'),
                table_n_ba=balanced_accuracy(queries, 'predicted_n', 'gold_n'),
                table_f_ba_valid_only=balanced_accuracy(valid_queries, 'predicted_f', 'gold_f'),
                direct_f_ba=balanced_accuracy(queries, 'direct_f', 'gold_f'),
                direct_n_ba=balanced_accuracy(queries, 'direct_n', 'gold_n'),
                table_policy_blocks_all4=pair_correct('predicted_n', 'gold_n'),
                direct_policy_blocks_all4=pair_correct('direct_n', 'gold_n'),
                inexact_tables_with_correct_f_vector=sum(
                    r['predicted_f'] == r['expected_f'] and not r['exact'] for r in valid))


def direct_records(parent, splits):
    records = {}
    for split in splits:
        frame = pd.read_parquet(parent / f"{split}_behavior_paired.parquet",
                                columns=["program_id", "task", "queried_input", "gold", "pred_yes"])
        for row in frame.itertuples(index=False):
            key = row.program_id, row.task, row.queried_input
            if key in records:
                raise ValueError(f"Duplicate direct-question record: {key}")
            records[key] = (int(row.gold), int(row.pred_yes))
    return records


class MistralChat:
    """Use the publisher's Tekken chat encoder, with the same user message as Qwen."""
    def __init__(self, path, pad_id):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        self.tokenizer = MistralTokenizer.from_file(str(path))
        self.pad_token_id = pad_id

    def encode(self, messages, device):
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        ids = [self.tokenizer.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=m)])).tokens
               for m in messages]
        width = max(map(len, ids))
        return {'input_ids': torch.tensor([[self.pad_token_id] * (width - len(r)) + r for r in ids], device=device),
                'attention_mask': torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in ids], device=device)}

    def decode(self, tokens, skip_special_tokens):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        if not skip_special_tokens:
            raise ValueError('Truth-table scoring requires stripped control tokens')
        return self.tokenizer.decode(tokens, special_token_policy=SpecialTokenPolicy.IGNORE)


@torch.inference_mode()
def generate(tok, model, rows, batch_size):
    native = isinstance(tok, MistralChat)
    if not native:
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            if tok.eos_token_id is None:
                raise ValueError("Tokenizer needs a padding or EOS token")
            tok.pad_token = tok.eos_token
    config = GenerationConfig(do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                              eos_token_id=model.generation_config.eos_token_id, pad_token_id=tok.pad_token_id)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        messages = [PREFIX.format(source=r['source']) + "\n" + INSTRUCTION for r in batch]
        if native:
            encoded = tok.encode(messages, model.device)
        else:
            prompts = [tok.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                              add_generation_prompt=True) for message in messages]
            encoded = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        width = encoded['input_ids'].shape[1]
        if width + MAX_NEW_TOKENS > model.config.max_position_embeddings:
            raise ValueError("Truth-table prompt exceeds context")
        tokens = model.generate(**encoded, generation_config=config)[:, width:].cpu().tolist()
        for row, seq in zip(batch, tokens, strict=True):
            yield row, tok.decode(seq, skip_special_tokens=True), seq
        completed = start + len(batch)
        if completed % 72 == 0 or completed == len(rows):
            print(f'Truth tables generated: {completed}/{len(rows)}', flush=True)


def setup_model(parent, output, identifier, revision):
    if identifier is None:
        return parent
    settings = load_config(parent)
    settings['model'].update(id=identifier, revision=revision)
    context = output / 'model_context'
    context.mkdir()
    atomic_text(context / 'config.yaml', yaml.safe_dump(settings, sort_keys=False))
    if identifier != NATIVE_MISTRAL:
        subprocess.run([sys.executable, str(Path(__file__).with_name('env_info.py')), str(context)], check=True)
    return context


def load_truth_model(context):
    config = load_config(context)
    settings = config['model']
    if settings['id'] != NATIVE_MISTRAL:
        return load_model(context)
    path = snapshot(config)
    torch.set_num_threads(settings['threads'])
    torch.manual_seed(config['seed'])
    if (settings['device'] != 'cuda' or settings['dtype'] != 'bfloat16'
            or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('Devstral comparison requires the same CUDA BF16 setting as Qwen')
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={'': 'cuda'},
                                                 local_files_only=True, use_safetensors=True, trust_remote_code=False)
    if model.dtype != torch.bfloat16 or model.device.type != 'cuda':
        raise ValueError('Devstral did not load with the registered device and precision')
    model.eval()
    model.requires_grad_(False)
    eos = model.generation_config.eos_token_id
    if eos is None:
        raise ValueError('Devstral generation config has no EOS token')
    pad = eos[0] if isinstance(eos, list) else eos
    tokenizer = MistralChat(path / 'tekken.json', pad)
    atomic_json(context / 'environment.json', dict(model_id=settings['id'], model_revision=path.name,
                tokenizer_revision=path.name, tokenizer_sha256=sha256(path / 'tekken.json'),
                prompt_adapter='Official mistral-common chat encoder with user message only', dtype_used=settings['dtype'],
                device=settings['device'], gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                host=platform.node(), packages={**runtime_packages(), 'mistral-common': version('mistral-common')},
                torch_threads=settings['threads'], seed=config['seed'], slurm_job_id=os.environ.get('SLURM_JOB_ID')))
    return tokenizer, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--model-id", help="Optional alternate model, using the same prompt, dtype and input programs")
    parser.add_argument("--revision", help="Exact 40-character revision of the alternate model")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if (args.model_id is None) != (args.revision is None) or (args.revision and not re.fullmatch(r'[0-9a-f]{40}', args.revision)):
        parser.error("--model-id and a full 40-character --revision must be specified together")
    parent = args.parent
    check_data(parent)
    require_test_lock(parent)
    rows = [r for r in map(json.loads, (parent / 'programs.jsonl').read_text().splitlines())
            if r['split'] in ('dev', 'test') and r['variant'] in ('A', 'B')]
    split_counts = collections.Counter(r['split'] for r in rows)
    if split_counts != {'dev': 144, 'test': 144} or len({r['program_id'] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected counts or duplicate program IDs: {split_counts}")
    direct = direct_records(parent, split_counts)
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    context = setup_model(parent, args.output, args.model_id, args.revision)
    tok, model = load_truth_model(context)
    scores = [evaluate(row, text, tokens, direct) for row, text, tokens in generate(tok, model, rows, args.batch_size)]
    if len(scores) != len(rows):
        raise ValueError("Model returned a different number of answers than prompts")
    stats = {split: {'all': summarize([r for r in scores if r['split'] == split]),
                    'families': {family: summarize([r for r in scores if r['family'] == family])
                                 for family in sorted({r['family'] for r in scores if r['split'] == split})}}
             for split in ('dev', 'test')}
    atomic_text(args.output / 'predictions.jsonl', ''.join(json.dumps(r) + '\n' for r in scores))
    atomic_json(args.output / 'summary.json', dict(
        order=ORDER, instruction=INSTRUCTION, batch_size=args.batch_size, max_new_tokens=MAX_NEW_TOKENS,
        strategy='greedy generation, one prompt per program, no tools or supplied answers',
        scope='Follow-up on the previously evaluated dev/test splits, not a new held-out test',
        scoring='Invalid output counts as wrong in the main metrics; valid-only BA is diagnostic',
        parent_sha256={name: sha256(parent / name) for name in ('programs.jsonl', 'config.yaml', 'environment.json',
                       'locked_config.yaml', 'dev_behavior_paired.parquet', 'test_behavior_paired.parquet')},
        source_sha256=sha256(Path(__file__)), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        environment=json.loads((context / 'environment.json').read_text()),
        model_settings_sha256=sha256(context / 'config.yaml'),
        direct_baseline_model=load_config(parent)['model']['id'],
        seconds=round(time.monotonic() - start, 1), splits=stats))
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == '__main__':
    main()
