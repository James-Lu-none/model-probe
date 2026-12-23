"""Matched L/S/F controls and hidden-state collection on the already evaluated T1-T8 pilot."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import lsf_behavior as behavior
import lsf_controls as controls
from direct_followup import MODELS, DATA_SHA
from experiment import atomic_json, atomic_text, check_data, load_config, require_test_lock, sha256
from prompts import MAPPINGS, encode_with_boundary, user_message

SUPPORTED = ('qwen32', 'qwen72')


def load_checkpoint(parent, root, key):
    name, revision = MODELS[key]
    if key == 'qwen72':
        from sharded_truth_model import load_sharded_truth_model
        ctx, tok, model = load_sharded_truth_model(parent, root, name, revision, 2, 74)
    else:
        from truth_table_diagnostic import load_truth_model, setup_model
        ctx = setup_model(parent, root, name, revision)
        tok, model = load_truth_model(ctx)
    env = json.loads((ctx / 'environment.json').read_text())
    if (env['model_id'], env['model_revision'], env['tokenizer_revision'], env['dtype_used']) != (
            name, revision, revision, 'bfloat16'):
        raise ValueError('Unexpected checkpoint')
    return tok, model


def prefix(tok, r):
    # Include real question suffixes when tokenizing to detect boundary merges.
    if r['variant'] in ('A', 'B'):
        messages = (user_message(r['source'], task, name, mapping)
                    for task in ('QS', 'QF', 'QN') for name in ('x', 'y', 'z') for mapping in MAPPINGS)
    else:
        messages = (controls.message(r, task, mapping) for task in controls.ASK for mapping in MAPPINGS)
    common = None
    examples = []
    for msg in messages:
        text = tok.apply_chat_template([{'role': 'user', 'content': msg}], tokenize=False,
                                       add_generation_prompt=True)
        ids, pos, merged, offsets = encode_with_boundary(tok, text)
        if common is None:
            common = ids[:pos + 1]
            meta = dict(program_id=r['program_id'], position=pos, offset=offsets[pos],
                        token_id=ids[pos], merged=merged)
        if ids[:pos + 1] != common:
            raise ValueError(f"Question-dependent prefix in {r['program_id']}")
        examples.append(ids)
    return common, meta, [examples[0], examples[-1]]


def capture_all(rows, root, tok, model):
    import torch
    from model_run import Capture

    cap = Capture(model)
    L, d = cap.n_layers, model.config.hidden_size
    if L != model.config.num_hidden_layers:
        raise ValueError('Layer count mismatch')
    def read(ids, pos):
        cap.buf.clear()
        cap.pos = pos
        cap.active = True
        try:
            ts = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
            # Hooks on individual blocks copy only the requested position, even across devices.
            model.model(input_ids=ts, use_cache=False)
        finally:
            cap.active = False
        a = cap.stack()
        if a.shape != (L+2, d) or not np.isfinite(a).all():
            raise ValueError('Invalid activation')
        return a

    readouts, checks = [], {}
    try:
        hidden = np.lib.format.open_memmap(root / 'hidden.npy', mode='w+', dtype=np.float32,
                                           shape=(len(rows), L+2, d))
        with torch.inference_mode():
            for i, row in enumerate(rows):
                ids, meta, suffixes = prefix(tok, row)
                pos = meta['position']
                if len(ids) > model.config.max_position_embeddings:
                    raise ValueError('Prompt too long')
                a = read(ids, pos)
                tag = row['family'] + ('-original' if row['variant'] in ('A', 'B') else '-controls')
                if row['split'] == 'train' and tag not in checks:
                    norm = np.maximum(np.linalg.norm(a, axis=1), 1e-8)
                    error = max(float(np.max(np.linalg.norm(read(full, pos)-a, axis=1)/norm))
                                for full in suffixes)
                    if error > 0.05:
                        raise ValueError(f'Prefix versus full prompt mismatch: {error}')
                    checks[tag] = error
                hidden[i] = a
                readouts.append(meta)
                if i % 100 == 0:
                    print(f'Prefix states: {i}/{len(rows)}', flush=True)
        hidden.flush()
        atomic_json(root / 'readouts.json', readouts)
        atomic_json(root / 'layers.json', dict(embedding=0, blocks=[1, L], final_norm=L+1,
                                               hidden_size=d, shape=list(hidden.shape), checks=checks))
    finally:
        for handle in cap.handles:
            handle.remove()


def collect(parent, archive, root, key):
    check_data(parent)
    require_test_lock(parent)
    cfg = load_config(parent)['model']
    if (cfg['device'], cfg['dtype']) != ('cuda', 'bfloat16') or sha256(parent/'programs.jsonl') != DATA_SHA:
        raise ValueError('Expected original locked CUDA BF16 pilot')
    original = [json.loads(line) for line in (parent/'programs.jsonl').read_text().splitlines()]
    controls_only = list(controls.generate(original))
    audit = controls.audit(controls_only)
    rows = [r for r in original if r['variant'] in ('A', 'B')] + controls_only
    name, rev = MODELS[key]
    root.mkdir(parents=True, exist_ok=False)
    atomic_json(root/'audit.json', audit)
    atomic_text(root/'inputs.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))
    behavior.original_scores(archive, key, original, root)
    from truth_cell_scores import encode_question, score_candidates

    tok, model = load_checkpoint(parent, root, key)
    capture_all(rows, root, tok, model)
    scored = [r for r in controls_only if r['split'] in ('dev', 'test')]
    raw = []
    for i in range(0, len(scored), 12):
        raw.extend(behavior.ask(scored[i:i+12], tok, model, encode_question, score_candidates))
        if i % 120 == 0:
            print(f'Control answers: {len(raw)}/{len(scored)*12}', flush=True)
    frame = pd.DataFrame(raw).assign(model_id=name, model_revision=rev)
    frame.to_parquet(root/'raw.parquet', index=False)
    behavior.report(frame, root, name, rev)
    atomic_json(root/'collection.json', dict(
        design=controls.DESIGN, model_key=key, model_id=name, revision=rev, direct_zip_sha256=sha256(archive),
        parent_programs_sha256=DATA_SHA, parent_lock_sha256=sha256(parent/'locked_config.yaml'),
        files={str(p.relative_to(root)): sha256(p) for p in root.rglob('*') if p.is_file()},
        sources={p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}))


def probe(root):
    import lsf_probes
    meta = json.loads((root/'collection.json').read_text())
    if meta.get('design') != controls.DESIGN:
        raise ValueError('This probe requires a fresh matched-RHS collection, not legacy hidden states')
    if (meta['model_id'], meta['revision']) != MODELS[meta['model_key']]:
        raise ValueError('Invalid model metadata')
    for name, digest in meta['files'].items():
        if sha256(root/name) != digest:
            raise ValueError(f'Changed collection: {name}')
    for name, digest in meta['sources'].items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError(f'Source differs from collection: {name}')
    rows = [json.loads(line) for line in (root/'inputs.jsonl').read_text().splitlines()]
    if [r['program_id'] for r in rows] != [r['program_id'] for r in json.loads((root/'readouts.json').read_text())]:
        raise ValueError('Activation order mismatch')
    hidden = np.load(root/'hidden.npy', mmap_mode='r')
    if list(hidden.shape) != json.loads((root/'layers.json').read_text())['shape']:
        raise ValueError('Layer dimension mismatch')
    out = root/'probes'
    out.mkdir(exist_ok=False)
    lsf_probes.run(rows, hidden, out)
    atomic_json(out/'manifest.json', dict(collection_sha256=sha256(root/'collection.json'),
                                          files={p.name: sha256(p) for p in out.iterdir()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    cmd = sub.add_parser('collect')
    cmd.add_argument('--model', choices=SUPPORTED, required=True)
    cmd.add_argument('--parent', type=Path, required=True)
    cmd.add_argument('--direct-zip', type=Path, required=True)
    cmd.add_argument('--output', type=Path, required=True)
    sub.add_parser('probe').add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'collect':
        collect(args.parent, args.direct_zip, args.output, args.model)
    else:
        probe(args.run)


if __name__ == '__main__':
    main()
