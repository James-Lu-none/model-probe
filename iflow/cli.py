"""PYTHONPATH=src python -m iflow.cli {audit,freeze,run,analyze}"""
import argparse
from dataclasses import asdict
import fcntl
import json
from pathlib import Path

from adapters.base import tokenizer
from experiment import atomic_json, atomic_text, sha256
from lsf_confirm_data import require
from lsf_confirm_io import ROOT, digest, git, lines, read, seal, unseal
from model_registry import load_suite
from sdc_reason_backend import Backend
from . import analysis, design, reason, shortcuts

MODELS = ('llama70', 'qwen72')
PROTOCOL = dict(version='IF-1', seed=design.SEED, models=list(MODELS), budget=reason.BUDGET,
              limit=reason.LIMIT, batch=reason.BATCH, programs=40, M=400, N=80,
              primary='M natural terminal Yes/No after reasoning. Mapping agreement is a validity gate. '
                      'Scores after the shared pre-final prefix are secondary, never a rescue.',
              hypotheses=['Joint policy interpretation on matched changes',
                          'Higher report-induced harm for changing than preserved policies',
                          'Independent natural target-conditioned dependency conflicts'],
              thresholds=analysis.GATES, qualified='positive net on programs with both code and '
              'all evidence-only judgments correct', N_thresholds=analysis.N_GATES,
              bootstrap=dict(draws=10000, seed=design.SEED+1),
              rule='Predeclared feasibility screens, not evidence against a fixed source preference.')


def identity(model):
    require(model in MODELS, 'wrong model')
    require(not git('status', '--porcelain', '--', 'src', 'configs', 'iflow'), 'dirty source')
    files = [p for folder in ['src', 'iflow'] for p in sorted((ROOT/folder).rglob('*.py'))]
    files.extend(ROOT/'configs'/s for s in ('models.yaml', 'lsf_confirm.yaml'))
    return dict(model=model, commit=git('rev-parse', 'HEAD'), spec=asdict(load_suite().models[model]),
                sources={str(p.relative_to(ROOT)):sha256(p) for p in files}, protocol=PROTOCOL)


def audit(rows):
    out = design.audit(rows)
    out['shortcuts'] = shortcuts.evaluate(rows)
    return out


def freeze(root, model):
    binding = identity(model)
    rows = design.generate()
    info = audit(rows)
    spec = load_suite().models[model]
    tok, _, runtime = tokenizer(spec)
    require(runtime['tokenizer_revision'] == spec.revision, 'unexpected snapshot')
    jobs = list(reason.plans(tok, rows))
    require(len(jobs) == 480, 'bad plan')
    root.mkdir(parents=True, exist_ok=False)
    for name, records in [('programs', rows), ('plans', jobs)]:
        atomic_text(root/(name+'.jsonl'), lines(records))
    atomic_json(root/'audit.json', info)
    seal(root, dict(**binding, runtime=runtime,
                   files={p.name:sha256(p) for p in sorted(root.iterdir())}))
    print(model, 'FROZEN', root)


def inputs(root):
    checksum, manifest = unseal(root)
    require(all(manifest[k] == v for k, v in identity(manifest['model']).items()), 'provenance drift')
    for name, h in manifest['files'].items():
        require(sha256(root/name) == h, 'modified '+name)
    rows = design.generate()
    require(lines(rows) == (root/'programs.jsonl').read_text(), 'generator drift')
    jobs = [json.loads(line) for line in (root/'plans.jsonl').read_text().splitlines()]
    require(len(jobs) == 480, 'plan length')
    return checksum, manifest, rows, jobs


def collect_group(root, mode, plans, rows, checksum, acquire):
    expected = PROTOCOL[mode]
    directory = root/'raw'/mode
    boundary = root/(mode+'.sha256')
    writing = bool(acquire and not boundary.exists())
    if writing:
        directory.mkdir(parents=True, exist_ok=True)
    chunks = [plans[i:i+reason.BATCH] for i in range(0, len(plans), reason.BATCH)]
    allowed = {f'{i:04d}.json' for i in range(len(chunks))}
    require(len(plans) == expected and directory.is_dir() and
            {p.name for p in directory.iterdir()} <= allowed, 'unexpected or missing raw data')
    hardware = root/'hardware.json'
    by_id = {r['id']:r for r in rows}
    hashes = []
    answers = []
    for i, chunk in enumerate(chunks):
        path = directory/f'{i:04d}.json'
        if not path.exists():
            require(writing, 'missing sealed record')
            engine = acquire()
            initial = engine.generate(chunk)
            samples = [reason.collect(engine, p, s) for p, s in zip(chunk, initial, strict=True)]
            payload = dict(manifest=checksum, mode=mode, batch=i, plans=digest(chunk),
                         hardware=sha256(hardware), samples=samples)
            atomic_text(path, lines([dict(**payload, checksum=digest(payload))]))
        obj = read(path)
        check = obj.pop('checksum')
        require(digest(obj) == check and obj['plans'] == digest(chunk) and obj['batch'] == i
                and obj['manifest'] == checksum and obj['mode'] == mode and
                obj['hardware'] == sha256(hardware), 'invalid checkpoint')
        stops = read(hardware)['eos']
        for p, sample in zip(chunk, obj['samples'], strict=True):
            answers.append(reason.evaluate(p, sample, by_id[p['id']], stops))
        hashes.append(check)
        if writing and (i+1)%10 == 0:
            print(mode, i+1, '/', len(chunks), flush=True)
    if writing:
        atomic_text(boundary, digest(hashes)+'\n')
    require(boundary.read_text().strip() == digest(hashes), 'unsealed data')
    return answers


class PanelError(ValueError):
    """The independent panel decisions were already written."""


def pipeline(root, run):
    checksum, manifest, rows, jobs = inputs(root)
    engine = None

    def acquire():
        nonlocal engine
        if engine is None:
            engine = Backend(load_suite().models[manifest['model']], manifest['runtime'])
            path = root/'hardware.json'
            if not path.exists():
                require(not any((root/'raw').glob('*/*.json')), 'missing prior hardware')
                atomic_json(path, engine.hardware)
            require(read(path) == engine.hardware, 'hardware drift')
        return engine

    results = dict(model=manifest['model'], manifest=checksum, commit=manifest['commit'])
    out = root/'analysis'
    out.mkdir(exist_ok=True)
    errors = []
    for mode in ('M', 'N'):
        plans = [p for p in jobs if (p['cell'] == 'N') == (mode == 'N')]
        try:
            data = collect_group(root, mode, plans, rows, checksum, acquire if run else None)
            atomic_text(out/(mode+'.answers.jsonl'), lines(data))
            if mode == 'M':
                m = analysis.matched(rows, data)
                atomic_json(out/'M.mapping-secondary.json', analysis.matched(rows, data, 'pred'))
            else:
                m = analysis.natural_panel(rows, data)
            for name in ('edges', 'cases', 'targets'):
                if name in m:
                    atomic_text(out/f'{mode}.{name}.jsonl', lines(m.pop(name)))
            if 'baselines' in m:
                atomic_json(out/'M.sources.json', m.pop('baselines'))
            results[mode] = m
        except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
            results[mode] = dict(status='INVALID', error=str(exc))
            errors.append(f'{mode} {exc}')
        atomic_json(root/'decision.json', results)
    m = results['M']
    text = ['# Information-flow pilot', manifest['model'], manifest['commit'],
          'M natural '+m['status'], 'N independent '+results['N']['status'],
          'JPS '+str(m.get('JPS')), 'Delta_H '+str(m.get('delta_H')),
          'Exact offline explanations '+str(m.get('exact_source_explanations')),
          'A GO does not rule out a fixed source preference or partial context scan.',
          'See audit.json and analysis/M.sources.json. Mapping replay is secondary.']
    atomic_text(root/'SUMMARY.md', '\n\n'.join(text+errors)+'\n')
    print('\n'.join(text))
    if errors:
        raise PanelError(' / '.join(errors))


def execute(action, root, model=None):
    if action == 'audit':
        print(json.dumps(audit(design.generate()), indent=2))
        return
    require(root is not None, 'output path required')
    if action == 'freeze':
        return freeze(root, model)
    require((root/'manifest.json').exists(), 'no frozen inputs')
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            pipeline(root, action == 'run')
        except Exception as error:
            failure = dict(status='INVALID', error=str(error))
            atomic_json(root/'INVALID.json', failure)
            if not isinstance(error, PanelError):
                atomic_json(root/'decision.json', failure)
                atomic_text(root/'SUMMARY.md', '# INVALID\n'+str(error)+'\n')
            raise
        (root/'INVALID.json').unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'freeze', 'run', 'analyze'))
    parser.add_argument('root', type=Path, nargs='?')
    parser.add_argument('--model', choices=MODELS)
    args = parser.parse_args()
    execute(args.action, args.root, args.model)


if __name__ == '__main__':
    main()
