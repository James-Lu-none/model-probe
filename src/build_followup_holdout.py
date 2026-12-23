"""Generate T9/T10 and asymmetric outer functions on CPU. No inference."""
import argparse
import json
from pathlib import Path

import programs as p
from experiment import atomic_json, atomic_text, sha256

EXTRA = {
    'T9': ('u if (u & v) == (u | v) else v', 'u if (u & v) != (u | v) else v'),
    'T10': ('(u & (1 ^ (u ^ v))) | (v & (u ^ v))', '(u & (u ^ v)) | (v & (1 ^ (u ^ v)))'),
}
OPS = {'xor': '^', 'and': '&', 'or': '|', 'andnot': '&~'}


def generate():
    families = {k: p.FAMILIES[k][1:] for k in ('T7', 'T8')}
    for family, (a, b) in {**families, **EXTRA}.items():
        for pi, perm in enumerate(p.PERMS):
            slots = dict(zip('uvw', perm))
            for op, symbol in OPS.items():
                novel = op == 'andnot'
                if family not in EXTRA and not novel:
                    continue
                for pol in p.POLARITIES:
                    block = f'{family}-p{pi}-{op}-{pol}'
                    for variant, template, kept in [('A', a, 'v'), ('B', b, 'u'),
                                                   ('A0', a, 'v'), ('B0', b, 'u')]:
                        mapping = slots.copy()
                        if variant.endswith('0'):
                            mapping['u' if kept == 'v' else 'v'] = '0'
                        expr = p.substitute_names(template, mapping)
                        if novel:
                            source = p.render_program(expr, '&', pol, f'(1 ^ {slots["w"]})')
                            oracle = ''.join(str((bits['uvw'.index(kept)] & (1 ^ bits[2])) ^ (pol == 'neg'))
                                             for vals in p.ASSIGNMENTS
                                             for bits in [tuple(vals[p.INPUTS.index(i)] for i in perm)])
                        else:
                            source = p.render_program(expr, symbol, pol, slots['w'])
                            oracle = p.expected_truth_table(perm, symbol, pol, kept)
                        tt = p.truth_table(source)
                        f, witnesses = p.functional_deps(tt)
                        s = p.structural_deps(source)
                        expected_f = ''.join(str(int(x in (slots[kept], slots['w']))) for x in p.INPUTS)
                        expected_s = expected_f if variant.endswith('0') else '111'
                        if (tt, f, s) != (oracle, expected_f, expected_s):
                            raise ValueError(f'Oracle or dependency mismatch: {block} {variant}')
                        yield dict(program_id=f'{block}-{variant}', block_id=block, family=family,
                                   split='holdout', variant=variant, slot_map=slots, kept_slot=kept,
                                   source=source, ast_hash=p.ast_hash(source), source_hash=p.sha(source),
                                   outer_op=symbol, polarity=pol, new_function=novel, truth_table=tt,
                                   S=s, F=f, N=''.join(str(1-int(c)) for c in f), witnesses=witnesses)


def audit(rows):
    base = p.generate()
    old = {r['truth_table'] for r in base}
    new = {r['truth_table'] for r in rows if r['new_function']}
    asts = {r['ast_hash'] for r in rows}
    if len(old) != 18 or len(new) != 12 or old & new:
        raise ValueError('Expected 12 additional, disjoint truth tables')
    if len(asts) != len(rows) or asts & {r['ast_hash'] for r in base}:
        raise ValueError('Duplicate program AST')
    if any(r['truth_table'] not in old for r in rows if not r['new_function']):
        raise ValueError('Unexpected function in the syntax-only condition')
    blocks = {r['block_id'] for r in rows}
    if len(blocks) != 120 or len(rows) != 480 or len({r['program_id'] for r in rows}) != 480:
        raise ValueError('Holdout coverage mismatch')
    return dict(programs=len(rows), blocks=len(blocks), new_tables=sorted(new), inference=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    rows = list(generate())
    report = audit(rows)
    output.mkdir(parents=True, exist_ok=False)
    dest = output / 'programs.jsonl'
    atomic_text(dest, ''.join(json.dumps(r) + '\n' for r in rows))
    atomic_json(output / 'audit.json', dict(report, programs_sha256=sha256(dest),
                                             generator_sha256=sha256(Path(__file__))))


if __name__ == '__main__':
    main()
