"""Versioned diagnostic, separate from the frozen T1-T8 collections."""
import argparse
import ast
import hashlib
import itertools
import json
import re
from pathlib import Path

import programs as p


DESIGN = 'lsf-levels-1'
# Each pair reduces to its first or second operand, respectively, on bits.
# Paired interventions on local bindings AND selectors. Keep statement order.
CORES = {
    1: [
        ('(a & 1) | (b & 0)', '(a & 0) | (b & 1)'),
        ('a if ((1 - 0) & 1) else b', 'a if ((1 - 1) & 0) else b'),
        ('(a | 0) & (b | 1)', '(a | 1) & (b | 0)'),
        ('(a & 1) ^ (b & 0)', '(a & 0) ^ (b & 1)'),
    ],
    2: [
        ('((a + b) + (a - b)) == 2', '((a + b) + (b - a)) == 2'),
        ('(a ^ b) ^ ((a & 0) | (b & 1))', '(a ^ b) ^ ((a & 1) | (b & 0))'),
        ('(a + b) - ((a & 0) ^ (b & 1))', '(a + b) - ((a & 1) ^ (b & 0))'),
        ('(a + b) - ((a | 1) & (b | 0))', '(a + b) - ((a | 0) & (b | 1))'),
    ],
    3: [
        ('a if a != b else b', 'b if a != b else a'),
        ('a if (1 ^ a) == b else b', 'b if (1 ^ a) == b else a'),
        ('a if (a ^ b) else b', 'b if (a ^ b) else a'),
        ('a if (a + b) == 1 else b', 'b if (a + b) == 1 else a'),
    ],
    4: [
        ('(a & b) | ((0 ^ a) & (1 ^ b))', '(a & b) | ((1 ^ a) & (0 ^ b))'),
        ('(a | b) ^ ((1 ^ a) & (0 ^ b))', '(a | b) ^ ((0 ^ a) & (1 ^ b))'),
        ('(a & b) ^ ((0 ^ a) & (1 ^ b))', '(a & b) ^ ((1 ^ a) & (0 ^ b))'),
        ('(a | b) & ((0 ^ a) | (1 ^ b))', '(a | b) & ((1 ^ a) | (0 ^ b))'),
    ],
}
CONTEXTS = {'bare': 'train', '^': 'train', '&': 'dev', '|': 'test'}
SPLITS = ('train', 'train', 'dev', 'test')
HEADER = 'def f(x, y, z):\n'


def uid(*args):
    return hashlib.sha256(json.dumps(args).encode()).hexdigest()[:24]


def record(source, target, panel, level, family, context, group):
    idx = p.INPUTS.index(target)
    # Direct addition in calibration can produce 2. Functional dependence
    # uses equality of output values, not a Boolean cast.
    vals = [p.run_program(source, bits) for bits in p.ASSIGNMENTS]
    if not set(vals) <= ({0,1,2} if panel == 'easy' else {0,1}):
        raise ValueError('unexpected output alphabet')
    tt = ''.join(map(str, vals))
    f, witnesses = p.functional_deps(tt)
    L = int(any(isinstance(n, ast.Name) and n.id == target for n in ast.walk(ast.parse(source))))
    S, F = int(p.structural_deps(source)[idx]), int(f[idx])
    state, witness = f'{L}{S}{F}', witnesses[target]
    cross = SPLITS[int(family[-1])] if panel == 'F' else 'calibration'
    within = CONTEXTS[context] if panel == 'F' else 'calibration'
    return dict(program_id=uid(source, target), source_id=uid(source),
                block_id=uid(*group), slot=target, target=target, family=family,
                panel=panel, level=level, context=context, split=cross,
                within=within, variant=state, source=source, L=L, S=S, F=F,
                N=1-F, truth_table=tt, witness=witness)


def wrap(expr, op, w):
    return expr if op == 'bare' else f'({expr}) {op} {w}'


def invert(family, expr):
    # Flip which input survives without changing the ordered name sequence.
    # Combined with binding swaps, this balances even post-inlining name order.
    if family == 'D2_0':
        return f'({expr}) ^ ((a ^ b) & 1)'
    if family.startswith('D3'):
        if family == 'D3_2':
            return expr.replace('if (a ^ b)', 'if (1 ^ (a ^ b))')
        return expr.replace(' != ', ' == ') if ' != ' in expr else expr.replace(' == ', ' != ')
    if family == 'D1_1':
        return expr.replace('if ((', 'if (1 ^ ((').replace(' else', ') else')
    return re.sub(r'\b[01]\b', lambda m: '(1 ^ '+m[0]+')', expr)


def core_rows():
    for level, forms in CORES.items():
        for index, pair in enumerate(forms):
            family = f'D{level}_{index}'
            for op in CONTEXTS:
                for x, y in itertools.combinations(p.INPUTS, 2):
                    w, = set(p.INPUTS) - {x, y}
                    for dual in (0, 1):
                        for u, v in ((x, y), (y, x)):
                            for i, base in enumerate(pair):
                                expr = invert(family, base) if dual else base
                                if not dual and family == 'D2_0':
                                    expr = f'({base}) ^ ((a ^ b) & 0)'
                                # Balance the distance between each mask and its operand
                                # for both identity and complemented mask expressions.
                                if not dual and family not in ('D1_1','D2_0') and level != 3:
                                    expr = re.sub(r'\b[01]\b', lambda m: '(0 ^ '+m[0]+')', expr)
                                source = HEADER + f'    a = {u}\n    b = {v}\n    return {wrap(expr, op, w)}\n'
                                for t in (x, y):
                                    r = record(source, t, 'F', level, family, op, (family, op, x, y, dual))
                                    expected = ''.join(str(apply_outer(bits[p.INPUTS.index((u, v)[i ^ dual])],
                                                                      op, bits[p.INPUTS.index(w)]))
                                                       for bits in p.ASSIGNMENTS)
                                    if r['truth_table'] != expected or r['variant'] not in ('110','111'):
                                        raise ValueError((family, source, t, r['truth_table'], expected))
                                    yield r


def apply_outer(bit, op, w):
    return {'bare': bit, '^': bit ^ w, '&': bit & w, '|': bit | w}[op]


def calibration():
    # Each control varies the question for the same code. No calibration
    # example is included in the representation or transfer estimates.
    for x, y, z in itertools.permutations(p.INPUTS):
        for template in ('a', 'a ^ 1', 'a | 0', 'a & 1'):
            def rhs(t):
                return template.replace('a', t)
            bindings = f'    a = {rhs(x)}\n    b = {rhs(y)}\n'
            for live, dead, ret in [(x, y, 'a'), (y, x, 'b')]:
                for panel, expr, targets in [('L', ret, (dead, z)), ('S', f'{ret} ^ {ret}', (live, dead))]:
                    code = HEADER + bindings + f'    return {expr}\n'
                    for t in targets:
                        yield record(code, t, panel, 0, panel, 'cal', (panel, code))
    # Standalone literal examples, including the simple extremes.
    seen = set()
    examples = [(0, 'u'), (1, 'u + v'), (1, 'u - u'), (2, '(u + v) - v'),
                (2, '(u + v) - u'), (3, 'u if u == v else v'),
                (3, 'u if u != v else v'), (4, '(u & v) | ((1 ^ u) & v)'),
                (4, '(u & v) | (u & (1 ^ v))')]
    for level, expr in examples:
        for x, y, _ in itertools.permutations(p.INPUTS):
            code = HEADER + '    return ' + expr.replace('u', x).replace('v', y) + '\n'
            for t in (x, y):
                if (code, t) in seen:
                    continue
                seen.add((code, t))
                yield record(code, t, 'easy', level, 'easy', 'cal', ('easy', code))


def generate():
    return sorted([*core_rows(), *calibration()], key=lambda r:r['program_id'])


def dump(rows):
    return ''.join(json.dumps(r, sort_keys=True)+'\n' for r in rows)


def main():
    from lsf_levels_audit import audit
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    dest = parser.parse_args().output
    rows = generate()
    report = audit(rows)
    dest.mkdir(parents=True, exist_ok=False)
    data = dump(rows).encode()
    report['sha256'] = hashlib.sha256(data).hexdigest()
    (dest/'inputs.jsonl').write_bytes(data)
    (dest/'audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report['counts'], report['sha256'])


if __name__ == '__main__':
    main()
