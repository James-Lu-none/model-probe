"""Four matched programs separate mention, reachability and functional influence."""
import ast
import itertools
from collections import Counter

import programs as p
from prompts import MAPPINGS, PREFIX, QUESTIONS

STATES = ('000', '100', '110', '111')
EDGES = {'L': ('000', '100'), 'S': ('100', '110'), 'F': ('110', '111')}
# Cross private/public framing with answer orientation. Keep the original questions verbatim.
ASK = {
    'QL': ('L', 'Does the name {name} appear as an input reference anywhere in the function body, '
           'excluding the parameter list, even in an unused assignment?'),
    'QS': ('S', QUESTIONS['QS']),
    'QF': ('F', QUESTIONS['QF']),
    'QINV': ('N', 'For every fixed setting of the other inputs, does the return value stay the same '
             'when only {name} changes?'),
    'QLEAK': ('F', 'Only {name} is private. All other inputs are public. Can two calls with identical '
              'public inputs but different values of {name} return different values?'),
    'QN': ('N', QUESTIONS['QN']),
}


def message(row, task, mapping):
    return (PREFIX.format(source=row['source']) + '\n' +
            ASK[task][1].format(name=row['target']) + '\n' + MAPPINGS[mapping])


def label(source, target):
    fn = ast.parse(source).body[0]
    lexical = any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == target
                  for stmt in fn.body for n in ast.walk(stmt))
    idx = p.INPUTS.index(target)
    tt = p.truth_table(source)
    f, witnesses = p.functional_deps(tt)
    s = p.structural_deps(source)
    state = str(int(lexical)) + s[idx] + f[idx]
    return state, tt, witnesses[target]


def generate(original):
    """T1-T8 only. Each block has two focal inputs and four variants per input."""
    layouts = list(itertools.permutations('abc'))
    for base in original:
        if base['variant'] != 'A':
            continue
        family = base['family']
        _, a, b = p.FAMILIES[family]
        slots = base['slot_map']
        pi = p.PERMS.index(tuple(slots[x] for x in 'uvw'))
        oi = 2 * p.OUTER_OPS.index(base['outer_op']) + p.POLARITIES.index(base['polarity'])
        for j, (slot, other, cancelled, active) in enumerate([('u', 'v', a, b), ('v', 'u', b, a)]):
            target = slots[slot]
            # Counterbalance both local names and assignment order within family and target.
            names = layouts[(pi + oi + j) % 6]
            order = [names['abc'.index(k)] for k in layouts[(2 * pi + 5 * oi + j) % 6]]
            for state, route in zip(STATES, (0, 0, 1, 2), strict=True):
                binding = dict(slots)
                if state == '000':
                    binding[slot] = '0'
                rhs = [slots[other], p.substitute_names(cancelled, binding),
                       p.substitute_names(active, binding)]
                values = dict(zip(names, rhs))
                lines = [f'    {k} = {values[k]}' for k in order]
                ret = f"{names[route]} {base['outer_op']} {slots['w']}"
                if base['polarity'] == 'neg':
                    ret = f'1 ^ ({ret})'
                source = '\n'.join(['def f(x, y, z):', *lines, '    return ' + ret, ''])
                observed, tt, witness = label(source, target)
                kept = slot if state == '111' else other
                expected = p.expected_truth_table(tuple(slots[s] for s in 'uvw'), base['outer_op'],
                                                  base['polarity'], kept)
                if observed != state or tt != expected:
                    raise ValueError(f"Failed oracle: {base['block_id']} {slot} {state}")
                yield dict(program_id=f"{base['block_id']}-{slot}-{state}", block_id=base['block_id'],
                           family=family, split=base['split'], slot=slot, target=target, variant=state,
                           source=source, truth_table=tt, witness=witness,
                           L=int(state[0]), S=int(state[1]), F=int(state[2]), N=1-int(state[2]),
                           returned=names[route], return_position=order.index(names[route]))


def audit(rows):
    if Counter(r['split'] for r in rows) != dict(train=1152, dev=576, test=576):
        raise ValueError('Unexpected split counts')
    seen = set()
    groups = {}
    for r in rows:
        pair = r['block_id'], r['slot']
        groups.setdefault(pair, {})[r['variant']] = r
        seen.add(r['program_id'])
    if len(seen) != len(rows) or len(groups) != 576:
        raise ValueError('Incomplete or duplicate control programs')
    for pair, g in groups.items():
        if set(g) != set(STATES) or len({g[v]['source'].rsplit('return ', 1)[0] for v in STATES[1:]}) != 1:
            raise ValueError(f'Unmatched bodies: {pair}')
        if len({g[v]['truth_table'] for v in STATES[:3]}) != 1 or g['111']['truth_table'] == g['110']['truth_table']:
            raise ValueError(f'Invalid semantic controls: {pair}')
    for field in ('returned', 'return_position'):
        counts = Counter((r['family'], r['target'], r['variant'], r[field]) for r in rows)
        if len(counts) != 8 * 3 * 4 * 3 or set(counts.values()) != {8}:
            raise ValueError(f'Imbalanced {field}: {counts.most_common(3)}')
    return dict(programs=len(rows), quartets=len(groups), states=STATES)
