"""Four matched programs separate mention, reachability and functional influence."""
import ast
import itertools
from collections import Counter, defaultdict

import programs as p
from prompts import MAPPINGS, PREFIX, QUESTIONS

DESIGN = 'lsf-matched-rhs-v2'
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
            # Keep the return site fixed. S swaps plain/cancelled; F swaps
            # cancelled/active while preserving the entire RHS multiset.
            returned = names[0]
            for state in STATES:
                binding = dict(slots)
                if state == '000':
                    binding[slot] = '0'
                rhs = [slots[other], p.substitute_names(cancelled, binding),
                       p.substitute_names(active, binding)]
                if state in ('110', '111'):
                    rhs[0], rhs[1] = rhs[1], rhs[0]
                if state == '111':
                    rhs[0], rhs[2] = rhs[2], rhs[0]
                values = dict(zip(names, rhs))
                lines = [f'    {k} = {values[k]}' for k in order]
                ret = f"{returned} {base['outer_op']} {slots['w']}"
                if base['polarity'] == 'neg':
                    ret = f'1 ^ ({ret})'
                source = '\n'.join(['def f(x, y, z):', *lines, '    return ' + ret, ''])
                observed, tt, witness = label(source, target)
                kept = slot if state == '111' else other
                expected = p.expected_truth_table(tuple(slots[s] for s in 'uvw'), base['outer_op'],
                                                  base['polarity'], kept)
                if observed != state or tt != expected:
                    raise ValueError(f"Failed oracle: {base['block_id']} {slot} {state}")
                yield dict(program_id=f"v2-{base['block_id']}-{slot}-{state}", block_id=base['block_id'],
                           family=family, split=base['split'], slot=slot, target=target, variant=state,
                           source=source, truth_table=tt, witness=witness,
                           L=int(state[0]), S=int(state[1]), F=int(state[2]), N=1-int(state[2]),
                           returned=returned, return_position=order.index(returned))


def masked_key(row):
    """Only the queried name, ordered assignment destinations, and final return."""
    body = ast.parse(row['source']).body[0].body
    lhs = tuple(stmt.targets[0].id for stmt in body[:-1])
    return row['target'], lhs, ast.unparse(body[-1])


def masked_lookup(rows):
    """Legacy majority lookup. Never use RHS contents, IDs or test labels as features."""
    scores = {}
    for task, states in EDGES.items():
        items = [(r['split'], masked_key(r), r[task]) for r in rows if r['variant'] in states]
        train = defaultdict(Counter)
        for split, key, gold in items:
            if split == 'train':
                train[key][gold] += 1
        scores[task] = {}
        for split in ('dev', 'test'):
            pairs = [(key, gold) for s, key, gold in items if s == split]
            if Counter(y for _, y in pairs) != {0: 144, 1: 144}:
                raise ValueError(f'Unbalanced {task} lookup set in {split}')
            # As in the original diagnostic, ties and unseen keys predict zero.
            hits = sum(int(train[k][1] > train[k][0]) == y for k, y in pairs)
            scores[task][split] = dict(n=len(pairs), correct=hits, BA=hits / len(pairs))
    return scores


def check_quartet(pair, g):
    if set(g) != set(STATES):
        raise ValueError(f'Incomplete quartet: {pair}')
    if len({(r['family'], r['split'], masked_key(r)) for r in g.values()}) != 1:
        raise ValueError(f'Unmatched RHS-masked key: {pair}')
    # Check exact source layout, including whitespace, and verify actual transpositions.
    rhs = {}
    masked_texts = set()
    for state, row in g.items():
        lines = row['source'].splitlines()
        masked_texts.add(tuple(line.partition(' = ')[0] for line in lines))
        rhs[state] = tuple(line.split(' = ', 1)[1] for line in lines[1:4])
        target, names, _ = masked_key(row)
        selected = row['return_position']
        if (len(lines) != 5 or selected not in range(3) or names[selected] != row['returned']
                or set(names) != set('abc') or row['returned'] not in lines[-1].split('return ')[1]):
            raise ValueError(f'Inconsistent assignment metadata: {pair}')
        if row['split'] != p.FAMILIES[row['family']][0]:
            raise ValueError(f'Split mismatch: {pair}')
        if (tuple(map(int, state)) != (row['L'], row['S'], row['F']) or row['N'] != 1-row['F']
                or label(row['source'], target) != (state, row['truth_table'], row['witness'])):
            raise ValueError(f'Label or witness mismatch: {pair} {state}')
    if len(masked_texts) != 1:
        raise ValueError(f'RHS-masked text differs: {pair}')
    selected = g['100']['return_position']
    for lo, hi in (EDGES['S'], EDGES['F']):
        changed = [i for i in range(3) if rhs[lo][i] != rhs[hi][i]]
        if len(changed) != 2 or selected not in changed or sorted(rhs[lo]) != sorted(rhs[hi]):
            raise ValueError(f'Expected an RHS swap: {pair} {lo}/{hi}')
    if len({g[v]['truth_table'] for v in STATES[:3]}) != 1 or g['111']['truth_table'] == g['110']['truth_table']:
        raise ValueError(f'Invalid semantic controls: {pair}')


def audit(rows):
    if Counter(r['split'] for r in rows) != dict(train=1152, dev=576, test=576):
        raise ValueError('Unexpected split counts')
    groups = defaultdict(dict)
    for r in rows:
        groups[r['block_id'], r['slot']][r['variant']] = r
    if len({r['program_id'] for r in rows}) != len(rows) or len(groups) != 576:
        raise ValueError('Incomplete or duplicate control programs')
    if len({p.ast_hash(r['source']) for r in rows}) != len(rows):
        raise ValueError('Repeated AST in matched controls')
    for pair, g in groups.items():
        check_quartet(pair, g)
    for field in ('returned', 'return_position'):
        counts = Counter((r['family'], r['target'], r['variant'], r[field]) for r in rows)
        if len(counts) != 8 * 3 * 4 * 3 or set(counts.values()) != {8}:
            raise ValueError(f'Imbalanced {field}: {counts.most_common(3)}')
    # Stronger than a single classifier: joint key histograms must match in every family.
    keys = {v: Counter((r['split'], r['family'], masked_key(r)) for r in rows
                       if r['variant'] == v) for v in STATES}
    if any(keys[a] != keys[b] for a, b in EDGES.values()):
        raise ValueError('Unbalanced masked features')
    scores = masked_lookup(rows)
    if any(s['BA'] != .5 for edge in scores.values() for s in edge.values()):
        raise ValueError('RHS-masked shortcut detected')
    return dict(design=DESIGN, programs=len(rows), quartets=len(groups), states=STATES,
                masked_lookup=scores, joint_keys_balanced=True)


if __name__ == '__main__':
    import json
    print(json.dumps(audit(list(generate(p.generate()))), indent=2))
