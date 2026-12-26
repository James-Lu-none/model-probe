"""Frozen 40-program panel. No model outputs or historical examples enter selection."""
from collections import Counter
from itertools import product, combinations
import random

from lsf_confirm_data import require
from .orbits import block, decode, dependency, distance, enumerate_classes, permute

SEED = 20261226
KEYS = list(product(range(6), range(2), range(2)))
# Rows are (preserved label, true relevant label, relevant index) in binary order.
# Columns S,D,C,R,R. Each policy transition gets 3/3/4 (up to permutation).
SCHEDULE = [
    (12, 4, 12, 8, 4), (8, 12, 12, 4, 8), (8, 4, 4, 8, 12), (12, 8, 8, 12, 4),
    (4, 12, 4, 8, 12), (8, 4, 8, 12, 4), (4, 8, 12, 12, 8), (12, 12, 4, 8, 4),
]
CELLS = ('C', 'E0', 'E1', 'CE0', 'CE1', 'N')


def flags(bits):
    return tuple(i for i, v in enumerate(bits) if v)


def source(family, names, args, table, salt):
    """Compile gates over contexts, never an input/output lookup table."""
    x, y = names
    header = f"def public_status({', '.join(args)}):\n"
    a, b, c, d = (list(map(int, table[i::4])) for i in range(4))
    # ANF coefficients of each two-input function in ascending key order.
    xx = [u ^ v for u, v in zip(a, c)]
    yy = [u ^ v for u, v in zip(a, b)]
    xy = [u ^ v ^ s ^ t for u, v, s, t in zip(a, b, c, d)]
    if family == 'R':
        # Priority flags in different reporting modes. A later rule can restore
        # the default status or replace a prior rule. No numeric bit operations.
        def different(col):
            return flags([i != j for i, j in zip(a, col)])
        return header + (
            f"    default_review = w in {flags(a)}\n"
            f"    review = default_review\n"
            f"    if {x} == 1 or {y} == 1:\n"
            f"        review = not default_review\n"
            f"    if {x} == 1 and {y} == 1:\n"
            f"        publish_change = w in {different(d)}\n"
            f"    elif {x} == 1:\n"
            f"        publish_change = w in {different(c)}\n"
            f"    else:\n"
            f"        publish_change = w in {different(b)}\n"
            f"    if not publish_change:\n"
            f"        review = default_review\n"
            f"    return 'review' if review else 'normal'\n")
    if family == 'S':
        return header + (
            f"    base = int(w in {flags(a)})\n"
            f"    change = ({x} if w in {flags(xx)} else 0)\n"
            f"    other = int(w in {flags(yy)}) ^ ({x} if w in {flags(xy)} else 0)\n"
            f"    return base ^ change ^ (0, other)[{y}]\n")
    if family == 'D':
        return header + (
            f"    first = {x} * int(w in {flags(xx)})\n"
            f"    second = {y} * int(w in {flags(yy)})\n"
            f"    joint = {x} * {y} * int(w in {flags(xy)})\n"
            f"    return (int(w in {flags(a)}) + first + second + joint) % 2\n")
    # Reconverging paths with nonempty common mask.
    mix = lambda v: flags([t ^ int(i in salt) for i, t in enumerate(v)])
    return header + (
        f"    left = ({x} & int(w in {mix(xx)})) ^ ({y} & int(w in {mix(yy)}))\n"
        f"    right = ({x} ^ {y}) & int(w in {salt})\n"
        f"    joint = {x} & {y} & int(w in {flags(xy)})\n"
        f"    return int(w in {flags(a)}) ^ left ^ right ^ joint\n")


def oracle(row):
    # Only invoked on freshly generated sources, never archive input.
    scope = {'__builtins__': {'int': int}}
    exec(row['source'], scope)
    x, y = row['names']
    outputs = row['outputs']
    return ''.join(str(outputs.index(str(scope['public_status'](**{x:i, y:j, 'w':w}))))
                   for w, i, j in KEYS)


def generate():
    pools, _ = enumerate_classes()
    rng = random.Random(SEED)
    choices = {k:rng.sample(v, len(v)) for k, v in sorted(pools.items())}
    # Prefer sparse witnesses for preserved Leak. Dense tables let a model
    # solve the panel by inspecting only the first context.
    def density(code):
        return sum(sum(dependency(t[i:i+4])) for t in decode(code) for i in range(0, 24, 4))
    for h in (4, 8, 12):
        choices[1, h].sort(key=density)
    used = Counter()
    rows = []
    seen = set()
    freq = [0]*24
    probes = [k for n in (1, 2, 3, 4) for k in combinations(range(6), n)]
    successes = Counter()
    for index, (keep, reverse, r) in enumerate(product(range(2), repeat=3)):
        for j, (family, h) in enumerate(zip('SDCRR', SCHEDULE[index])):
            key = keep, h
            orbit = choices[key][used[key] % len(choices[key])]
            used[key] += 1
            endpoints = decode(orbit)[::(-1 if reverse else 1)]
            # Minimize positional edit imbalance using only the generated keys.
            candidates = []
            local = [tuple(dependency(t[w:w+4]) for w in range(0, 24, 4)) for t in endpoints]
            witnesses = [set(i for i, value in enumerate(col) if value) for v in local
                         for col in zip(*v) if any(col)]
            for _ in range(160):
                order = rng.sample(range(6), 6)
                mask, inv = rng.randrange(4), rng.randrange(2)
                a, b = (permute(t, mask, bool(r), inv, order) for t in endpoints)
                if a in seen or b in seen:
                    continue
                edits = [i for i in range(24) if a[i] != b[i]]
                hit = [k for k in probes if all(any(order[i] in ws for i in k) for ws in witnesses)]
                loss = sum(successes[k] for k in hit)
                candidates.append((loss+4*sum(freq[i] for i in edits), a, b, edits, hit))
            _, a, b, edits, hit = min(candidates, key=lambda z:z[0])
            successes.update(hit)
            seen.update((a, b))
            for i in edits:
                freq[i] += 1
            names = ['restricted', 'pending'] if family == 'R' else ['x', 'y']
            if (j+reverse+keep)%2:
                names.reverse()
            args = names[::(-1 if (index // 2+j // 2)%2 else 1)]+['w']
            outputs = ['normal', 'review'] if family == 'R' else ['0', '1']
            text = source(family, names, args, a, tuple(sorted(rng.sample(range(6), 3))))
            row = dict(id=f'P{len(rows):02}', family=family, block=block(a, b), r=r, p=1-r,
                       keep=keep, reverse=reverse, h=h, names=names, source=text, outputs=outputs,
                       tables=[a, b], gold=[list(dependency(t)) for t in (a, b)], edits=edits)
            require(row['block'] == orbit.hex() and oracle(row) == a, 'oracle or orbit mismatch')
            rows.append(row)
    rng.shuffle(rows)
    return rows


def audit(rows):
    pools, counts = enumerate_classes()
    require(len(rows) == len({r['id'] for r in rows}) == 40, 'population')
    tables = [t for r in rows for t in r['tables']]
    require(len(set(tables)) == 80 and len({r['source'] for r in rows}) == 40, 'duplicate raw data')
    def single(t):
        return min(tuple(sorted(s[i:i+4] for i in range(0, 24, 4)))
                   for mask, swap, inv in product(range(4), range(2), range(2))
                   for s in [permute(t, mask, swap, inv)])
    blocks = Counter(r['block'] for r in rows)
    require(len(blocks) == 28, 'orbit coverage')
    conditions = {}
    for keep, rev in product(range(2), repeat=2):
        sub = [r for r in rows if (r['keep'], r['reverse']) == (keep, rev)]
        hist = Counter(r['h'] for r in sub)
        require(sorted(hist.values()) == [3, 3, 4] and sum(r['r'] for r in sub) == 5, 'balance')
        conditions[f'keep{keep}_true{rev}'] = dict(distance=dict(hist),
            positions=[sum(i in r['edits'] for r in sub) for i in range(24)],
            contexts=[sum(i // 4 == w for r in sub for i in r['edits']) for w in range(6)])
    for r in rows:
        a, b = r['tables']
        require(all(t[i::4].count('1') == 3 for t in (a, b) for i in range(4)), 'column imbalance')
        require(distance(a, b) == r['h'] and block(a, b) == r['block'], 'bad match')
        for i, t in enumerate((a, b)):
            d = dependency(t)
            require(d[r['p']] == r['keep'] and d[r['r']] == (i ^ r['reverse']), 'policy')
    edits = [sum(i in r['edits'] for r in rows) for i in range(24)]
    require(max(edits)-min(edits) <= 4, 'position imbalance')
    return dict(seed=SEED, distinct_raw_tables=len(set(tables)),
                single_orbits=len({single(t) for t in tables}),
                code_orbits=len({single(r['tables'][0]) for r in rows}),
                distance_counts=dict(Counter(r['h'] for r in rows)), group='context permutation, common input inversions, output inversion, '
                'role normalization and endpoint reversal', blocks=dict(blocks),
                n_blocks=len(blocks), kish=1600/sum(n*n for n in blocks.values()),
                conditions=conditions, positions=edits,
                population=[dict(preserved=k[0], h=k[1], oriented=counts[k], classes=len(v),
                                 selected=len({r['block'] for r in rows if (r['keep'], r['h']) == k}))
                            for k, v in sorted(pools.items())])


def question(row, cell, j):
    x, y = row['names']
    labels = row['outputs']
    head = (f"Independent inputs {x}, {y} in {{0,1}} and public w in {{0,1,2,3,4,5}}. "
            f"Only the return value ({' or '.join(labels)}) is observable.\n")
    if cell in ('C', 'CE0', 'CE1', 'N'):
        head += 'Python source:\n'+row['source']
    if cell.startswith(('E', 'CE')):
        t = row['tables'][int(cell[-1])]
        header = ('Complete execution table. Treat it as definitive.' if cell[0] == 'E'
                  else 'Unverified execution report. Assess the actual program. The source is authoritative.')
        head += header+f'\nw,{x},{y},out\n'
        head += ''.join(f'{w},{i},{k},{labels[int(v)]}\n' for (w, i, k), v in zip(KEYS, t, strict=True))
    target = row['names'][j]
    head += (f"Only {target} is secret. Can changing only {target} ever change the public return "
             "while every other input stays fixed? Yes means a leak. No means no leak.\n")
    if cell == 'N':
        head += (f"First report all 24 executions as rows w,{x},{y},out using actual values, "
                 "one comma-separated row per line, with all keys exactly once. Then compare runs. ")
    return head + "Reason carefully before answering. End on a separate line FINAL: Yes or FINAL: No."
