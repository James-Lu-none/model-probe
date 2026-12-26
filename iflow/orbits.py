"""Balanced relational tables. Normalize the changing target to x and the safe endpoint first.
A column is the six outputs for one (x,y). All four column sums equal three.
Independent inversions of x,y and global output inversion are shared by BOTH endpoints.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from math import comb

from lsf_confirm_data import require

DISTANCES = (4, 8, 12)
COLUMNS = tuple(c for c in range(64) if c.bit_count() == 3)


def dependency(table):
    return tuple(int(any(v != table[i ^ step] for i, v in enumerate(table))) for step in (2, 1))


def distance(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def permute(t, mask=0, swap=False, inv=False, order=range(6)):
    indices = (0, 2, 1, 3) if swap else range(4)
    return ''.join(str(int(t[4*w+(j ^ mask)]) ^ inv) for w in order for j in indices)


def signature(a, b):
    # x is safe in a. Encode its two distinct column slots and all four of b.
    return bytes(sorted(int(a[i:i+2]+b[i:i+4], 2) for i in range(0, len(a), 4)))


def decode(key):
    rows = [format(c, '06b') for c in key]
    return ''.join(s[:2]*2 for s in rows), ''.join(s[2:] for s in rows)


def transformations():
    for mask, inv in product(range(4), (0, 1)):
        lut = bytearray(256)
        for j in range(64):
            a, b = decode([j])
            lut[j] = signature(*(permute(t, mask, inv=inv, order=[0]) for t in (a, b)))[0]
        yield bytes(lut)


TRANSFORMS = tuple(transformations())


def canonical(key):
    return min(bytes(sorted(key.translate(t))) for t in TRANSFORMS)


def block(a, b):
    u, v = dependency(a), dependency(b)
    require(distance(u, v) == 1, 'expected exactly one changed policy')
    j = int(u[1] != v[1])
    if u[j]:
        a, b = b, a
    if j:
        a, b = permute(a, swap=True), permute(b, swap=True)
    return canonical(signature(a, b)).hex()


@lru_cache(maxsize=1)
def enumerate_classes():
    # Any pair of balanced columns is classified up to simultaneous context
    # permutation by the size of its intersection. Enumerate ALL 20^4 endpoints
    # for one representative per intersection. Restore multiplicities separately.
    pools = defaultdict(set)
    counts = Counter()
    shifts = {c: tuple((c >> i) & 1 for i in range(6)) for c in COLUMNS}
    diff = {(a, b): (a ^ b).bit_count() for a, b in product(COLUMNS, repeat=2)}
    a = COLUMNS[0]
    seen = set()
    for b in COLUMNS:
        m = diff[a, b] // 2
        if m in seen:
            continue
        seen.add(m)
        keep = int(m > 0)
        baseline = tuple(32*u+16*v for u, v in zip(shifts[a], shifts[b]))
        for c, d, e, f in product(COLUMNS, repeat=4):
            if (c, d) == (e, f) or int(c != d or e != f) != keep:
                continue
            h = diff[a, c]+diff[b, d]+diff[a, e]+diff[b, f]
            if h not in DISTANCES:
                continue
            counts[keep, h] += 20*comb(3, m)**2
            code = bytes(sorted(t+8*i+4*j+2*k+l for t, i, j, k, l in
                                zip(baseline, shifts[c], shifts[d], shifts[e], shifts[f])))
            pools[keep, h].add(code)
    return ({k: sorted({canonical(v) for v in codes}) for k, codes in pools.items()}, counts)
