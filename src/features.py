"""Surface-text and structural baseline features (Section 6.2). No evaluated results are used."""
from __future__ import annotations

import ast
import collections

import numpy as np

from programs import INPUTS

OPS = ["BitXor", "BitAnd", "BitOr", "Add", "Sub", "Eq", "NotEq", "IfExp", "Compare", "Constant"]


def _fn(src):
    return ast.parse(src).body[0]


def var_position_features(src: str):
    """Only counts, first and last occurrence index of each input in the body (token order)."""
    names = []
    for stmt in _fn(src).body:
        names += [n.id for n in sorted((n for n in ast.walk(stmt) if isinstance(n, ast.Name) and n.id in INPUTS),
                                       key=lambda n: (n.lineno, n.col_offset))]
    feats = []
    for v in INPUTS:
        idx = [k for k, n in enumerate(names) if n == v]
        feats += [len(idx), idx[0] if idx else -1, idx[-1] if idx else -1]
    return feats


def var_position_names():
    return [f"{v}_{k}" for v in INPUTS for k in ("count", "first", "last")]


def structural_features(src: str):
    fn = _fn(src)
    assign = next(s for s in fn.body if isinstance(s, ast.Assign))
    ret = next(s for s in fn.body if isinstance(s, ast.Return))

    def depth(n):
        ch = list(ast.iter_child_nodes(n))
        return 1 + (max(map(depth, ch)) if ch else 0)

    counts = collections.Counter(type(n).__name__ for n in ast.walk(fn))
    for n in ast.walk(fn):
        if isinstance(n, ast.BinOp):
            counts[type(n.op).__name__] += 1
        if isinstance(n, ast.Compare):
            for o in n.ops:
                counts[type(o).__name__] += 1

    occ = collections.Counter()
    in_cond = collections.Counter()
    in_branch = collections.Counter()
    paths = collections.defaultdict(list)

    def walk(node, d, ctx):
        if isinstance(node, ast.Name):
            if node.id in INPUTS:
                occ[node.id] += 1
                if "cond" in ctx:
                    in_cond[node.id] += 1
                if "branch" in ctx:
                    in_branch[node.id] += 1
                paths[node.id].append(d)
            elif node.id == "r":
                walk(assign.value, d + 1, ctx)
            return
        if isinstance(node, ast.IfExp):
            walk(node.test, d + 1, ctx | {"cond"})
            walk(node.body, d + 1, ctx | {"branch"})
            walk(node.orelse, d + 1, ctx | {"branch"})
            return
        if isinstance(node, ast.Compare):
            for c in [node.left, *node.comparators]:
                walk(c, d + 1, ctx | {"cond"})
            return
        for c in ast.iter_child_nodes(node):
            walk(c, d + 1, ctx)

    walk(ret.value, 0, frozenset())
    feats = [depth(fn), sum(1 for _ in ast.walk(fn))]
    for v in INPUTS:
        p = paths[v]
        feats += [occ[v], in_cond[v], in_branch[v], min(p) if p else -1, max(p) if p else -1]
    feats += [counts[o] for o in OPS]
    return feats


def structural_names():
    n = ["ast_depth", "ast_nodes"]
    for v in INPUTS:
        n += [f"{v}_occ", f"{v}_in_cond", f"{v}_in_branch", f"{v}_min_path", f"{v}_max_path"]
    return n + [f"op_{o}" for o in OPS]


def build(rows):
    return (np.array([structural_features(r["source"]) for r in rows], dtype=float),
            np.array([var_position_features(r["source"]) for r in rows], dtype=float))
