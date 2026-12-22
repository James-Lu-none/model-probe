"""Program generator, whitelist AST interpreter, structural analyzer and label oracle.

Pure CPU / stdlib. Implements Sections 2 and 4 of code-llm-pilot.md.
"""
from __future__ import annotations

import ast
import hashlib
import io
import itertools
import tokenize

INPUTS = ("x", "y", "z")
ASSIGNMENTS = [tuple((n >> (2 - k)) & 1 for k in range(3)) for n in range(8)]  # 000..111, x is MSB

# Section 4.1 template table. A's r always equals v, B's r always equals u.
FAMILIES = {
    "T1": ("train", "(u ^ v) ^ u", "(u ^ v) ^ v"),
    "T2": ("train", "v | (u & v)", "u | (u & v)"),
    "T3": ("train", "v if (u ^ v) else v", "u if (u ^ v) else u"),
    "T4": ("train", "(u + v) - u", "(u + v) - v"),
    "T5": ("dev", "(u | v) ^ (u & (1 ^ v))", "(u | v) ^ (v & (1 ^ u))"),
    "T6": ("dev", "(u ^ 1) if u != v else v", "(v ^ 1) if u != v else u"),
    "T7": ("test", "u if u == v else v", "u if u != v else v"),
    "T8": ("test", "(u & v) | ((1 ^ u) & v)", "(u & v) | (u & (1 ^ v))"),
}
OUTER_OPS = ("^", "&", "|")
POLARITIES = ("id", "neg")
PERMS = list(itertools.permutations(INPUTS))  # slot_map: (u, v, w) -> names


# ---------------------------------------------------------------- rendering
def substitute_names(expr: str, mapping: dict[str, str]) -> str:
    """Replace NAME tokens exactly (keeps the template's explicit parentheses).

    ast.unparse would drop redundant parentheses, which the plan forbids, so we
    substitute at token level and verify the result against an AST-level rename.
    """
    res = _respace(expr, mapping)
    _verify_rename(expr, res, mapping)
    return res


def _respace(expr: str, mapping: dict[str, str]) -> str:
    toks = list(tokenize.generate_tokens(io.StringIO(expr).readline))
    chars = list(expr)
    # replace from the end so offsets stay valid (single-line expressions only)
    for t in reversed(toks):
        if t.type == tokenize.NAME and t.string in mapping:
            (_, c0), (_, c1) = t.start, t.end
            chars[c0:c1] = list(mapping[t.string])
    return "".join(chars)


class _Rename(ast.NodeTransformer):
    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Name(self, node):
        if node.id in self.mapping:
            new = self.mapping[node.id]
            if new.isidentifier():
                return ast.copy_location(ast.Name(id=new, ctx=node.ctx), node)
            return ast.copy_location(ast.Constant(value=int(new)), node)
        return node


def _verify_rename(template: str, rendered: str, mapping: dict[str, str]) -> None:
    want = _Rename(mapping).visit(ast.parse(template, mode="eval"))
    got = ast.parse(rendered, mode="eval")
    if ast.dump(want) != ast.dump(got):
        raise AssertionError(f"rename mismatch: {template!r} -> {rendered!r}")


def render_program(r_expr: str, outer_op: str, polarity: str, w_name: str) -> str:
    ret = f"r {outer_op} {w_name}"
    if polarity == "neg":
        ret = f"1 ^ (r {outer_op} {w_name})"
    return f"def f(x, y, z):\n    r = {r_expr}\n    return {ret}\n"


# ---------------------------------------------------------------- interpreter
_BINOPS = {
    ast.BitXor: lambda a, b: a ^ b,
    ast.BitAnd: lambda a, b: a & b,
    ast.BitOr: lambda a, b: a | b,
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
}
_CMPOPS = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def _parse_function(src: str) -> ast.FunctionDef:
    mod = ast.parse(src)
    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
        raise ValueError("expected exactly one function")
    fn = mod.body[0]
    if [a.arg for a in fn.args.args] != list(INPUTS):
        raise ValueError("signature must be (x, y, z)")
    return fn


def _eval(node, env):
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMPOPS:
        return int(_CMPOPS[type(node.ops[0])](_eval(node.left, env), _eval(node.comparators[0], env)))
    if isinstance(node, ast.IfExp):
        return _eval(node.body, env) if _eval(node.test, env) else _eval(node.orelse, env)
    raise ValueError(f"node not whitelisted: {ast.dump(node)}")


def run_program(src: str, args: tuple[int, int, int]) -> int:
    fn = _parse_function(src)
    env = dict(zip(INPUTS, args))
    assigned = set()
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise ValueError("only single-name assignment")
            name = stmt.targets[0].id
            if name in assigned or name in INPUTS:
                raise ValueError("single assignment only")
            assigned.add(name)
            env[name] = _eval(stmt.value, env)
        elif isinstance(stmt, ast.Return):
            return _eval(stmt.value, env)
        else:
            raise ValueError(f"stmt not whitelisted: {type(stmt).__name__}")
    raise ValueError("no return")


def truth_table(src: str) -> str:
    outs = [run_program(src, a) for a in ASSIGNMENTS]
    if any(o not in (0, 1) for o in outs):
        raise ValueError(f"return value outside {{0,1}}: {outs}")
    return "".join(str(o) for o in outs)


# ---------------------------------------------------------------- structure
def _sources(node, env) -> frozenset:
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant):
        return frozenset()
    if isinstance(node, ast.BinOp):
        return _sources(node.left, env) | _sources(node.right, env)
    if isinstance(node, ast.Compare):
        s = _sources(node.left, env)
        for c in node.comparators:
            s |= _sources(c, env)
        return s
    if isinstance(node, ast.IfExp):  # condition and both branches, no pruning
        return _sources(node.test, env) | _sources(node.body, env) | _sources(node.orelse, env)
    raise ValueError(f"node not whitelisted: {ast.dump(node)}")


def structural_deps(src: str) -> str:
    """S vector (x,y,z): def-use reachability from the return expression.

    Signature declarations by themselves contribute nothing; no constant folding.
    """
    fn = _parse_function(src)
    env = {n: frozenset([n]) for n in INPUTS}
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign):
            env[stmt.targets[0].id] = _sources(stmt.value, env)
        elif isinstance(stmt, ast.Return):
            s = _sources(stmt.value, env)
            return "".join("1" if n in s else "0" for n in INPUTS)
    raise ValueError("no return")


# ---------------------------------------------------------------- functional
def functional_deps(tt: str):
    """F vector and witnesses. Checks the four flip pairs per input in order."""
    f_bits, witnesses = [], {}
    for i, name in enumerate(INPUTS):
        bit = 1 << (2 - i)
        checked, wit = 0, None
        for idx in range(8):
            if idx & bit:
                continue
            checked += 1
            if tt[idx] != tt[idx | bit]:
                wit = [format(idx, "03b"), format(idx | bit, "03b")]
                break
        if wit is None:
            assert checked == 4, "must check all four pairs before declaring F=0"
        f_bits.append("1" if wit else "0")
        witnesses[name] = wit
    return "".join(f_bits), witnesses


def expected_truth_table(slot_map, outer_op, polarity, kept_slot) -> str:
    """Independent oracle: r == kept slot value, return pol(op(r, w))."""
    ops = {"^": lambda a, b: a ^ b, "&": lambda a, b: a & b, "|": lambda a, b: a | b}
    idx = dict(zip(("u", "v", "w"), slot_map))
    out = []
    for a in ASSIGNMENTS:
        env = dict(zip(INPUTS, a))
        val = ops[outer_op](env[idx[kept_slot]], env[idx["w"]])
        if polarity == "neg":
            val = 1 - val
        out.append(str(val))
    return "".join(out)


# ---------------------------------------------------------------- hashing
def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def ast_hash(src: str) -> str:
    return sha(ast.dump(ast.parse(src)))


def skeleton_hash(src: str) -> str:
    """AST with input names (and constants) anonymised: detects template copies."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in INPUTS:
            node.id = "_"
        if isinstance(node, ast.arg):
            node.arg = "_"
    return sha(ast.dump(tree))


# ---------------------------------------------------------------- generation
def generate():
    rows = []
    for fam, (split, a_t, b_t) in FAMILIES.items():
        for pi, perm in enumerate(PERMS):
            for op in OUTER_OPS:
                for pol in POLARITIES:
                    block_id = f"{fam}-p{pi}-{'xor' if op == '^' else 'and' if op == '&' else 'or'}-{pol}"
                    slot = dict(zip(("u", "v", "w"), perm))
                    a0_t = _respace(a_t, {"u": "0"})
                    b0_t = _respace(b_t, {"v": "0"})
                    for variant, tmpl, kept in (("A", a_t, "v"), ("B", b_t, "u"), ("A0", a0_t, "v"), ("B0", b0_t, "u")):
                        r_expr = substitute_names(tmpl, slot)
                        src = render_program(r_expr, op, pol, slot["w"])
                        rows.append(dict(
                            program_id=f"{block_id}-{variant}", block_id=block_id, family=fam, split=split,
                            variant=variant, slot_map={"u": perm[0], "v": perm[1], "w": perm[2]},
                            outer_op=op, polarity=pol, template_r=tmpl, source=src, kept_slot=kept,
                        ))
    for r in rows:
        tt = truth_table(r["source"])
        S = structural_deps(r["source"])
        F, wit = functional_deps(tt)
        N = "".join("1" if b == "0" else "0" for b in F)
        r.update(truth_table=tt, S=S, F=F, N=N, witnesses=wit,
                 expected_truth_table=expected_truth_table(tuple(r["slot_map"].values()), r["outer_op"], r["polarity"], r["kept_slot"]),
                 ast_hash=ast_hash(r["source"]), source_hash=sha(r["source"]), skeleton_hash=skeleton_hash(r["source"]))
    return rows
