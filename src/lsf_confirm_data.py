"""Fixed LSF confirmatory design. No model or tokenizer dependencies."""
import ast
import itertools
import operator
from collections import Counter

import numpy as np

import lsf_controls
import lsf_levels
import programs
from lsf_levels_plain import PLAIN
from prompts import MAPPINGS, PREFIX, QUESTIONS

CONFIG = dict(design="lsf-confirmatory-v1.0+extensions", numpy="2.3.5",
              seed=20261224, bootstrap_seed=20261225, draws=10000,
              blocks=16, pool="xyzuvwijrs", factors="RGCET",
              layout=["right_h", "right_k", "W", "p", "pu", "Tu", "N"],
              totals=[6, 7, 8, 10, 6, 6, 3], order="t,u,z (000..111)",
              counts=dict(primary=2048, diagnosis=1920, plain=2048),
              model="Qwen/Qwen2.5-Coder-32B-Instruct",
              revision="381fc969f78efac66bc87ff7ddeadb7e73c218a7",
              dtype="bfloat16", device="cuda")
BITS = tuple(itertools.product(range(2), repeat=3))
PAIR_COUNTS = {"ET": 256, "RT": 256, "GC": 128}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def layouts():
    rng = np.random.Generator(np.random.PCG64(CONFIG["seed"]))
    for b in range(16):
        names = rng.choice(list(CONFIG["pool"]), 3, replace=False)
        args = rng.permutation(names)
        flags = rng.integers(0, 2, size=7)
        yield dict(block=b, args=list(map(str, args)), **dict(zip("tuz", map(str, names))),
                   **dict(zip(CONFIG["layout"], map(int, flags))))


def mask(p, q, T, R):
    op = "==" if T else "!="
    return f"(({p} + {q}) {op} 1)" if R else f"({p} {op} {q})"


def render(layout, R, G, C, E, T):
    t, u, z = (layout[i] for i in "tuz")
    p, pu, Tu, N = (layout[i] for i in ("p", "pu", "Tu", "N"))
    q, Eu = p ^ E, N ^ Tu ^ R
    mt, mu = mask(p, q, T, R), mask(pu, pu ^ Eu, Tu, R)
    gate, outer = "&|"[G], "&|"[layout["W"]]
    h = [f"({t} {gate} {mt})", f"({u} {gate} {mu})"]
    k = [t, u]
    if layout["right_h"]:
        h.reverse()
    if layout["right_k"]:
        k.reverse()
    src = (f"def f({', '.join(layout['args'])}):\n"
           f"    h = {' ^ '.join(h)}\n"
           f"    k = ({' ^ '.join(k)}) & {C}\n"
           f"    return (h ^ k) {outer} {z}\n")
    M = E ^ T ^ R
    b = layout["block"]
    return dict(**layout, id=f"b{b:02d}-{R}{G}{C}{E}{T}", R=R, G=G, C=C, E=E, T=T,
                M=M, L=M ^ G, F=M ^ G ^ C, Fu=N ^ G ^ C, MC=M ^ C, q=q, Eu=Eu,
                qu=pu ^ Eu, mask_t=mt, mask_u=mu, source=src,
                diagnostic=b < 8 and (E if b % 2 == 0 else T) == b // 2 % 2)


OPS = {ast.BitXor: operator.xor, ast.BitOr: operator.or_, ast.BitAnd: operator.and_,
       ast.Add: operator.add, ast.Eq: operator.eq, ast.NotEq: operator.ne}


def evaluate(node, env):
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant) and node.value in (0, 1):
        return node.value
    if isinstance(node, ast.BinOp):
        return OPS[type(node.op)](evaluate(node.left, env), evaluate(node.right, env))
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        return OPS[type(node.ops[0])](evaluate(node.left, env), evaluate(node.comparators[0], env))
    raise ValueError("unexpected expression")


def truth(row):
    """Independent interpreter. Inputs in role order, regardless of formal argument order."""
    fn, = ast.parse(row["source"]).body
    require([v.arg for v in fn.args.args] == row["args"], "wrong signature")
    h, k, out = fn.body
    require(h.targets[0].id == 'h' and k.targets[0].id == 'k' and
            isinstance(out, ast.Return), "wrong statement")
    tables = {name: [] for name in ("h_table", "k_table", "truth_table")}
    for t, u, z in BITS:
        env = {row["t"]: t, row["u"]: u, row["z"]: z}
        for stmt in (h, k):
            env[stmt.targets[0].id] = evaluate(stmt.value, env)
        v = evaluate(out.value, env)
        H = (t * row["L"]) ^ (u * (row["N"] ^ row["G"])) ^ (row["G"] * (row["M"] ^ row["N"]))
        K = (t ^ u) * row["C"]
        expected = row["W"] if z == row["W"] else H ^ K
        require((env["h"], env["k"], v) == (H, K, expected), "oracle mismatch")
        for key, val in zip(tables, (env["h"], env["k"], v)):
            tables[key].append(int(val))
    for role, stride, field in (("t", 4, "F"), ("u", 2, "Fu")):
        a = tables["truth_table"]
        diff = [i for i in range(8) if not i & stride and a[i] != a[i ^ stride]]
        require(len(diff) == 2 * row[field], "wrong influence")
        tables["witness_" + role] = [[i, i ^ stride] for i in diff]
    return tables


def skeleton(source):
    tree = ast.parse(source)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            n.id = "_"
        if isinstance(n, ast.arg):
            n.arg = "_"
        if isinstance(n, ast.Constant):
            n.value = 0
    return ast.dump(tree)


def check_history(rows):
    old = programs.generate()
    old += list(lsf_controls.generate(old))
    old += lsf_levels.generate()
    sources = {r["source"] for r in old}
    require(sources.isdisjoint(r["source"] for r in rows), "reused source")
    require({skeleton(s) for s in sources}.isdisjoint(skeleton(r["source"]) for r in rows),
            "reused AST skeleton")
    return len(sources)


def generate():
    blocks = list(layouts())
    require([sum(b[k] for b in blocks) for k in CONFIG["layout"]] == CONFIG["totals"],
            "layout mismatch")
    rows = []
    for layout in blocks:
        group = []
        for factors in itertools.product(range(2), repeat=5):
            r = render(layout, *factors)
            r.update(truth(r))
            group.append(r)
        for a, b in (("M", "L"), ("M", "F"), ("L", "F"), ("F", "Fu")):
            counts = Counter((r["R"], r[a], r[b]) for r in group)
            require(len(counts) == 8 and set(counts.values()) == {4}, "unbalanced block")
        rows.extend(group)
    require(len({r["id"] for r in rows}) == 512 and sum(r["diagnostic"] for r in rows) == 128,
            "wrong design size")
    return rows


def equivalent(rows):
    """Orient ET by E=0, RT by R=0 and GC by G=0. Always rebuild u from the matched row."""
    def key(r, flip=""):
        return (r["block"], *(r[k] ^ int(k in flip) for k in "RGCET"))
    index = {key(r): r for r in rows}
    verified = {r["id"]: truth(r)["truth_table"] for r in rows}
    pairs = []
    for kind, count in PAIR_COUNTS.items():
        seen = set()
        for a in rows:
            if a[kind[0]] or (kind == "GC" and a["M"] != a["N"]):
                continue
            b = index[key(a, kind)]
            require(a["args"] == b["args"] and all(a[k] == b[k] for k in ("t", "u", "z")),
                    "identity mismatch")
            require(verified[a["id"]] == a["truth_table"] == b["truth_table"] == verified[b["id"]],
                    "non-equivalent pair")
            require(not seen.intersection([a["id"], b["id"]]), "duplicate pair")
            seen.update([a["id"], b["id"]])
            pairs.append((kind, a, b))
        require(len(seen) == 2 * count, "wrong pair count")
    return pairs


def witness_indices(r):
    i = 2 * (r["block"] // 4) + 1 - r["W"]
    return i, i + 4


def questions(rows, stage):
    """Question IDs include program, role, task, input cell and mapping."""
    def ask(r, role, task, text, gold, cell=None):
        for mp in (MAPPINGS if task in ("QF", "W", "V") else ["numeric"]):
            qid = f"{stage}/{r['id']}/{role}/{task}/{cell}"
            yield dict(id=qid + "/" + mp, question=qid, program=r["id"], block=r["block"],
                       role=role, target=r[role], task=task, cell=cell, gold=gold,
                       mapping=mp, message=text if mp == "numeric" else text + "\n" + MAPPINGS[mp])

    require(stage in CONFIG["counts"], "unknown stage")
    for r in rows:
        prefix = PREFIX.format(source=r["source"]) + "\n"
        if stage != "diagnosis":
            question = QUESTIONS["QF"] if stage == "primary" else PLAIN["QF"][1]
            for role, gold in (("t", r["F"]), ("u", r["Fu"])):
                yield from ask(r, role, "QF", prefix + question.format(name=r[role]), gold)
            continue
        if not r["diagnostic"]:
            continue
        t, u, z = (r[k] for k in "tuz")
        yield from ask(r, "t", "M", f"What is the integer value of int({r['mask_t']}) in Python? "
                       "Answer with 0 or 1 only.", r["M"])
        for i, bits in enumerate(BITS):
            values = dict(zip((t, u, z), bits))
            args = ", ".join(f"{name} = {values[name]}" for name in r["args"])
            if i in witness_indices(r):
                hp = prefix.replace(" Only its return value is observed.", "")
                yield from ask(r, "t", "h", hp + f"For {args}, what integer is stored in h "
                               "immediately after its assignment? Answer with 0 or 1 only.",
                               r["h_table"][i], i)
            yield from ask(r, "t", "f", prefix + f"For {args}, what integer does the function return? "
                           "Answer with 0 or 1 only.", r["truth_table"][i], i)
        yield from ask(r, "t", "W", prefix + f"With {u}={r['block']//4} and {z}={1-r['W']}, "
                       f"are the return values different for {t}=0 and {t}=1?", r["F"])
        y = r["truth_table"]
        lines = [f"({u},{z})=({i//2},{i%2}) -> ({y[i]},{y[i+4]})" for i in range(4)]
        j = r["block"] % 4
        v = (f"Each row lists the two return values for inputs that differ only in {t}. "
             f"The first output is for {t}=0 and the second is for {t}=1.\n" +
             "\n".join(lines[j:] + lines[:j]) + "\nDoes at least one row contain different return values?")
        yield from ask(r, "t", "V", v, r["F"])
