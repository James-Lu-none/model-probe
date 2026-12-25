"""Finite Semantic Dependency Composition pilot. Only generated sources are executed."""
from collections import Counter
from functools import lru_cache
from itertools import product
import random

from lsf_confirm_data import require
from prompts import MAPPINGS

BITS = (0, 1)
STAGES = ("A0", "A", "B")
COUNTS = dict(A0=2880, A=1840, B=4864)
SEED = 20261226
OPS = ("xor", "and")
SYMBOL = dict(xor="^", **{"and": "&", "or": "|"})
VARIANTS = ("literal", "rename", "position", "recoded", "arithmetic")


def bit_op(op, a, b):
    return {"xor": a ^ b, "and": a & b, "or": a | b}[op]


def baseline(op, a, b, c, d):
    return a ^ b if op == "xor" else (a & d) ^ (b & c) ^ (a & b)


def source(args, statements):
    return f"def f({', '.join(args)}):\n    " + "\n    ".join(statements) + "\n"


def oracle(row):
    """Independent Python oracle over dynamic inputs, including both local truth tables.

    Called only by generate() on the closed grammar below, never on archive or CLI input.
    Instrument the return to observe locals without changing the printed program.
    """
    code = row["source"].replace("return ", "return h, k, ")
    env = {"__builtins__": {}}
    exec(code, env)
    t, u = row["t"], row["u"]
    size = row["size"]
    table = []
    for w, x, y in product(range(size), BITS, BITS):
        args = {t: x, u: y}
        if size > 1:
            args["w"] = w
        h, k, out = env["f"](**args)
        require({h, k, out} <= {0, 1}, "non-bit result")
        table.append(dict(w=w, x=x, y=y, h=h, k=k, out=out))
    row["table"] = table
    ws = {}
    for name in ("h", "k", "out"):
        for role, stride in (("t", 2), ("u", 1)):
            ws[name + "_" + role] = sorted({v["w"] for i, v in enumerate(table)
                                             if v[name] != table[i ^ stride][name]})
    row["witness"] = ws
    if row["stage"] in ("A0", "B"):
        expected = dict(h_t=[], k_t=[], out_t=[], out_u=list(range(size)), h_u=[], k_u=[])
        for w in range(size):
            a, b = row["left"][w], row["right"][w] ^ row["e"]
            for key, flag in (("h_t", a), ("k_t", b),
                              ("out_t", baseline(row["op"], a, b, row["c"], row["d"]))):
                if flag:
                    expected[key].append(w)
        require(ws == expected and sum(v["out"] for v in table) == 2*size, "derivative or pad")
    return row


def a0_rows():
    for a, b, c, d, op in product(BITS, BITS, BITS, BITS, OPS):
        for variant in VARIANTS:
            t, u = ("y", "x") if variant == "rename" else ("x", "y")
            def lit(v):
                return f"(1 - {1-v})" if variant == "recoded" else str(v)
            paths = [f"h = ({t} & {lit(a)}) ^ {lit(c)}", f"k = ({t} & {lit(b)}) ^ {lit(d)}"]
            reverse = variant == "position"
            if reverse:
                paths.reverse()
            first, last = ("k", "h") if reverse else ("h", "k")
            body = paths + [f"return {u} ^ ({first} {SYMBOL[op]} {last})"]
            if variant == "arithmetic":
                merge = "(h + k) % 2" if op == "xor" else "h * k"
                body = [f"h = ({t} * {a} + {c}) % 2", f"k = ({t} * {b} + {d}) % 2",
                        f"return ({u} + {merge}) % 2"]
            yield oracle(dict(stage="A0", kind="baseline", block=2*a+b, variant=variant,
                              id=f"a0-{a}{b}{c}{d}-{op}-{variant}", op=op, a=a, b=b, c=c, d=d,
                              left=[a], right=[b], e=0, size=1, t=t, u=u,
                              source=source(("y", "x") if reverse else ("x", "y"), body)))


def mask(size, weight, rng):
    active = rng.sample(range(size), weight)
    return tuple(int(i in active) for i in range(size))


def ability_rows(rng):
    for op, x, y, form in product((*OPS, "or"), BITS, BITS, range(4)):
        left = f"(1 - {1-x})" if form & 1 else str(x)
        right = f"(1 - {1-y})" if form & 2 else str(y)
        yield dict(stage="A", kind="boolean", block=2*x+y, id=f"bool-{op}-{x}{y}-{form}",
                   op=op, expr=f"{left} {SYMBOL[op]} {right}", gold=bit_op(op, x, y))

    for block in range(8):
        t, u = (("x", "y"), ("u", "v"), ("s", "r"), ("i", "j"))[block % 4]
        if block >= 4:
            t, u = u, t
        for raw, invert in product(BITS, repeat=2):
            e = raw ^ invert
            literal = f"(1 - {raw})" if invert else str(raw)
            body = [f"h = {t}", f"k = {u}", f"return (h, k)[{literal}]"]
            yield oracle(dict(stage="A", kind="selector", block=block, t=t, u=u, e=e,
                              size=1, id=f"select-{block}-{raw}{invert}", source=source((t, u), body)))
        # Four target-status cells prevent inference of one target from the other.
        for first, second in product(BITS, repeat=2):
            a = mask(4, first*(1+block % 4), rng)
            b = mask(4, second*(1+(block+2) % 4), rng)
            paths = [f"h = {t} & {a}[w]", f"k = {u} & {b}[w]"]
            if block % 2:
                paths.reverse()
            args = (u, t, "w") if block % 3 else (t, u, "w")
            row = oracle(dict(stage="A", kind="local", block=block, t=t, u=u, size=4,
                              id=f"local-{block}-{first}{second}", left=list(a), right=list(b),
                              source=source(args, paths + ["return h ^ k"])))
            for role, bits in (("t", a), ("u", b)):
                require(row["witness"]["out_"+role] == [i for i in range(4) if bits[i]], "local")
            yield row


@lru_cache(None)
def pool():
    affine = {tuple(((s & i).bit_count() % 2) ^ c for i in range(8))
              for s in range(1, 8) for c in BITS}
    masks = tuple(v for v in product(BITS, repeat=8) if sum(v) == 4 and v not in affine)
    require(len(masks) == 56, "wrong non-affine population")
    return masks


def overlap(a, b):
    return sum(i*j for i, j in zip(a, b, strict=True))


def complement(a):
    return tuple(1-i for i in a)


def composition_rows(rng):
    # A single random match for each j=2,3; complementary partners share the block.
    # Invert the printed switch and reverse B indexing independently in each quartet.
    # Sample complement classes without replacement, then choose an orientation.
    classes = [v for v in pool() if v[0] == 0]
    for block, rep in enumerate(rng.sample(classes, 12)):
        a = rng.choice((rep, complement(rep)))
        near, mid = [rng.choice([b for b in pool() if overlap(a, b) == j]) for j in (3, 2)]
        invert, reverse = block % 2, (block // 2) % 2
        t, u = (("x", "y"), ("s", "r"), ("v", "u"))[block // 4]
        if block % 3 == 1:
            t, u = u, t
        for j, b in enumerate((complement(a), complement(near), mid, near, a)):
            require(overlap(a, b) == j, "overlap")
            for op, e, c in product(OPS, BITS, BITS):
                raw = e ^ invert
                switch = f"(1 - {raw})" if invert else str(raw)
                second = f"{b[::-1]}[7 - w]" if reverse else f"{b}[w]"
                paths = [f"h = ({t} & {a}[w]) ^ {c}", f"k = {t} & ({second} ^ {switch})"]
                if block % 3 == 2:
                    paths.reverse()
                body = paths + [f"return {u} ^ (h {SYMBOL[op]} k)"]
                args = (t, u, "w") if block % 3 else (u, t, "w")
                # Size of the final witness set from cardinalities alone.
                inter = 4-j if e else j
                count = 8-2*inter if op == "xor" else (4-inter if c else inter)
                # Near vs endpoint, fixed op, baseline, gate, same first mask.
                empty_j = (4 if e == 0 else 0) if op == "xor" else (4 if e != c else 0)
                balanced = j in (empty_j, 3 if empty_j == 4 else 1)
                diag = block < 8 and balanced and empty_j == 4 and c == 0
                row = oracle(dict(stage="B", block=block, kind="compose", size=8, t=t, u=u,
                                  id=f"b-{block:02}-{j}-{op}-{e}{c}", j=j, op=op, e=e, c=c, d=0,
                                  left=list(a), right=list(b), raw=raw, invert=invert, reverse=reverse,
                                  balanced=balanced, diagnostic=diag, identity=(j == 2 and c == 0),
                                  source=source(args, body)))
                require(len(row["witness"]["out_t"]) == count, "overlap count")
                yield row


def generate():
    rows = [*a0_rows(), *ability_rows(random.Random(SEED)), *composition_rows(random.Random(SEED+1))]
    require(len({r["id"] for r in rows}) == len(rows), "duplicate program ID")
    for b in range(12):
        for op, e, c in product(OPS, BITS, BITS):
            panel = [r for r in rows if r["stage"] == "B" and r["balanced"] and
                     (r["block"], r["op"], r["e"], r["c"]) == (b, op, e, c)]
            require(sorted(len(r["witness"]["out_t"]) for r in panel) ==
                    [0, 2 if op == "xor" else 1], "unbalanced or incorrect minimal pair")
    return rows


def ask(r, task, text, gold, role="t", cell=None, numeric=False):
    qid = f"{r['id']}/{task}/{role}/{cell}"
    target = r.get(role, role)
    if r["kind"] == "boolean":
        prefix = "Evaluate this Python expression.\n"
    else:
        domain = f"{r['t']} and {r['u']} are independent integer bits (0 or 1)."
        if r["size"] > 1:
            domain += f" w is an independent integer from 0 through {r['size']-1}."
        prefix = f"Python. {domain}\n{r['source']}\n"
    mappings = {"numeric": "Answer with 0 or 1 only."} if numeric else MAPPINGS
    for key, suffix in mappings.items():
        yield dict(program=r["id"], block=r["block"], task=task, role=role, target=target,
                   cell=cell, question=qid, id=qid+"/"+key, gold=int(gold), mapping=key,
                   message=prefix+text+"\n"+suffix)


def dependency(r, role="t", aid=""):
    name = r[role]
    text = (f"Is there at least one fixed assignment of all other inputs for which changing "
            f"only {name} from 0 to 1 changes the return value?")
    prefix = ""
    if aid:
        # For every B return, y is a final XOR pad. y=0 suffices for both directions.
        fields = {"paths": ("h", "k"), "outputs": ("out",), "placebo": ("tag1", "tag2")}[aid]
        label = {"paths": "local values", "outputs": "out is the return value",
                 "placebo": "unrelated row tags, ignore them"}[aid]
        prefix = f"Reference at {r['u']}=0 ({label})\nw {name} {' '.join(fields)}\n"
        for v in r["table"][::2]:
            codes = dict(tag1=v["w"] % 2, tag2=v["w"] // 2 % 2)
            vals = [v["w"], v["x"], *((v | codes)[k] for k in fields)]
            prefix += " ".join(map(str, vals))+"\n"
    yield from ask(r, aid or "dep", prefix+text, bool(r["witness"]["out_"+role]), role)


def execution(r):
    for i, v in enumerate(r["table"]):
        args = f"{r['t']}={v['x']}, {r['u']}={v['y']}"
        if r["size"] > 1:
            args += f", w={v['w']}"
        yield from ask(r, "exec", f"What does f({args}) return?", v["out"], "out", i, True)
        for path in ("h", "k"):
            # One row per distinct local input. A.k reads u, all other paths read t.
            if v["x" if r["kind"] == "local" and path == "k" else "y"] == 0:
                yield from ask(r, "local", f"In f({args}), what is {path} just before return?",
                               v[path], path, i, True)


def witness(r, role):
    for w in range(r["size"]):
        text = (f"With w={w}, is there any fixed setting of the remaining input such that "
                f"changing only {r[role]} from 0 to 1 changes the return value?")
        yield from ask(r, "witness", text, w in r["witness"]["out_"+role], role, w)


def questions(rows, stage):
    for r in rows:
        if r["stage"] != stage:
            continue
        if r["kind"] == "boolean":
            yield from ask(r, "boolean", r["expr"], r["gold"], "out", numeric=True)
            continue
        yield from dependency(r)
        if stage != "B":
            yield from dependency(r, "u")
        if stage == "A0":
            yield from ask(r, "negative", f"Does changing only {r['t']} from 0 to 1 leave the "
                           "return value unchanged for EVERY fixed assignment of the other input?",
                           not r["witness"]["out_t"])
            for path in ("h", "k"):
                yield from ask(r, "pathdep", f"Can changing only {r['t']} from 0 to 1 change "
                               f"{path} just before return, with all other inputs held fixed?",
                               r["witness"][path+"_t"] != [], path)
            yield from execution(r)
        elif stage == "A" and r["kind"] == "local":
            yield from execution(r)
            for role in ("t", "u"):
                yield from witness(r, role)
        elif stage == "B":
            if r["j"] in (1, 3):
                cutoff = 4 if r["op"] == "xor" else 2
                yield from ask(r, "threshold", f"For more than {cutoff} distinct values of w, "
                               f"can changing only {r['t']} from 0 to 1 change the return value "
                               f"with {r['u']} held fixed?", len(r["witness"]["out_t"]) > cutoff)
            if r["identity"] or r["diagnostic"]:
                yield from witness(r, "t")
            if r["diagnostic"]:
                yield from execution(r)
                for aid in ("paths", "outputs", "placebo"):
                    yield from dependency(r, aid=aid)


def audit(rows):
    result = {}
    for stage in STAGES:
        plan = list(questions(rows, stage))
        require(len(plan) == len({q["id"] for q in plan}) == COUNTS[stage], "plan count")
        require(len({q["message"] for q in plan}) == len(plan), "duplicate rendered question")
        result[stage] = dict(scores=len(plan), tasks=dict(Counter(q["task"] for q in plan)))
    b = [r for r in rows if r["stage"] == "B"]
    require(len({min(tuple(r["left"]), complement(r["left"])) for r in b}) == 12, "mask classes")
    for flag, count in (("identity", 48), ("diagnostic", 32), ("balanced", 192)):
        require(sum(r[flag] for r in b) == count, flag+" panel")
    for op in OPS:
        require(Counter(len(r["witness"]["out_t"]) for r in b if r["identity"] and r["op"] == op)
                == {4 if op == "xor" else 2: 24}, "identity count")
    return result
