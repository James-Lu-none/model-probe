"""Gold-blind parsing. Offsets always refer to the original decoded generation."""
import re
from itertools import product

from sdc_reason_design import parse as strict_parse

# An answer must be a terminal statement. No search for a convenient Yes/No in the work.
_MARK = r"[\s*`_#>\"'“‘(]*"
_LABEL = (r"(?:(?:therefore|thus|hence|so|in conclusion)[, ]+)?"
          r"(?:the\s+)?(?:final(?:\s+answer)?|answer)(?:[ \t*_`]*(?:is\b|[:=：]))")
_HEAD = re.compile(r"(?im)(?:^|(?<=[.!?])[ \t]+)[ \t*`_#>]*" + _LABEL)
# A value may be followed by clause punctuation ("yes, because ..."); terminality is
# checked separately on the suffix after the last value.
_VALUE = re.compile(_MARK+r"(?P<value>yes|no|[01])(?=[\s.*`_!。,，;；:：)\]\"'”’]|$)", re.I)
_END = re.compile(r"[\s.*`_!。)\]\"'”’]*")
_LEGAL = ({"yes": 1, "no": 0}, {"0": 0, "1": 1})


def answer(text, truncated, numeric):
    """Separate natural-answer extraction from the presence of usable work."""
    result = dict(answer_parseable=False, reasoning_available=False, natural=-1,
                  boundary=None, answer_start=None, answer_end=None, status="UNRESOLVED")
    if truncated:
        return dict(result, reason="truncated")
    heads = list(_HEAD.finditer(text))
    legal = _LEGAL[int(numeric)]
    if not heads:
        return dict(result, reason="missing_marker")
    # Phrases such as "the final answer is determined by ..." carry no value. They stay in
    # the work and are ignored; only heads followed by an explicit value are answers.
    valued = [(h, v) for h in heads if (v := _VALUE.match(text, h.end()))]
    if not valued:
        last = heads[-1]
        # A clear delimiter with an absent answer can still separate useful work.
        if not text[last.end():].strip():
            cut = last.start()
            return dict(result, boundary=cut, reasoning_available=bool(text[:cut].strip()),
                        reason="empty_answer")
        return dict(result, reason="invalid_answer")
    values = [v for _, v in valued]
    if any(v["value"].lower() not in legal for v in values):
        return dict(result, reason="invalid_answer")
    if len({v["value"].lower() for v in values}) > 1:
        return dict(result, reason="conflicting_answers")
    last = values[-1]
    if not _END.fullmatch(text[last.end():]):
        return dict(result, reason="ambiguous_suffix")
    value = legal[last["value"].lower()]
    cut = valued[0][0].start()
    old_work, old = strict_parse(text, False, numeric)
    tier = "STRICT" if old == value and old_work == text[:cut] else "RELAXED"
    return dict(result, boundary=cut, reasoning_available=bool(text[:cut].strip()),
                natural=value, answer_parseable=True, answer_start=last.start("value"),
                answer_end=last.end("value"), status=tier, reason="ok")


def clean(cell):
    return cell.strip().strip("*`_").strip().lower()


def bits(value, n):
    s = clean(value)
    if s.startswith(("[", "(")):
        if not s.endswith("]" if s[0] == "[" else ")"):
            return None
        s = s[1:-1].strip()
    if not re.fullmatch(r"[01]+(?:(?:\s*,\s*|\s+)[01]+)*", s):
        return None
    s = re.sub(r"[,\s]", "", s)
    return s if len(s) == n else None


def markdown(block, t, u, size):
    """Require explicit input labels and complete keys. Row and column order may differ."""
    labels = [t, u] if size == 1 else ["w", t, u]
    columns = ["h", "k", "out"]
    names = [("out" if x in ("return", "output") else x) for x in block[0]]
    if sorted(names) != sorted(labels+columns):
        return None
    by_key = {}
    for row in block[1:]:
        if row and all(re.fullmatch(r":?-{2,}:?", value) for value in row):
            continue
        if len(row) != len(names):
            return None
        values = dict(zip(names, row, strict=True))
        key = tuple(values[name] for name in labels)
        if key in by_key or any(values[k] not in ("0", "1") for k in columns):
            return None
        by_key[key] = values
    keys = [(str(a), str(b)) if size == 1 else (str(w), str(a), str(b))
            for w, a, b in product(range(size), range(2), range(2))]
    if set(by_key) != set(keys):
        return None
    return {c: "".join(by_key[k][c] for k in keys) for c in columns}


def parse_table(text, t, u, size):
    """Return canonical H/K/OUT or None. This interface receives no oracle values."""
    n = 4*size
    found, vectors, blocks = [], {}, []
    current = []
    for line in [*text.splitlines(), ""]:
        if "|" in line:
            cells = [clean(v) for v in line.strip().strip("|").split("|")]
            if cells[0] in ("h", "k", "out", "output") and len(cells) == 2:
                line = cells[0]+":"+cells[1]
            else:
                current.append(cells)
                continue
        if current:
            if any(set(row) & {"h","k","out","output","return"} for row in current):
                blocks.append(current)
            current = []
        m = re.fullmatch(r"(?i)[\s*`_>-]*(h|k|out|output)[\s*`_]*[:=：](.*)", line)
        if m:
            name = m[1].lower().replace("output", "out")
            vector = bits(m[2], n)
            if vector is None:
                # Single assignments and formulas in prose are not vector declarations.
                if len(re.findall("[01]", m[2])) >= 2 and re.fullmatch(r"[\s01,.*`_()\[\]]+", m[2]):
                    return None
                continue
            if name in vectors:
                return None
            vectors[name] = vector
    if vectors:
        if set(vectors) != {"h", "k", "out"}:
            return None
        found.append(vectors)
    for block in blocks:
        parsed = markdown(block, t, u, size)
        if parsed is None:
            return None
        found.append(parsed)
    if len(found) != 1:
        return None
    return "\n".join(f"{k.upper()}: {found[0][k]}" for k in ("h", "k", "out"))
