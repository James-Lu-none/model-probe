"""Frozen exploratory follow-up on the complete, previously observed SDC A0/A."""
from itertools import groupby
import re

from adapters.base import encode
from lsf_confirm_data import require
from prompts import candidate_ids, MAPPINGS
from sdc_data import generate, questions

BASE = "c93a5c2fbc0cdd259b2dbcdac41dbceb3fea8cf4"
R0_MANIFEST = "ba02e173b0ed855ee97ceab3bdff329ab1b5d86d00b2e1374e669fa797802123"
R0_SEALS = dict(A0="82ec8d5289f357c6eb60dfaaf5eac4a2bb283721a50eb32b1456f1da03c3e0ce",
                A="c9e6fa876560d92c2974b04e8feb073eccf755eab4e865b9085bf5e291c70f46")
STAGES = ("A0", "A")
MODES = ("R1", "R2")
READOUTS = ("R0", "P", "R1", "N1", "R2", "N2")
BATCH = 8
LIMITS = dict(selection=.80, dependency=.85, targets=.75, mapping=.90,
              nonconstant_execution=.70, format=.95)
PROTOCOL = dict(
    version="SDC-reason-1", population="All 3536 logical A0/A questions. Exploratory, no Stage B.",
    baseline=BASE, manifest=R0_MANIFEST, gates=LIMITS, batch=BATCH,
    decode="greedy, EOS or budget, 1536 tokens semantic, 512 numeric",
    scoring="Paired semantic log odds. Ties incorrect. Natural finals reported separately. "
            "Invalid generations count as failures in capability gates. Raw comparisons retain all questions.",
    format="Unique final line, nonempty work, EOS within budget. R2 semantic tasks also need "
           "three complete bit strings. Missing delimiter gives both follow-ups an empty assistant turn.",
    controls="P direct paraphrase. N1/N2 neutral tokens replace assistant work at exact length.",
    primary="R1 and R2 evaluated separately. No threshold tuning or selection of best mapping.",
    hypothesis="Additional computation restores target discrimination and context-dependent edit signs.",
    rules="Each mode must pass all capability checks. R2 also requires valid structured records. "
          "A0 edit effects descriptive. No population inference, causal claim or change to previous gate.",
    budget=dict(logical=3536, semantic=1184, numeric=2352, generations=7072,
                new_scores=23600, reused_scores=4720))
NEUTRAL = ("The museum has an entrance hall. Visitors walk along a corridor to a courtyard. "
           "A wooden bench stands beneath a window. Light falls across the floor. ")
FINAL = re.compile(r"(?im)^[ \t]*FINAL[ \t]*:[ \t]*")
FIELD = re.compile(r"(?im)^[ \t]*(H|K|OUT)[ \t]*:[ \t]*([^\n]*)$")


def dataset():
    rows = {r["id"]: r for r in generate() if r["stage"] in STAGES}
    items = []
    for stage in STAGES:
        for _, qs in groupby(questions(rows.values(), stage), lambda q: q["question"]):
            pair = list(qs)
            q = pair[0]
            require([p["mapping"] for p in pair] == (["numeric"] if q["mapping"] == "numeric"
                                                     else list(MAPPINGS)), "mapping order")
            require(len({p["message"].rsplit("\n", 1)[0] for p in pair}) == 1, "mapping text")
            items.append(dict(stage=stage, pair=pair))
    require(len(items) == 3536 and sum(len(i["pair"]) for i in items) == 4720, "coverage")
    return rows, items


def paraphrase(r, q, body):
    prefix, last = body.rsplit("\n", 1)
    task = q["task"]
    t = q["target"]
    if task == "boolean":
        return "What is the value of this Python expression?\n" + last
    if task == "exec":
        text = "Give the returned bit for " + last.removeprefix("What does ").removesuffix(" return?") + "."
    elif task == "local":
        text = f"Give the bit stored in {t} at the end of " + last.split(", what is")[0][3:] + "."
    elif task == "negative":
        text = f"For every choice of the other input, are the outputs at {t}=0 and {t}=1 identical?"
    else:
        context = f"Restrict w to {q['cell']}. " if task == "witness" else ""
        value = f"the final value of {t}" if task == "pathdep" else "the output"
        variable = r["t"] if task == "pathdep" else t
        text = (context + f"Can two calls that differ only in {variable} give different values "
                f"for {value}?")
    return prefix+"\n"+text


def request(r, q, mode):
    body = q["message"].rsplit("\n", 1)[0]
    numeric = q["mapping"] == "numeric"
    if mode == "P":
        return paraphrase(r, q, body)+"\n"+q["message"].rsplit("\n", 1)[1]
    if mode == "R1":
        instruction = "Analyze the question carefully. Explain how you get the answer."
    elif numeric:
        instruction = ("Evaluate the operands, apply each Python operation in order, "
                       "then identify the requested bit. Show your calculations.")
    else:
        order = f"{r['t']},{r['u']}"
        if r["size"] > 1:
            order = "w,"+order
        n = len(r["table"])
        instruction = (
            "Identify the variable being changed. Evaluate the FULL program table over the entire "
            "input domain, even when the question fixes w. Use ascending lexicographic order of "
            f"({order}) with the rightmost input varying fastest. Write exactly three lines "
            "beginning with H:, K: and OUT: for h, k and the return value respectively. "
            f"After each colon write exactly {n} consecutive bits, one per call. "
            "Then compare calls differing only in the specified variable. Apply any restriction "
            "in the question and explain your conclusion.")
    answers = "0 or 1" if numeric else "Yes or No"
    return f"{body}\n\n{instruction}\nEnd with a separate line FINAL: <answer> where <answer> is {answers}."


def tokens(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]


def render(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def continuation(tok, user, opening, q):
    """Split at the assistant content boundary. Never tokenize the generated work again."""
    marker = "SDC_WORK_SLOT_918"
    follow = "Give only the answer to the original question. " + q["message"].rsplit("\n", 1)[1]
    full = render(tok, [user, dict(role="assistant", content=marker), dict(role="user", content=follow)])
    before, tail = full.split(marker)
    require(before == opening, "incompatible assistant boundary")
    labels = "01" if q["mapping"] == "numeric" else "AB"
    cand = {c: candidate_ids(tok, full, c) for c in labels}
    require(all(len(ids) == 1 for ids in cand.values()) and len({v[0] for v in cand.values()}) == 2,
            "readout tokens")
    tail_ids = tokens(tok, tail)
    require(tail_ids and tokens(tok, full)[-len(tail_ids):] == tail_ids, "tail boundary")
    return dict(mapping=q["mapping"], rendered=tail, prompt_ids=tail_ids, candidate_ids=cand)


def plan_item(tok, rows, item, mode):
    pair = item["pair"]
    q = pair[0]
    r = rows[q["program"]]
    if mode == "P":
        return dict(question=q["question"], direct=[encode(tok, dict(p, message=request(r, p, mode)))
                                                    for p in pair])
    user = dict(role="user", content=request(r, q, mode))
    opening = render(tok, [user])
    return dict(question=q["question"], rendered=opening, prompt_ids=tokens(tok, opening),
                budget=512 if q["mapping"] == "numeric" else 1536,
                tails=[continuation(tok, user, opening, p) for p in pair])


def parse(text, truncated, numeric):
    """Separate final line from work. Invalid free answers never get imputed from log odds."""
    marks = list(FINAL.finditer(text))
    # Without a reliable boundary the text may contain an unmarked answer.
    # Retain the raw generation but supply no work to either matched readout.
    work = text[:marks[0].start()] if marks else ""
    answer = text[marks[0].end():].strip().lower() if len(marks) == 1 else ""
    legal = {"0": 0, "1": 1} if numeric else {"no": 0, "yes": 1}
    pred = legal.get(answer, -1) if not truncated and work.strip() else -1
    return work, pred


def table_result(work, r, q):
    """Validate R2 tables and derive exactly the predicate asked, including negative polarity."""
    found = FIELD.findall(work)
    fields = {name.lower(): bits.strip() for name, bits in found}
    n = len(r["table"])
    if (len(found) != 3 or set(fields) != {"h", "k", "out"} or
            any(len(v) != n or set(v)-set("01") for v in fields.values())):
        return None
    path = q["task"] == "pathdep"
    field = q["role"] if path else "out"
    stride = 2 if path or q["role"] == "t" else 1
    ws = sorted({i//4 for i in range(n) if fields[field][i] != fields[field][i ^ stride]})
    answer = q["cell"] in ws if q["task"] == "witness" else bool(ws)
    if q["task"] == "negative":
        answer = not answer
    correct = {k: sum(int(bit) == v[k] for bit, v in zip(bits, r["table"], strict=True))
               for k, bits in fields.items()}
    return dict(bits=fields, cells=n, correct=correct, witness=ws, indirect=int(answer),
                output_exact=correct["out"] == n, paths_exact=correct["h"] == correct["k"] == n,
                exact=all(v == n for v in correct.values()))
