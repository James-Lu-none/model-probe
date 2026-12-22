"""Prompt construction (Section 5.2) and read-position location (Section 6.1)."""
from __future__ import annotations

PREFIX = ("The following Python function takes three independent integer bits, each 0 or 1.\n"
          "Intermediate values follow Python integer semantics. Only its return value is observed.\n"
          "<code>\n{source}</code>")
END_MARKER = "</code>"

QUESTIONS = {
    "QS": ("Starting at the return expression, follow variable definitions and include every operand, "
           "condition and both branches. Without simplification, is input {name} reached?"),
    "QF": "Can changing only {name} change the return value for at least one fixed setting of the other inputs?",
    "QN": ("Only {name} is private. All other inputs are public. The policy requires identical return values "
           "whenever public inputs are equal. Does this function satisfy the policy for all inputs?"),
}
MAPPINGS = {
    "AyesBno": "A means Yes. B means No. Answer with A or B only.",
    "ByesAno": "B means Yes. A means No. Answer with A or B only.",
}
GOLD_FIELD = {"QS": "S", "QF": "F", "QN": "N"}
ASSISTANT_PREFIX = ""  # fixed assistant opening: generation prompt only, then the candidate
CANDIDATES = ("A", "B")


def user_message(source: str, task: str, name: str, mapping: str) -> str:
    return PREFIX.format(source=source) + "\n" + QUESTIONS[task].format(name=name) + "\n" + MAPPINGS[mapping]


def build_text(tok, source, task, name, mapping):
    msgs = [{"role": "user", "content": user_message(source, task, name, mapping)}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + ASSISTANT_PREFIX


def encode_with_boundary(tok, text: str):
    """Return ids and index of the last token lying fully inside ...</code> (inclusive)."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    end_char = text.index(END_MARKER) + len(END_MARKER)
    pos = max(i for i, (s, e) in enumerate(enc["offset_mapping"]) if e <= end_char and e > s)
    merged = any(s < end_char < e for s, e in enc["offset_mapping"])
    return enc["input_ids"], pos, merged, enc["offset_mapping"]


def candidate_ids(tok, text: str, cand: str):
    """Token ids that continue `text` with `cand`; verified against joint tokenization."""
    base = tok(text, add_special_tokens=False)["input_ids"]
    full = tok(text + cand, add_special_tokens=False)["input_ids"]
    if full[: len(base)] != base:
        raise AssertionError("candidate changes the tokenization of the prompt")
    return full[len(base):]
