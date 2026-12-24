"""Official HF chat templates. Check each candidate against joint tokenization."""
from prompts import candidate_ids


def load(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if not tok.chat_template:
        raise ValueError("missing chat template")
    return tok, dict(template=tok.chat_template)


def render(tok, message, labels):
    chat = tok.apply_chat_template([dict(role="user", content=message)],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(chat, add_special_tokens=False)["input_ids"]
    candidates = {c: candidate_ids(tok, chat, c) for c in labels}
    if any(tok.decode(v).strip() != c for c, v in candidates.items()):
        raise ValueError("candidate decode mismatch")
    return chat, ids, candidates
