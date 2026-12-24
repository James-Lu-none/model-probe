"""Devstral uses the same native Tekken request and prefix checks as truth_cell_scores."""
from importlib.metadata import version

from experiment import sha256


def load(path):
    from truth_table_diagnostic import MistralChat
    vocab = path / "tekken.json"
    # No generation or padding. Only the chat encoder is used.
    return MistralChat(vocab, None), dict(tekken_sha256=sha256(vocab),
                                         mistral_common=version("mistral-common"))


def render(tok, message, labels):
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from truth_cell_scores import encode_question
    ids, candidates = encode_question(tok, message, labels)
    chat = tok.tokenizer.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
    return chat, ids, candidates
