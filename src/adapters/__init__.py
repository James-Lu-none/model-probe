"""Tokenizer adapters are imported without loading torch or contacting the Hub."""
from . import huggingface, mistral

ADAPTERS = {"huggingface": huggingface, "mistral": mistral}
