"""Construct jobs from frozen generations. No calls to generate or new chat turns for position scores."""
from collections import defaultdict
import inspect
import math

from lsf_confirm_data import require
from sdc_reason_backend import readout_prompts
from sdc_reason_design import tokens
from sdc_recover_parse import answer, parse_table


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def position(tok, ids, text, parsed):
    """Locate the first token containing the natural answer. Preserve its leading space."""
    if not parsed["answer_parseable"]:
        return {"skip": "unparsed"}
    start, end = parsed["answer_start"], parsed["answer_end"]
    label = text[start:end]
    if label in ("0", "1"):
        choices = ["0", "1"]
    elif label.isupper():
        choices = ["NO", "YES"]
    elif label.islower():
        choices = ["no", "yes"]
    elif label.istitle():
        choices = ["No", "Yes"]
    else:
        return {"skip": "mixed_case"}
    lo, hi = 0, len(ids)
    while lo+1 < hi:
        mid = (lo+hi)//2
        if len(decode(tok, ids[:mid])) <= start:
            lo = mid
        else:
            hi = mid
    prefix = decode(tok, ids[:lo])
    lead = text[len(prefix):start]
    if not text.startswith(prefix) or lead.strip():
        return {"skip": "merged_prefix"}
    candidates = [tokens(tok, lead+c) for c in choices]
    observed = candidates[parsed["natural"]]
    if ids[lo:lo+len(observed)] != observed:
        return {"skip": "unaligned_answer"}
    for name, candidate in zip(choices, candidates, strict=True):
        if not candidate or decode(tok, ids[:lo]+candidate) != text[:start]+name:
            return {"skip": "boundary_mismatch"}
    if candidates[0][0] == candidates[1][0]:
        return {"skip": "shared_first_token"}
    return dict(index=lo, labels=choices, lead=lead, candidates=candidates)


def prepare(tok, mode, r, pair, sample):
    text, truncated = sample["text"], sample["truncated"]
    ids = sample["generated_ids"] if truncated else sample["generated_ids"][:-1]
    require(decode(tok, ids) == text, "generation text does not match token IDs")
    info = answer(text, truncated, len(pair) == 1)
    work = text[:info["boundary"]] if info["reasoning_available"] else ""
    if work and decode(tok, sample["work_ids"]) == work:
        work_ids = sample["work_ids"]
    else:
        work_ids = tokens(tok, work) if work else []
    require(decode(tok, work_ids) == work, "invalid recovered prefix")
    # A table can be complete even if the final answer is missing or truncated.
    table = None
    applicable = mode == "R2" and len(pair) == 2
    if applicable:
        table = parse_table(text, r["t"], r["u"], r["size"])
    return dict(**info, question=pair[0]["question"], work_ids=work_ids, canonical_table=table,
                table_parseable=table is not None if applicable else None,
                position=position(tok, ids, text, info),
                repair=bool(work_ids and work_ids != sample["work_ids"]),
                neutral=bool(work_ids and len(work_ids) != len(sample["work_ids"])))


def position_logits(backend, prefix, candidates):
    """Teacher-force both continuations, sharing the first forward. Save raw logits and log P."""
    torch, model = backend.torch, backend.net
    requests = defaultdict(list)
    result = [[], []]
    for i, seq in enumerate(candidates):
        for j, token in enumerate(seq):
            requests[tuple(seq[:j])].append((i, token))
    kwargs = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    with torch.inference_mode():
        for extra, jobs in requests.items():
            context = prefix+list(extra)
            require(len(context) < model.config.max_position_embeddings, "answer outside context")
            inputs = torch.tensor([context], dtype=torch.long, device=model.device)
            logits = model(input_ids=inputs, use_cache=False, **kwargs).logits[0,-1].float()
            logp = torch.log_softmax(logits, dim=-1)
            argmax = int(logits.argmax().item())
            for i, token in jobs:
                result[i].append(dict(token=token, logit=logits[token].item(),
                                      logp=logp[token].item(), argmax=argmax))
    return result


def score(backend, job, plan, sample, neutral):
    result = {}
    if job["repair"]:
        n = len(plan["tails"])
        prompts = readout_prompts(plan, job["work_ids"], neutral)
        scores = backend.score(backend.net, prompts if job["neutral"] else prompts[:n], n)
        result["scores"] = scores[:n]
        if job["neutral"]:
            result["neutral"] = scores[n:]
    pos = job["position"]
    if "index" in pos:
        prefix = plan["prompt_ids"] + sample["generated_ids"][:pos["index"]]
        result["position"] = position_logits(backend, prefix, pos["candidates"])
    return result


def position_metrics(job, result):
    pos = job["position"]
    if "skip" in pos:
        return None
    evidence = result["position"]
    sums = []
    for seq, records in zip(pos["candidates"], evidence, strict=True):
        require([rec["token"] for rec in records] == seq, "wrong answer tokens")
        require(all(math.isfinite(rec["logit"]) and math.isfinite(rec["logp"]) and rec["logp"] <= 0
                    for rec in records), "nonfinite position score")
        sums.append(sum(rec["logp"] for rec in records))
    no, yes = (seq[0] for seq in evidence)
    require(no["argmax"] == yes["argmax"] and math.exp(no["logp"])+math.exp(yes["logp"]) <= 1.00001,
            "different next-token distributions")
    margin = sums[1]-sums[0]
    return dict(logp=sums, score=margin, pred=int(margin > 0) if margin else -1,
                first_margin=yes["logit"]-no["logit"],
                reproduces_greedy=all(r["argmax"] == r["token"] for r in evidence[job["natural"]]))
