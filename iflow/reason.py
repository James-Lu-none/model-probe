"""One free generation per question. Neither mapping is shown during generation."""
import re

from lsf_confirm_data import require
from prompts import MAPPINGS
from sdc_reason import score_item
from sdc_reason_backend import split_response
from sdc_reason_design import continuation, render, tokens, parse
from sdc_recover_parse import answer
from sdc_recover_score import prepare, position_logits, position_metrics, decode
from .design import KEYS, CELLS, question

BUDGET = 2048
LIMIT = 4096
BATCH = 2


def plans(tok, rows):
    for cell in CELLS:
        for row in rows:
            for j in range(2):
                user = dict(role='user', content=question(row, cell, j))
                text = render(tok, [user])
                tails = [] if cell == 'N' else [
                    continuation(tok, user, text, dict(mapping=m, message=user["content"]+"\n"+msg))
                    for m, msg in MAPPINGS.items()]
                yield dict(id=row['id'], cell=cell, j=j, rendered=text,
                           prompt_ids=tokens(tok, text), budget=BUDGET, tails=tails)


def table(text, labels):
    """Gold blind. Keyed rows may be permuted. Reject duplicates and invalid keys."""
    rows = {}
    for line in text.splitlines():
        fields = [s.strip().strip(' *`').strip() for s in
                  re.split(r'[,|]', line.strip().strip('|'))]
        if len(fields) < 3 or not all(re.fullmatch(r'[+-]?\d+', v) for v in fields[:3]):
            continue
        if len(fields) != 4:
            return None
        key = tuple(map(int, fields[:3]))
        out = fields[3].strip("'\"").lower()
        if key not in KEYS or key in rows or out not in labels:
            return None
        rows[key] = str(labels.index(out))
    return ''.join(rows[k] for k in KEYS) if len(rows) == 24 else None


def extend(backend, plan, initial):
    """Greedily continue the exact token prefix only on length exhaustion."""
    if not initial['truncated']:
        return initial
    old = initial['generated_ids']
    require(len(old) == BUDGET and not set(old).intersection(backend.stops), 'bad prefix')
    tail = backend.generate([dict(plan, prompt_ids=plan['prompt_ids']+old,
                                budget=LIMIT-BUDGET)])[0]
    return split_response(backend.tok, old+tail['generated_ids'], backend.stops, LIMIT, False)


def collect(backend, plan, initial):
    sample = extend(backend, plan, initial)
    # prepare uses the original strict prefix if identical to the recovered work.
    # A reliable recovery boundary excludes ALL explicit final answer markers.
    job = prepare(backend.tok, 'R1', {}, [dict(question=plan['id']), {}], sample)
    work = job['work_ids']
    raw = dict(sample=sample, job=job, initial_cut=initial['truncated'],
             initial_ids=initial['generated_ids'] if initial['truncated'] else None)
    if plan['tails'] and work:
        prefix = plan['prompt_ids']+work
        require(decode(backend.tok, work) == sample['text'][:job['boundary']], 'final leakage')
        prompts = [(prefix+t['prompt_ids'], t['candidate_ids']) for t in plan['tails']]
        raw['mapping_logp'] = backend.score(backend.net, prompts, BATCH)
    pos = job['position']
    if 'index' in pos:
        prefix = plan['prompt_ids']+sample['generated_ids'][:pos['index']]
        raw['position'] = position_logits(backend, prefix, pos['candidates'])
    return raw


def evaluate(plan, raw, row, stops):
    sample, job = raw['sample'], raw['job']
    ids = sample['generated_ids']
    stopped = ids[-1] in stops
    n = len(ids)
    cap = LIMIT if raw['initial_cut'] else BUDGET
    require(n <= cap and not set(stops).intersection(ids[:-1]) and
            stopped != sample['truncated'] and (stopped or n == cap), 'EOS/budget mismatch')
    require((raw['initial_ids'] == ids[:BUDGET] and n > BUDGET) if raw['initial_cut']
            else raw['initial_ids'] is None, 'continuation prefix')
    text = sample['text']
    info = answer(text, not stopped, False)
    require(all(job[k] == v for k, v in info.items()) and
            sample['natural'] == parse(text, not stopped, False)[1], 'parse drift')
    cell, j = plan['cell'], plan['j']
    require(bool(job['work_ids']) == info['reasoning_available'], 'reasoning boundary')
    pos = job['position']
    require(('position' in raw) == ('index' in pos), 'position coverage')
    if 'index' in pos:
        i = pos['index']
        observed = pos['candidates'][info['natural']]
        require(0 <= i < n and ids[i:i+len(observed)] == observed, 'wrong answer position')
    rec = dict(id=row['id'], j=j, cell=cell, block=row['block'], target=row['names'][j],
             natural=info['natural'], strict=sample['natural'], parse=info['status'],
             reason=info['reason'], ready=bool(job['work_ids']), new_tokens=n,
             work_tokens=len(job['work_ids']), extended=raw['initial_cut'], truncated=not stopped,
             original_position=position_metrics(job, raw), position_skip=pos.get('skip'))
    require(('mapping_logp' in raw) == (cell != 'N' and rec['ready']), 'mapping coverage')
    if cell == 'N':
        rec['table'] = table(text, row['outputs'])
    elif rec['ready']:
        require([t['mapping'] for t in plan['tails']] == list(MAPPINGS), 'mapping order')
        pair = [dict(id=m, question=plan['id'], block=row['block'], program=row['id'],
                   role=j, target=row['names'][j], task=cell, cell=None, mapping=m,
                   gold=row['gold'][int(cell == 'E1')][j]) for m in MAPPINGS]
        scores = score_item(pair, raw['mapping_logp'])
        rec.update({k:scores[k] for k in ('d1', 'd2', 'score', 'pred', 'agree')})
    else:
        rec.update(d1=None, d2=None, score=None, pred=-1, agree=0)
    return rec
