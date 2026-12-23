"""Workstation adapter for the 64a571b pilot. Fresh outputs only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_metrics import paired, ba
from experiment import atomic_json, atomic_text, load_config, sha256
from lsf_controls import ASK, message
from lsf_levels import DESIGN, generate, dump
from lsf_levels_audit import audit
from lsf_run import capture_all, load_checkpoint, MODELS, SUPPORTED
from prompts import MAPPINGS, CANDIDATES


def unique_core(rows):
    return list({r['source_id']:dict(r, program_id=r['source_id'])
                 for r in rows if r['panel']=='F'}.values())


def questions(rows):
    for r in rows:
        task = dict(easy='QF', L='QL', S='QS', F='QF')[r['panel']]
        for q in ([task,'QN'] if r['panel']=='F' else [task]):
            for mp in MAPPINGS:
                yield r,q,mp,message(r,q,mp)


def answer(rows, tok, model, encode, score):
    batch = []
    def run():
        encoded = [encode(tok,s,CANDIDATES) for _,_,_,s in batch]
        for (r,q,m,_), (_, ids), v in zip(batch,encoded,score(model,encoded,1),strict=True):
            yield dict(program_id=r['program_id'], block_id=r['block_id'], slot=r['slot'],
                       variant=r['variant'], family=r['family'], split=r['split'],
                       queried_input=r['target'], gold=r[ASK[q][0]], task=q, answer_mapping=m,
                       token_ids_A=ids['A'], token_ids_B=ids['B'],
                       logp_A=v['A'], logp_B=v['B'], margin_AminusB=v['A']-v['B'])
    for req in questions(rows):
        batch.append(req)
        if len(batch)==32:
            yield from run()
            batch.clear()
    if batch:
        yield from run()


def report(rows, raw, out):
    meta = pd.DataFrame(rows)[['program_id','source_id','panel','level','within','context']]
    scores = paired(raw).merge(meta, on='program_id', validate='many_to_one')
    if len(scores)!=len(rows)+sum(r['panel']=='F' for r in rows):
        raise ValueError('incomplete answers')
    scores.to_parquet(out/'paired.parquet',index=False)
    records = []
    for (panel,level,task,family),g in scores.groupby(['panel','level','task','family']):
        both = np.nan
        if panel=='F':
            matched = g.groupby(['block_id','queried_input','source_id']).correct.first()
            # Two queries on the same source have opposite F (and N) labels.
            both = matched.groupby(level='source_id').min().mean()
        records.append(dict(panel=panel,level=level,task=task,family=family,n=len(g),
                            accuracy=g.correct.mean(),BA=ba(g),ties=(g.pred_yes==-1).sum(),
                            enc_agree=g.enc_agree.mean(),both_targets_correct=both))
    pd.DataFrame(records).to_csv(out/'behavior.csv',index=False)


def collect(parent, root, key):
    if any(load_config(parent)['model'][k]!=v for k,v in [('device','cuda'),('dtype','bfloat16')]):
        raise ValueError('Expected original CUDA BF16 config')
    rows = generate()
    checks = audit(rows)
    if checks['diagnostic_flags']:
        raise ValueError(checks['diagnostic_flags'])
    root.mkdir(parents=True,exist_ok=False)
    atomic_text(root/'inputs.jsonl',dump(rows))
    checks['sha256'] = sha256(root/'inputs.jsonl')
    atomic_json(root/'audit.json',checks)
    from truth_cell_scores import encode_question, score_candidates
    tok, model = load_checkpoint(parent, root, key)
    capture_all(unique_core(rows), root, tok, model)
    raw = pd.DataFrame(answer(rows,tok,model,encode_question,score_candidates))
    raw.to_parquet(root/'raw.parquet',index=False)
    report(rows,raw,root)
    atomic_json(root/'collection.json',dict(
        design=DESIGN,model_key=key,checkpoint=list(MODELS[key]),
        files={str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()},
        sources={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}))


def probe_scores(rows, h, out, layers=None):
    """One probe per queried input, common layer chosen on dev for each split.
    Standardize using train only and retain the legacy logistic C grid.
    """
    from probes import fit_lr
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    idx = {r['source_id']:i for i,r in enumerate(unique_core(rows))}
    df = pd.DataFrame(r for r in rows if r['panel']=='F').reset_index(drop=True)
    df['row'] = df.source_id.map(idx)
    if h.shape[0]!=len(idx) or h.ndim!=3:
        raise ValueError('hidden shape')
    y = df.F.to_numpy(dtype=int)
    def predict(layer,scheme,part,C):
        X = np.asarray(h[:,layer,:],dtype=np.float64)
        if not np.isfinite(X).all():
            raise ValueError('nonfinite activations')
        s = np.full(len(df),np.nan)
        fit_rows = np.unique(df.loc[df[scheme]=='train','row'])
        X = StandardScaler().fit(X[fit_rows]).transform(X)
        for target in 'xyz':
            g = df[df.target==target]
            train, val = g[g[scheme]=='train'], g[g[scheme]==part]
            clf = fit_lr(X[train.row],y[train.index],C)
            s[val.index] = clf.decision_function(X[val.row])
        result = df[df[scheme]==part].copy()
        result['C'] = C
        result['score'] = s[result.index]
        result['pred'] = (result.score>0).astype(int)
        result['correct'] = (result.pred==result.F).astype(int)
        result['layer'],result['scheme'] = layer,scheme
        return result
    dev, preds, lock = [], [], {}
    layers = list(range(h.shape[1]) if layers is None else layers)
    for scheme in ('within','split'):
        grid = []
        for layer in layers:
            for C in (0.01,0.1,1.0):
                g = predict(layer,scheme,'dev',C)
                grid.append(dict(scheme=scheme,layer=layer,C=C,BA=float(g.correct.mean())))
        dev.extend(grid)
        lock[scheme] = min(grid,key=lambda r:(-r['BA'],r['layer'],r['C']))
    pd.DataFrame(dev).to_csv(out/'dev_layers.csv',index=False)
    atomic_json(out/'selection.json',lock)
    for scheme,best in lock.items():
        preds.append(predict(best['layer'],scheme,'test',best['C']))
    test = pd.concat(preds,ignore_index=True)
    test.drop(columns=['source','row']).to_parquet(out/'predictions.parquet',index=False)
    result = []
    for (scheme,level),g in test.groupby(['scheme','level']):
        for subset,b in [('full',g),('common',(g[(g.split=='test') & (g.within=='test')]))]:
            if b.F.mean()!=.5:
                raise ValueError('imbalanced test')
            result.append(dict(scheme=scheme,level=level,subset=subset,layer=lock[scheme]['layer'],C=lock[scheme]['C'],
                               n=len(b),BA=b.correct.mean(),AUROC=roc_auc_score(b.F,b.score)))
    pd.DataFrame(result).to_csv(out/'probe_scores.csv',index=False)


def probe(root):
    meta = json.loads((root/'collection.json').read_text())
    if meta['design']!=DESIGN or meta['checkpoint']!=list(MODELS[meta['model_key']]):
        raise ValueError('collection mismatch')
    for base,items in [(root,meta['files']), (Path(__file__).parent,meta['sources'])]:
        for path,digest in items.items():
            if sha256(base/path)!=digest:
                raise ValueError('changed file '+path)
    rows = generate()
    if dump(rows)!=(root/'inputs.jsonl').read_text():
        raise ValueError('input mismatch')
    expected = [r['source_id'] for r in unique_core(rows)]
    if expected!=[r['program_id'] for r in json.loads((root/'readouts.json').read_text())]:
        raise ValueError('hidden order')
    h = np.load(root/'hidden.npy',mmap_mode='r',allow_pickle=False)
    if list(h.shape)!=json.loads((root/'layers.json').read_text())['shape']:
        raise ValueError('hidden layer shape')
    out = root/'probes'
    out.mkdir(exist_ok=False)
    probe_scores(rows,h,out)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action',required=True)
    c = sub.add_parser('collect')
    c.add_argument('--parent',required=True,type=Path)
    c.add_argument('--output',required=True,type=Path)
    c.add_argument('--model',required=True,choices=SUPPORTED)
    sub.add_parser('probe').add_argument('--run',required=True,type=Path)
    args = parser.parse_args()
    if args.action=='collect':
        collect(args.parent,args.output,args.model)
    else:
        probe(args.run)
