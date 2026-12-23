"""Hard invariants and explicitly scoped shortcut tests. No model required."""
import ast
import itertools
import operator
import re
from collections import Counter, defaultdict

from lsf_levels import DESIGN, uid

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.BitAnd: operator.and_,
       ast.BitOr: operator.or_, ast.BitXor: operator.xor, ast.Eq: operator.eq,
       ast.NotEq: operator.ne}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def interpret(n, env):
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.Name):
        return env[n.id]
    if isinstance(n, ast.BinOp):
        return OPS[type(n.op)](interpret(n.left, env), interpret(n.right, env))
    if isinstance(n, ast.Compare):
        return int(OPS[type(n.ops[0])](interpret(n.left, env), interpret(n.comparators[0], env)))
    if isinstance(n, ast.IfExp):
        return interpret(n.body if interpret(n.test, env) else n.orelse, env)
    raise ValueError(type(n).__name__)


def verify(r):
    src, t = r['source'], r['target']
    fn, = ast.parse(src).body
    statements = fn.body
    binds = {s.targets[0].id:s.value for s in statements[:-1]}
    ret = statements[-1].value
    require(isinstance(statements[-1], ast.Return) and len(binds)==len(statements)-1,
            'invalid assignment form')
    require(r['source_id']==uid(src) and r['program_id']==uid(src,t), 'stale identity')
    def names(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    deps = names(ret)
    for k in reversed(binds):
        if k in deps:
            deps.update(names(binds[k]))
    outputs = {}
    for x in itertools.product(range(2), repeat=3):
        env = dict(zip('xyz', x))
        for k, expr in binds.items():
            env[k] = interpret(expr, env)
        outputs[x] = interpret(ret, env)
    witnesses = []
    j = 'xyz'.index(t)
    for args, val in outputs.items():
        other = args[:j]+(1,)+args[j+1:]
        if val != outputs[other]:
            witnesses.append([''.join(map(str, a)) for a in (args,other)])
    state = (int(t in names(fn)), int(t in deps), int(bool(witnesses)))
    require(tuple(r[k] for k in 'LSF') == state and r['N']==1-state[2] and
            r['variant']==''.join(map(str,state)) and
            r['truth_table']==''.join(map(str,outputs.values())) and
            r['witness']==next(iter(witnesses),None), 'oracle mismatch '+r['program_id'])
    return binds, ret


def check_balance(groups, name):
    for key, counts in groups.items():
        require(counts[0] == counts[1], f'{name} shortcut {key}: {counts}')


def invariants(rows):
    ids, sources, groups = set(), defaultdict(set), defaultdict(list)
    hist = {k:defaultdict(Counter) for k in ('code_only','unbound_expression',
                                            'bindings_only','old_v2','name_positions','joint','inline_order')}
    for r in rows:
        binds, ret = verify(r)
        src, t, panel = r['source'], r['target'], r['panel']
        require((src,t) not in ids, 'duplicate program/query')
        ids.add((src,t))
        sources[src].add((r['split'],r['within'],panel))
        if panel == 'easy':
            continue
        groups[r['block_id']].append(r)
        lines = src.splitlines()
        context = (panel, r['level'], r['family'], r['within'], r['split'], r['context'])
        label = r[panel]
        hist['code_only'][context,src][label] += 1
        nodes = Counter(type(n).__name__ for n in ast.walk(ast.parse(src)))
        old = ('0' in src, len(src), tuple(sorted(nodes.items())),
               tuple(type(v).__name__ for v in binds.values()), type(ret).__name__)
        hist['old_v2'][context,t,old][label] += 1
        if panel == 'F':
            require(r['variant'] in ('110','111'), 'F must hold L and S fixed')
            hist['unbound_expression'][context,t,lines[-1]][label] += 1
            hist['bindings_only'][context,t,tuple(lines[1:-1])][label] += 1
            positions = tuple(i for i,c in enumerate(src) if c==t)
            inline = tuple(binds[c].id if c in binds else c
                           for c in re.findall(r'\b[abxyz]\b',lines[-1]))
            hist['inline_order'][context,t,inline][label] += 1
            bag = tuple(sorted(Counter(src).items()))
            hist['joint'][context,t,old,positions,bag,tuple(lines[1:3])][label] += 1
            hist['name_positions'][context,t,positions,src.count(t)][label] += 1
        elif panel == 'S':
            require(r['variant'] in ('100','110'), 'S control contaminated')
            hist['bindings_only'][context,t,tuple(lines[1:-1])][label] += 1
            hist['unbound_expression'][context,t,lines[-1]][label] += 1
        else:
            require(panel=='L' and r['variant'] in ('000','100'), 'L control contaminated')
    require(all(len(g)==1 for g in sources.values()), 'source appears across splits')
    for g in groups.values():
        first = g[0]
        require(len({(r['panel'],r['level'],r['family'],r['context'],r['within'],r['split'])
                     for r in g})==1, 'block split leakage')
        if first['panel']=='F':
            require(len(g)==8 and len({r['source'] for r in g})==4 and
                    len({r['target'] for r in g})==2, 'missing F factorial cell')
            cells = Counter((r['target'],tuple(r['source'].splitlines()[1:3]),r['F']) for r in g)
            require(len(cells)==8, 'incomplete selector flip')
            flip = Counter((r['target'],r['source'].splitlines()[-1],r['F']) for r in g)
            require(len(flip)==8, 'incomplete binding flip')
        else:
            require(len(g)==2 and len({r['source'] for r in g})==1, 'control pair')
    for k,h in hist.items():
        check_balance(h,k)
    core = [r for r in rows if r['panel']=='F']
    require(len(core)==3072 and len(groups)==480 and
            Counter(r['panel'] for r in rows)==dict(F=3072,L=96,S=96,easy=102), 'incomplete data')
    for field, disjoint in [('split','family'),('within','context')]:
        membership = defaultdict(set)
        for r in core:
            membership[r[disjoint]].add(r[field])
        require(all(len(x)==1 for x in membership.values()) and
                Counter(r[field] for r in core)==dict(train=1536,dev=768,test=768), 'invalid split')
    return {k:len(h) for k,h in hist.items()}


def baselines(rows):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.tree import DecisionTreeClassifier
    core = [r for r in rows if r['panel']=='F']
    # Replace target in body so the classifier actually knows which input is asked.
    text = [re.sub(r'\b'+r['target']+r'\b', 'Q', r['source'].split('\n',1)[1]) for r in core]
    def inline(r):
        a,b,expr = r['source'].splitlines()[1:]
        alias = {'a':a[-1], 'b':b[-1]}
        return re.sub(r'\b[ab]\b',lambda m:'Q' if alias[m[0]]==r['target'] else 'Z',expr)
    resolved = [inline(r) for r in core]
    metadata = []
    for r,body in zip(core,text):
        nodes = Counter(type(n).__name__ for n in ast.walk(ast.parse(r['source'])))
        metadata.append([len(body),body.count('0'),body.count('1'),body.count('Q'),body.index('Q'),
                         'xyz'.index(r['target']),*[nodes[n] for n in
                         ('Add','Sub','BitOr','BitXor','BitAnd','IfExp','Eq','NotEq','Name')]])
    y = np.array([r['F'] for r in core])
    report = {}
    for scheme in ('within','split'):
        sel = np.array([r[scheme] for r in core])
        train = sel=='train'
        vec = TfidfVectorizer(analyzer='char', lowercase=False, ngram_range=(2,5), norm=None)
        vec.fit([s for s,b in zip(text,train) if b])
        alias = TfidfVectorizer(analyzer='char', lowercase=False, ngram_range=(2,5), norm=None)
        alias.fit([s for s,b in zip(resolved,train) if b])
        for name, model, X in [
            ('inline2_5',LogisticRegression(C=1,max_iter=2000),alias.transform(resolved)),
            ('char2_5',LogisticRegression(C=1,max_iter=2000),vec.transform(text)),
            ('shallow_tree',DecisionTreeClassifier(max_depth=3,random_state=42),np.array(metadata))]:
            model.fit(X[train],y[train])
            for split in ('dev','test'):
                for lev in range(1,5):
                    mask = (sel==split) & np.array([r['level']==lev for r in core])
                    prob = model.predict_proba(X[mask])[:,1]
                    ba = balanced_accuracy_score(y[mask],prob>0.5)
                    auc = roc_auc_score(y[mask],prob)
                    report[f'{scheme}/{split}/D{lev}/{name}'] = dict(BA=float(ba),AUROC=float(auc))
    return report


def audit(rows):
    checks = invariants(rows)
    scores = baselines(rows)
    flagged = [k for k,v in scores.items() if max(abs(s-0.5) for s in v.values())>0.10+1e-9]
    return dict(design=DESIGN, counts=dict(Counter(r['panel'] for r in rows)),
                sources=len({r['source'] for r in rows}), exhaustive_assignments=len(rows)*8,
                balanced_groups=checks, baselines=scores, diagnostic_flags=flagged,
                scope='Exact checks are scoped to declared features. Model scores are diagnostics only.')
