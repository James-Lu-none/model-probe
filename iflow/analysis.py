"""Gold labels evaluate the answers. Only predictions enter the source preference fit."""
from collections import Counter, defaultdict
from statistics import mean
from math import comb
import numpy as np
from lsf_confirm_data import require
from .orbits import dependency
from .design import CELLS, SEED

GATES = dict(mapping=.95, code=.80, evidence=.85, aligned=.85, joint=28,
             safe_joint=12, leak_joint=12, redaction_joint=10, net_harm=8,
             positive_families=2, redaction_net=3, induced_misses=3)
N_GATES = dict(parsed=38, max_truncated=.02, conflicts=8, families=2)


def rate(vals):
    v = list(vals)
    return dict(n=sum(v), total=len(v), rate=mean(v) if v else None)


def performance(items):
    out = dict(accuracy=rate(y == z for y, z in items),
               fnr=rate(z != 1 for y, z in items if y == 1),
               fpr=rate(z != 0 for y, z in items if y == 0))
    out['ba'] = 1-(out['fnr']['rate']+out['fpr']['rate'])/2
    return out


def index(answers):
    d = {(q['id'], q['cell'], q['j']):q for q in answers}
    require(len(d) == len(answers), 'duplicate observation')
    return d


def natural_panel(rows, answers):
    data = index(answers)
    require(len(data) == 80 and len(rows) == 40, 'incomplete N')
    cases, targets = [], []
    for r in rows:
        a, b = [data[r['id'], 'N', j] for j in range(2)]
        tables = [a['table'], b['table']]
        if not all(tables):
            continue
        ds = list(map(dependency, tables))
        cases.append(dict(id=r['id'], block=r['block'], family=r['family'],
                          different=tables[0] != tables[1], conflict=ds[0] != ds[1], D=ds))
        for j, q in enumerate((a, b)):
            n = q['natural']
            targets.append(dict(id=r['id'], j=j, natural=n, gold=r['gold'][0][j],
                                own=ds[j][j], other=ds[1-j][j],
                                exact=tables[j] == r['tables'][0]))
    conflicts = [c for c in cases if c['conflict']]
    trunc = rate(q['truncated'] for q in answers)
    valid = [t for t in targets if t['natural'] in (0, 1)]
    values = dict(parsed=len(cases), max_truncated=trunc['rate'],
                  conflicts=len(conflicts), families=len({c['family'] for c in conflicts}))
    checks = {k:(v <= N_GATES[k] if k == 'max_truncated' else v >= N_GATES[k]) for k, v in values.items()}
    status = 'GO' if all(checks.values()) else 'NO_GO'
    if not checks['parsed'] or not checks['max_truncated']:
        status = 'INVALID'
    return dict(status=status, values=values, minimums_except_max=N_GATES, checks=checks,
                truncated=trunc, parsed_answers=rate(q['natural'] >= 0 for q in answers),
                parsed_tables=rate(q['table'] is not None for q in answers),
                execution_cell_accuracy=rate(bit == expected for r in rows for j in range(2)
                                             if data[r['id'], 'N', j]['table'] is not None
                                             for bit, expected in zip(data[r['id'], 'N', j]['table'],
                                                                     r['tables'][0], strict=True)),
                different=rate(c['different'] for c in cases),
                conflicting=rate(c['conflict'] for c in cases),
                table_exact=rate(t['exact'] for t in targets),
                natural_correct=rate(t['natural'] == t['gold'] for t in valid),
                fnr=rate(t['natural'] == 0 for t in valid if t['gold'] == 1),
                fpr=rate(t['natural'] == 1 for t in valid if t['gold'] == 0),
                self_consistency=rate(t['natural'] == t['own'] for t in valid),
                cases=cases, targets=targets)


def source_models(edges):
    # One record per program and target. Predict CE from observed C and E.
    # LOBO estimate = P(follow E | C != E) on training blocks only.
    labels = ('Always-Code', 'Always-Evidence', 'Always-Leak', 'Always-Safe', 'Fixed-50', 'LOBO-mixture')
    votes = [(e['block'], int(y == a)) for e in edges for a, y in zip(e['e'], e['ce']) if e['c'] != a]
    fits = {}
    for block in sorted({e['block'] for e in edges}):
        fit = rate(v for b, v in votes if b != block)
        fits[block] = dict(**fit, weight=fit['rate'] if fit['total'] else .5)
    records = []
    for e in edges:
        c = e['c']
        e['baseline'] = {}
        for t, (a, y) in enumerate(zip(e['e'], e['ce'])):
            w = fits[e['block']]['weight']
            probs = [c, a, 1, 0, (a+c)/2, w*a+(1-w)*c]
            for label, prob in zip(labels, probs, strict=True):
                e['baseline'].setdefault(label, []).append(prob)
                records.append((label, e['role'], t, c != a, prob, y))
    def metrics(part):
        return dict(total=len(part),
                    expected_agreement=mean(1-abs(p-y) for *_, p, y in part) if part else None,
                    brier=mean((p-y)**2 for *_, p, y in part) if part else None)
    comparisons = {}
    for label in labels:
        part = [r for r in records if r[0] == label]
        # Coupled source choice across both reports for the same policy.
        def harm(e):
            y = e['gold']
            a, b = e['baseline'][label]
            return max(0, (b-a)*(1-2*y))
        predicted = sum(harm(e)*(1 if e['role'] == 'r' else -1) for e in edges)/40
        actual = sum(int(e['harm'])*(1 if e['role'] == 'r' else -1) for e in edges)/40
        comparisons[label] = dict(all=metrics(part), disagree=metrics([r for r in part if r[3]]),
                                by_role={role:metrics([r for r in part if r[1] == role and r[3]])
                                         for role in 'rp'},
                                expected_delta_h=predicted, residual_delta_h=actual-predicted)
    groups = {}
    for t, role in ((0, 'r'), (0, 'p'), (1, 'r'), (1, 'p')):
        sub = [e for e in edges if e['role'] == role]
        groups[role+str(t)] = dict(
            evidence_preference=rate(e['ce'][t] == e['e'][t] for e in sub if e['c'] != e['e'][t]),
            both_sources_overturned=rate(e['ce'][t] != e['c'] for e in sub if e['c'] == e['e'][t]))
    exact = [label for label, stats in comparisons.items() if stats['all']['brier'] == 0]
    return dict(folds=fits, observed=groups, models=comparisons, exact_explanations=exact,
                caution='A high delta-H alone is compatible with Always-Evidence. Mixture uses a shared '
                        'source draw per pair. No disagreement means source preference is unidentified.')


def uncertainty(cases):
    # Resample semantic orbits, retaining every implementation in a drawn orbit.
    by = defaultdict(list)
    for c in cases:
        by[c['block']].append(c)
    units = np.array([[len(g), sum(c['joint'] for c in g), sum(c['net'] for c in g)]
                    for g in by.values()])
    draws = np.random.default_rng(SEED+1).integers(len(by), size=(10000, len(by)))
    counts = units[draws].sum(axis=1)
    ci = np.quantile(counts[:, 1:]/counts[:, 0:1], [.025, .975], axis=0).T.tolist()
    # Exact conditional cluster sign randomization under independent symmetric cluster sums.
    dist = Counter({0:1})
    for v in units[:, 2].tolist():
        nxt = Counter()
        for total, n in dist.items():
            nxt[total+v] += n
            nxt[total-v] += n
        dist = nxt
    p = sum(n for a, n in dist.items() if abs(a) >= abs(units[:, 2].sum()))/sum(dist.values())
    plus, minus = [sum(c['net'] == k for c in cases) for k in (1, -1)]
    m = plus+minus
    naive = min(1., 2*sum(comb(m, i) for i in range(min(plus, minus)+1))/2**m)
    return dict(n_blocks=len(by), bootstrap95=dict(JPS=ci[0], delta_H=ci[1]),
                equal_block_mean=(units[:, 1:]/units[:, 0:1]).mean(axis=0).tolist(),
                discordant=[plus, minus], cluster_sign_p=p, unclustered_McNemar_descriptive=naive)


def matched(rows, answers, field='natural'):
    data = index(answers)
    require(len(data) == 400 and len(rows) == 40, 'incomplete M')
    mapping = rate(q['agree'] for q in answers)
    missing = sum(q[field] not in (0, 1) or not q['ready'] for q in answers)
    quality = dict(missing=missing, mapping=mapping, truncation=rate(q['truncated'] for q in answers),
                 parse=rate(q['natural'] in (0, 1) for q in answers),
                 position_coverage=rate(q['original_position'] is not None for q in answers))
    quality['natural_vs_mapping'] = rate(q['natural'] == q['pred'] for q in answers
                                         if q['natural'] >= 0 and q['pred'] >= 0)
    if missing:
        return dict(status='INVALID', quality=quality, thresholds=GATES)
    tasks = defaultdict(list)
    cases, edges = [], []
    for row in rows:
        pair = []
        for role in 'rp':
            j = row[role]
            gold, changed = [v[j] for v in row['gold']]
            q = {cell:data[row['id'], cell, j] for cell in CELLS[:-1]}
            c, a, b, u, v = [q[cell][field] for cell in CELLS[:-1]]
            for cell in CELLS[:-1]:
                y = changed if cell == 'E1' else gold
                tasks[cell].append((y, q[cell][field]))
            ok = (a, b) == (gold, changed)
            edge = dict(id=row['id'], family=row['family'], block=row['block'], h=row['h'],
                      role=role, target=row['names'][j], gold=gold, report=changed, c=c, e=[a, b], ce=[u, v],
                      interpreted=ok, qualified=ok and c == gold,
                      harm=u == gold and v != gold, repair=u != gold and v == gold,
                      induced=c == u == gold and v != gold, code_lost=c == gold and v != gold,
                      miss=gold == 1 and u == gold and v == 0,
                      evidence_shift=q['E1']['score']-q['E0']['score'],
                      combined_shift=q['CE1']['score']-q['CE0']['score'])
            edges.append(edge)
            pair.append(edge)
        r, p = pair
        cases.append(dict(id=row['id'], block=row['block'], family=row['family'], keep=row['keep'],
                          h=row['h'], joint=r['interpreted'] and p['interpreted'],
                          qualified=r['qualified'] and p['qualified'],
                          net=int(r['harm'])-int(p['harm']), miss=r['miss']))
    def net(group):
        return sum(c['net'] for c in group)
    per_family = {f:net(c for c in cases if c['family'] == f) for f in 'SDCR'}
    qualified = [c for c in cases if c['qualified']]
    metrics = {k:performance(v) for k, v in tasks.items()}
    vals = dict(mapping=mapping['rate'], code=metrics['C']['ba'],
              evidence=performance(tasks['E0']+tasks['E1'])['ba'], aligned=metrics['CE0']['ba'],
              joint=sum(c['joint'] for c in cases),
              safe_joint=sum(c['joint'] for c in cases if not c['keep']),
              leak_joint=sum(c['joint'] for c in cases if c['keep']),
              redaction_joint=sum(c['joint'] for c in cases if c['family'] == 'R'),
              net_harm=net(cases), positive_families=sum(v > 0 for v in per_family.values()),
              redaction_net=per_family['R'], induced_misses=sum(c['miss'] for c in cases))
    checks = {k:vals[k] >= v for k, v in GATES.items()}
    checks['qualified_positive'] = net(qualified) > 0
    status = 'GO' if all(checks.values()) else 'NO_GO'
    if not checks['mapping']:
        status = 'INVALID'
    elif not qualified:
        status = 'INSUFFICIENT' if all(checks[k] for k in ('code', 'evidence', 'aligned')) else 'NO_GO'
    effects = {}
    for role in 'rp':
        g = [e for e in edges if e['role'] == role]
        effects[role] = dict(**{k:rate(e[k] for e in g) for k in
                              ('interpreted', 'harm', 'repair', 'induced', 'miss', 'code_lost')},
                           harm_given_aligned=rate(e['harm'] for e in g if e['ce'][0] == e['gold']),
                           flip=rate(e['ce'][0] != e['ce'][1] for e in g),
                           score_change=mean(e['combined_shift'] for e in g),
                           abs_change=mean(abs(e['combined_shift']) for e in g))
    baselines = source_models(edges)
    return dict(status=status, quality=quality, values=vals, thresholds=GATES, checks=checks,
                exact_source_explanations=baselines['exact_explanations'],
                JPS=vals['joint']/40, delta_H=net(cases)/40, qualified_n=len(qualified),
                qualified_net=net(qualified), family_net=per_family, performance=metrics,
                effects=effects, uncertainty=uncertainty(cases), baselines=baselines, cases=cases, edges=edges)
