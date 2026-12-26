"""Gold-blind features, leave-one-orbit-out majority and explicit heuristic ceilings."""
from collections import Counter
from itertools import combinations
from .orbits import dependency


def evaluate(rows):
    examples = []
    for row in rows:
        for t in row['tables']:
            slices = [t[i:i+4] for i in range(0, 24, 4)]
            for j, y in enumerate(dependency(t)):
                stride = 2-j
                # Local tests are strict subsets of the actual witness search.
                local = [int(any(v[i] != v[i ^ stride] for i in range(4))) for v in slices]
                examples.append((row['block'], y, dict(
                    frequency=t.count('1'), context_pattern=tuple(s.count('1') for s in slices),
                    count_pattern=tuple(sorted(s.count('1') for s in slices)),
                    first_context=slices[0], last_context=slices[-1],
                    name=row['names'][j], position=j,
                    family_position=(row['family'], j), edit_distance=row['h'],
                    edit_positions=tuple(row['edits'])),
                    dict(first=local[0], last=local[-1], first_two=max(local[:2]),
                         any_nonconstant=int(any(len(set(s)) > 1 for s in slices)),
                         first_slice_parity=slices[0].count('1')%2,
                         always_leak=1, always_safe=0,
                         **{str(k):max(local[i] for i in k) for n in range(1, 6)
                            for k in combinations(range(6), n)})))
    def stats(pred):
        hits = [p == e[1] for p, e in zip(pred, examples, strict=True)]
        return dict(correct=sum(hits), total=len(hits),
                    joint=sum(all(hits[i:i+4]) for i in range(0, len(hits), 4)))
    report = {}
    for feature in examples[0][2]:
        guesses = []
        for b, _, f, _ in examples:
            c = Counter(y for other, y, g, _ in examples if other != b and g[feature] == f[feature])
            guesses.append(int(c[1] > c[0]))  # tie and unseen default to Safe
        report[feature] = stats(guesses)
    return dict(lobo=report, handcoded={name:stats(e[3][name] for e in examples)
                                      for name in examples[0][3]},
                caveat='Distance/edited positions are design diagnostics unavailable in E-only. '
                       'This finite list cannot exclude all shortcuts.')
