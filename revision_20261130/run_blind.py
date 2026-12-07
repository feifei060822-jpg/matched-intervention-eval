"""Unknown-cause cases: freeze all validation choices before generating the test set."""
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.stats import binomtest

from decision import choose, verify, write, read

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results/blind'
CASES = ('missing field', 'interaction', 'stale history', 'calibration shift',
         'combined', 'stable', 'second shift')
MENU = ('reset', 'refit', 'expand', 'request', 'request+expand', 'latest label')
PRIMARY = ('refit', 'expand', 'reset', 'latest label')


def draw(case, trial, stage, n, span):
    rng = np.random.default_rng([2601130, case, trial, stage])
    coef = np.random.default_rng([261130, case, trial])
    b, a, c, d = coef.uniform([0.55, 0.8, 0.6, 0.6], [1.35, 2.4, 1.45, 1.45])
    x, z, w, v = lfilter([.85], [1, -.53], rng.normal(size=(4, n, span)), axis=-1)
    h = lfilter([.10], [1, -.90], v, axis=-1)
    # State before a common boundary is varied independently of post-boundary drivers.
    hc = h + rng.normal(0, .9, size=(n, 1)) * (.90**np.arange(span))
    y = b * x + a * (h if stage and case == 2 else hc) + .20 * z
    if case in (0, 4):
        y = y + c * w
    if case in (1, 4):
        y = y + d * x * z
    if case == 3 and stage:
        y = y - 1.8 * b * x
    if case == 6 and stage in (1, 2):
        y = y - 1.8 * b * x
    if case == 6 and stage == 3:
        y = y + .4 * b * x
    y += rng.normal(0, .13 + .08 * b, size=y.shape)
    return x, z, w, hc, h, y


def features(data, action):
    x, z, w, hc, h, _ = data
    f = [np.ones_like(x), x, z, h if action == 'reset' else hc]
    if action in ('expand', 'request+expand'):
        f.append(x * z)
    if action in ('request', 'request+expand'):
        f.append(w)
    return np.stack(f, axis=-1)


def fit(data, action):
    a = features(data, action)
    return np.linalg.lstsq(a.reshape(-1, a.shape[-1]), data[-1].ravel(), rcond=None)[0]


def scores(fits, data):
    y = data[-1]
    loss = {}
    for action in ('retain', *MENU):
        if action == 'latest label':
            p = features(data, 'retain') @ fits['retain']
            p[:, 4:] = y[:, :-4]
        else:
            p = features(data, action) @ fits['retain' if action == 'reset' else action]
        loss[action] = np.mean((y[:, 6:] - p[:, 6:])**2, axis=1).tolist()
    return loss


def describe(rows):
    stats = []
    for name in PRIMARY:
        by_case = np.array([[np.mean(z['loss'][name]) - np.mean(z['loss'][z['decision']['selected']])
                            for z in rows if z['case'] == c] for c in CASES])
        boot = np.random.default_rng(301130).integers(0, by_case.shape[1], (4000, *by_case.shape))
        bd = np.take_along_axis(by_case[None], boot, axis=2).mean(axis=(1, 2))
        wins, loses = int((by_case > 1e-12).sum()), int((by_case < -1e-12).sum())
        stats.append(dict(policy=name, gain=float(by_case.mean()), ci=np.quantile(bd, [.025, .975]).tolist(),
                          wins=wins, loses=loses, ties=int(by_case.size - wins - loses),
                          p=binomtest(wins, wins + loses, .5).pvalue if wins + loses else 1.))
    previous = 0.
    for rank, r in enumerate(sorted(stats, key=lambda s: s['p'])):
        previous = min(1., max(previous, (len(stats) - rank) * r['p']))
        r['holm'] = previous
    tab = []
    for case in (*CASES, 'All'):
        a = [r for r in rows if r['case'] == case or case == 'All']
        status = {k: sum(r['audit'][k] for r in a) for k in
                  ('supported', 'unsupported', 'harmful', 'missed', 'no_verified_repair')}
        tab.append(dict(case=case, n=len(a), **status,
                        retain=sum(r['decision']['selected'] == 'retain' for r in a),
                        tied=sum(len(r['decision']['near_ties']) > 1 for r in a),
                        mean={m: float(np.mean([np.mean(r['loss'][r['decision']['selected'] if m == 'selected' else m])
                                               for r in a])) for m in ('retain', 'selected', *MENU)},
                        actions={m: sum(r['decision']['selected'] == m for r in a) for m in ('retain', *MENU)}))
    return dict(strata=tab, primary=stats)


def main():
    rows = []
    for case in range(len(CASES)):
        for trial in range(30):
            orig = draw(case, trial, 0, 10, 64)
            calibration = draw(case, trial, 1, 8, 48)
            fits = {'retain': fit(orig, 'retain')}
            fits.update({a: fit(calibration, a) for a in ('refit', 'expand', 'request', 'request+expand')})
            ledger = scores(fits, draw(case, trial, 2, 8, 48))
            # Validation function receives neither case, simulator parameters nor test scores.
            rows.append(dict(id=[case, trial], decision=choose(ledger, MENU, MENU),
                             validation=ledger, fits={a: b.tolist() for a, b in fits.items()}))
    digest = write(OUT / 'locked_choices.json', rows)
    output = []
    for row in read(OUT / 'locked_choices.json'):
        case, trial = row['id']
        loss = scores({a: np.asarray(b) for a, b in row['fits'].items()}, draw(case, trial, 3, 12, 48))
        output.append(dict(id=[case, trial], case=CASES[case], loss=loss, decision=row['decision'],
                           audit=verify(row['decision'], loss)))
    write(OUT / 'test_blocks.json', output)
    summary = dict(receipt_sha256=digest, **describe(output))
    write(OUT / 'summary.json', summary)
    for r in summary['strata']:
        print(r['case'], 'retained/supported/unsupported/harmful/missed/no repair/ambiguous',
              *(r[k] for k in ('retain', 'supported', 'unsupported', 'harmful', 'missed', 'no_verified_repair', 'tied')),
              'MSE', *(round(r['mean'][m], 4) for m in ('retain', 'selected')))
    print(summary['primary'])


if __name__ == '__main__':
    main()
