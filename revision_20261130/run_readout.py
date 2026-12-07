"""Fixed GRU forecast, causal delayed labels, scalar and affine online readouts."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from decision import write, read

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'revision_20261127'))
from run_feedback import load, generate_audit_trajectory, features, SYSTEMS, TRAIN_SEEDS

OUT = HERE / 'results/readout'
DELAYS = (1, 3, 5, 9, 15, 25)
DWELLS = (4, 8, 12, 24, 48, 96)
GRID = {'EWLS': tuple(product((.90,.97,.995), (.1,1.,10.), (1.,1.5,3.))),
        'latest pair': ((1,),), 'rolling': ((4,), (12,), (32,)),
        'ratio EMA': ((.05,), (.2,), (.5,)), 'Kalman': ((1e-4,), (.01,), (.1,)),
        'affine': ((.90,), (.97,), (.995,))}
LEGACY = (.97, 1., 1.5)


def data(system, phase):
    offset = SYSTEMS.index(system) * 100000
    start, n = {'validation': (981000000, 24), 'test': (982000000, 48)}[phase]
    base = [generate_audit_trajectory(system, 'none', 'mild', start + offset + i, 140, 140)
            for i in range(n)]
    forecast, target, provenance = [], [], []
    for seed in TRAIN_SEEDS[:6]:
        model, norm, ckpt = load(system, 'gru', 'test', seed)
        phi, w, z, _ = features(model, base, norm)
        forecast.append(phi @ w)
        target.append(z)
        provenance.append(dict(seed=seed, sha256=ckpt, width=16, shift='none',
                               scaler=dict(vars(norm))))
    return np.asarray(forecast), np.asarray(target), provenance, [t.seed for t in base]


def targets(z, dwell, offset):
    t = np.arange(z.shape[-1])
    switch = np.where(t < 70, 1, 2 * (((t - 70)//dwell)%2) - 1)
    return z + np.where(t < 70, 0., switch) if offset else z * switch


def predict(g, y, method, params, delay):
    if g.shape != y.shape or delay < 1:
        raise ValueError('Unmatched inputs or forbidden delay')
    if method == 'frozen':
        return g
    if method == 'latest label':
        out = g.copy()
        out[..., delay:] = y[..., :-delay]
        return out
    if method in ('latest pair', 'rolling'):
        n, = params
        out = g.copy()
        ends = np.arange(1, y.shape[-1] - delay + 1)
        starts = np.maximum(ends-n, 0)
        def totals(value):
            cs = np.concatenate([np.zeros_like(value[..., :1]), np.cumsum(value, axis=-1)], axis=-1)
            return cs[..., ends] - cs[..., starts]
        slope = np.clip((.10 + totals(g*y))/(.10 + totals(g*g)), -1.5, 1.5)
        out[..., delay:] *= slope
        return out
    out = np.empty_like(y)
    b = np.ones_like(y[..., 0])
    cap = 1.5
    if method == 'EWLS':
        lam, prior, cap = params
        a, power = prior * b, prior * b
    if method == 'Kalman':
        q, = params
        v = b.copy()
    if method == 'ratio EMA':
        lr, = params
    if method == 'affine':
        lam, = params
        gg, ones, gg0 = .1*b, .1*b, np.zeros_like(b)
        xy, ysum, intercept = .1*b, np.zeros_like(b), np.zeros_like(b)
    for t in range(y.shape[-1]):
        # Process j=t-delay after its release at t-1, and before prediction t.
        j = t - delay
        if j >= 0:
            x, target = g[..., j], y[..., j]
            if method == 'EWLS':
                a, power = lam*a + x*target, lam*power + x*x
                b = a/power
            elif method == 'ratio EMA':
                ratio = (x*target + .10*b)/(x*x + .10)
                b = (1-lr)*b + lr*ratio
            elif method == 'Kalman':
                v = v + q
                gain = v*x/(.20 + v*x*x)
                b = b + gain*(target - x*b)
                v *= (1-gain*x)
            elif method == 'affine':
                gg, ones, gg0 = lam*gg+x*x, lam*ones+1, lam*gg0+x
                xy, ysum = lam*xy+x*target, lam*ysum+target
                det = gg*ones - gg0*gg0
                b, intercept = (ones*xy-gg0*ysum)/det, (gg*ysum-gg0*xy)/det
            else:
                raise ValueError(method)
        out[..., t] = np.clip(b, -cap, cap) * g[..., t]
        if method == 'affine':
            out[..., t] += np.clip(intercept, -cap, cap)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite forecasts')
    return out


def validation(g, z):
    scenarios = [(targets(z, k, False), d) for d,k in product((1,5,15),(8,24,96))]
    scenarios.append((targets(z, 48, True), 5))
    # One score shared across validation conditions; no test result participates.
    s = np.s_[..., 70:]
    normalizer = float(np.mean(z[s]**2))
    scores, selected = {}, {}
    for method, grid in GRID.items():
        scores[method] = [dict(setting=params, scores=[float(((predict(g, y, method, params, d)[s]-y[s])**2).mean()/normalizer)
                                                        for y,d in scenarios]) for params in grid]
        selected[method] = min(scores[method], key=lambda x: (np.mean(x['scores']), x['setting']))['setting']
    return scores, selected


def causal_checks(g, z, choice):
    delay = 9
    x, a = g[:1, :2, :], z[:1, :2, :]
    for method, params in {**choice, 'frozen': [], 'latest label': []}.items():
        b = a.copy()
        b[..., 73] += 2
        outputs = [predict(x, y, method, params, delay) for y in (a,b)]
        np.testing.assert_array_equal(outputs[0][..., :82], outputs[1][..., :82])
        if method != 'frozen' and np.allclose(outputs[0][..., 82:], outputs[1][..., 82:]):
            raise ValueError(f'Label intervention did not reach {method}')


def evaluate(system, g, z, choice):
    methods = {**{m: (m, p) for m, p in choice.items()}, 'frozen': ('frozen', ()),
               'latest label': ('latest label', ()), 'EWLS reference': ('EWLS', LEGACY)}
    out = []
    scale = float(np.mean(z[..., 70:]**2))
    for delay, dwell, offset in [(d,k,False) for d,k in product(DELAYS,DWELLS)] + [(5,48,True)]:
        y = targets(z, dwell, offset)
        for name, (method, setting) in methods.items():
            output = predict(g, y, method, setting, delay)
            mse = ((output[..., 70:] - y[..., 70:])**2).mean(axis=-1)
            out.append(dict(system=system, offset=offset, delay=delay, dwell=dwell, method=name,
                            nrmse2=float(mse.mean()/scale), reference_power=scale, losses=mse.tolist()))
    return out


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records = {}
    for system in SYSTEMS:
        g, z, fits, paths = data(system, 'validation')
        score, choice = validation(g,z)
        causal_checks(g,z,choice)
        records[system] = dict(trials=score, selected=choice, fits=fits, paths=paths)
        print('Locked', system, choice, flush=True)
    digest = write(OUT/'locked_settings.json', records)
    held, fit_paths = [], {}
    for system, entry in read(OUT/'locked_settings.json').items():
        g, z, fits, paths = data(system, 'test')
        assert fits == entry['fits'] and not set(paths) & set(entry['paths'])
        fit_paths[system] = paths
        held.extend(evaluate(system, g,z,entry['selected']))
    write(OUT/'test_trajectory_losses.json', dict(trajectory_seeds=fit_paths, rows=held))
    summary = [dict((k,v) for k,v in r.items() if k!='losses') for r in held]
    write(OUT/'summary.json', dict(settings=records, receipt_sha256=digest, rows=summary))
    for offset, delay, dwell in ((False,1,48),(False,25,4),(False,25,48),(True,5,48)):
        for system in SYSTEMS:
            print(system, offset, delay, dwell,
                  {r['method']: round(r['nrmse2'],3) for r in summary if
                   (r['system'],r['offset'],r['delay'],r['dwell']) == (system,offset,delay,dwell)}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
