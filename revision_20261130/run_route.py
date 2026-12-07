"""Held-out replay of public measured demand and matched simulated routing changes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from decision import choose, verify, write, read

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'revision_20261127'
sys.path.insert(0, str(OLD))
import run_traffic_trace as trace

TRAIN = ('20040402', '20040409')
VALID = ('20040422', '20040501')
TEST = ('20040517', '20040614', '20040712', '20040809')
H = 12
PHASES = {'history-identical': slice(0, 2), 'transition': slice(2, 32)}
MENU = ('reset GRU', 'refit GRU', 'flag GRU', 'pooled AR3', 'flag AR3', 'persistence', 'pooled tree', 'flag tree')
OUT = HERE / 'results/route'


class Forecaster(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = torch.nn.GRU(1, 12, batch_first=True)
        self.readout = torch.nn.Linear(12, 1)

    def forward(self, x):
        states, _ = self.gru(x[..., None])
        return self.readout(states[:, -1]).squeeze(-1)


def fit_gru(x, y, seed):
    torch.manual_seed(seed)
    draws = np.random.default_rng(seed)
    model = Forecaster()
    opt = torch.optim.Adam(model.parameters(), lr=.004)
    tx = torch.from_numpy(x.astype('float32'))
    ty = torch.from_numpy(y.astype('float32'))
    curve = []
    for i in range(320):
        ix = draws.integers(len(x), size=64)
        opt.zero_grad(set_to_none=True)
        loss = (model(tx[ix]) - ty[ix]).square().mean()
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    return model.eval(), curve


@torch.inference_mode()
def pred(model, x):
    x = torch.from_numpy(x.astype('float32'))
    return np.concatenate([model(b).numpy().astype(float) for b in x.split(512)])


def make_set(normal, diverted, mean, scale):
    # Two blocks/day; H observations ending exactly at target-2. Axis order:
    # week, day, half-day, route, target. Initial windows coincide across routes.
    shape = (-1, 7, 2, 144)
    a, b = normal.reshape(shape), diverted.reshape(shape)
    streams = np.stack([a, np.concatenate([a[..., :72], b[..., 72:]], axis=-1)], axis=-2)
    target = np.arange(72, 104)
    xx = (streams[..., target[:, None] - np.arange(H + 1, 1, -1)] - mean) / scale
    yy = (streams[..., target] - mean) / scale
    rr = np.broadcast_to(np.arange(2)[None, None, None, :, None], yy.shape)
    np.testing.assert_array_equal(xx[..., 0, :2, :], xx[..., 1, :2, :])
    np.testing.assert_array_equal(xx[..., -1], (streams[..., target - 2] - mean) / scale)
    return xx, yy, rr


def regress(x, y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), x]), y, rcond=None)[0]


def ar_eval(x, weight):
    return weight[0] + x @ weight[1:]


def fit_all(train, seed, checkpoint):
    x, y, route = train
    x, y, route = x.reshape(-1, H), y.ravel(), route.ravel()
    keep = route == 0
    intact, curve0 = fit_gru(x[keep], y[keep], seed)
    # Same training case count as intact; exactly balanced routes in refit.
    pool = np.sort(np.concatenate([np.flatnonzero(route == r)[::2] for r in range(2)]))
    assert len(pool) == int(keep.sum()) and sum(route[pool]) * 2 == len(pool)
    refit, curve1 = fit_gru(x[pool], y[pool], seed)
    g = pred(intact, x)
    flagg = [regress(g[route == r, None], y[route == r]) for r in range(2)]
    flagar = [regress(x[route == r, -3:], y[route == r]) for r in range(2)]
    ar = regress(x[:, -3:], y)
    models = [HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=12, l2_regularization=1.,
                                            random_state=seed).fit(feat, y)
              for feat in (x, np.column_stack([x, route]))]
    torch.save({'retain': intact.state_dict(), 'refit': refit.state_dict(), 'seed': seed}, checkpoint)
    return (intact, refit, flagg, flagar, ar, models), {'retain': curve0, 'refit': curve1}


def score(bundle, split):
    x, y, route = split
    dims = y.shape
    x, route = x.reshape(-1, H), route.ravel()
    intact, refit, flagg, flagar, ar, models = bundle
    g = pred(intact, x)
    out = {'retain': g, 'reset GRU': pred(intact, x[:, -1:]), 'refit GRU': pred(refit, x),
           'flag GRU': np.where(route == 0, *[ar_eval(g[:, None], b) for b in flagg]),
           'pooled AR3': ar_eval(x[:, -3:], ar),
           'flag AR3': np.where(route == 0, *[ar_eval(x[:, -3:], b) for b in flagar]),
           'persistence': x[:, -1], 'pooled tree': models[0].predict(x),
           'flag tree': models[1].predict(np.column_stack([x, route]))}
    for name in out:
        if not name.startswith('flag'):
            z = out[name].reshape(dims)
            np.testing.assert_allclose(z[..., 0, :2], z[..., 1, :2], rtol=0, atol=1e-6)
    sq = {k: (v.reshape(dims) - y)**2 for k, v in out.items()}
    return {phase: {a: loss[..., s].mean(axis=(2, 3, 4)).ravel().tolist() for a, loss in sq.items()}
            for phase, s in PHASES.items()}


def datasets(path, weeks, pairs):
    trace.WEEKS = weeks
    return trace.input_matrices(path, pairs)


def summarize(held):
    tab = []
    for phase in PHASES:
        for mode in ('no flag', 'flag permitted'):
            rows = [r for r in held if r['phase'] == phase and r['permission'] == mode]
            tab.append({'phase': phase, 'permission': mode, 'cuts': len(rows),
                        'chosen': {a: sum(r['audit']['selected'] == a for r in rows) for a in ('retain', *MENU)},
                        **{k: sum(r['audit'][k] for r in rows) for k in ('supported','unsupported','harmful','missed','no_verified_repair')},
                        'loss': {a: float(np.mean([r['loss'][r['audit']['selected'] if a == 'selected' else a] for r in rows]))
                                 for a in ('selected', 'retain', *rows[0]['decision']['eligible'])},
                        'weekly': {week: {a: float(np.mean([r['loss'][r['audit']['selected'] if a == 'selected' else a][7*i:7*i+7]
                                                           for r in rows])) for a in ('selected', 'retain', *rows[0]['decision']['eligible'])}
                                   for i, week in enumerate(TEST)}})
    return tab


def main(path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if trace.sha(path) != trace.ARCHIVE_SHA:
        raise ValueError('Unexpected raw matrix archive hash')
    if set((*TRAIN, *VALID, *TEST)) & set(trace.WEEKS):
        raise ValueError('Previous manuscript dates overlap')
    costs, nodes = trace.graph_inputs()
    pairs = [(a, b) for a in nodes for b in nodes if a != b]
    intact = trace.incidence(costs, nodes, pairs)
    edges = sorted(costs)
    raw = datasets(path, (*TRAIN, *VALID), pairs)
    normal = raw @ intact
    choices, models, cuts, excluded = [], {}, [], []
    (OUT / 'checkpoints').mkdir(parents=True, exist_ok=True)
    for removed in sorted(set(tuple(sorted(e)) for e in edges)):
        changed = trace.incidence(costs, nodes, pairs, removed)
        if changed is None:
            excluded.append({'cut': removed, 'reason': 'disconnected'})
            continue
        diverted = raw @ changed
        impact = (diverted[:2] - normal[:2]).mean(axis=(0, 1))
        candidates = [i for i in range(len(edges)) if set(edges[i]) != set(removed) and impact[i] > 1e-10]
        if not candidates:
            excluded.append({'cut': removed, 'reason': 'no training-positive surviving edge'})
            continue
        j = min(candidates, key=lambda i: (-impact[i], edges[i]))
        center, scale = normal[:2, :, j].mean(), normal[:2, :, j].std()
        assert scale > 0
        data, curves = fit_all(make_set(normal[:2, :, j], diverted[:2, :, j], center, scale),
                               301130 + len(cuts), OUT / 'checkpoints' / f'fit_{len(cuts):02}.pt')
        models[len(cuts)] = (data, changed, j, center, scale)
        scores = score(data, make_set(normal[2:, :, j], diverted[2:, :, j], center, scale))
        for phase, ledger in scores.items():
            for name in ('no flag', 'flag permitted'):
                allowed = [a for a in MENU if name == 'flag permitted' or not a.startswith('flag')]
                choices.append(dict(id=len(cuts), phase=phase, permission=name,
                                    decision=choose(ledger, MENU, allowed), validation=ledger))
        cuts.append(dict(id=len(cuts), removed=removed, monitor=edges[j], train_mean=float(center),
                         train_std=float(scale), seed=301130 + len(cuts), curves=curves))
        print('training cut', removed, 'monitor', edges[j], flush=True)
    digest = write(OUT / 'locked_choices.json', {'cuts': cuts, 'decisions': choices})
    raw_test = datasets(path, TEST, pairs)
    obs = raw_test @ intact
    ledger = {}
    for i, (model, changed, j, center, scale) in models.items():
        ledger[i] = score(model, make_set(obs[..., j], (raw_test @ changed)[..., j], center, scale))
    held = []
    for r in read(OUT / 'locked_choices.json')['decisions']:
        ls = ledger[r['id']][r['phase']]
        held.append(dict(**r, loss=ls, audit=verify(r['decision'], ls)))
    write(OUT / 'test_day_losses.json', held)
    summary = summarize(held)
    write(OUT / 'summary.json', dict(summary=summary, receipt_sha256=digest, excluded=excluded,
                                     graph_sha256=trace.sha(OLD/'abilene_graph.json'),
                                     archive_sha256=trace.ARCHIVE_SHA, train=TRAIN, valid=VALID, test=TEST,
                                     units='MSE divided by training intact monitored-load variance'))
    for z in summary:
        print(z['phase'], z['permission'], z['cuts'], 'supported', z['supported'],
              'unsupported', z['unsupported'], 'chosen', z['chosen'],
              'losses', {k: round(v, 4) for k, v in z['loss'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=OLD/'inputs/abilene'/trace.FILE)
    with threadpool_limits(limits=1):
        main(parser.parse_args().archive)
