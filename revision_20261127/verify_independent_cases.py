"""Verify the known-cause counterexample on an independent prequential order."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import torch

from run_real import write_json
from run_diagnostics import orthogonal_cases

HERE = Path(__file__).resolve().parent
SEED = 938000997
N = 128


def design(a, b, kind):
    values = [np.ones_like(a), a]
    if kind != 'missing':
        values.append(b)
    if kind == 'interaction':
        values.append(a*b)
    return np.stack(values, axis=-1)


def measure(pred, y):
    return float(np.mean((pred - y)**2))


def verify():
    torch.set_num_threads(1)
    exact_fit = orthogonal_cases()
    train = np.array(list(itertools.product([-1.0,1.0], repeat=2)))
    # Each score is for a fresh pair of signs. The analyst alone has the label
    # order and the random generator seed, and the past cannot identify B_t.
    test = 2*np.random.default_rng(SEED).integers(0, 2, size=(N, 2))-1
    train_a, train_b = train.T
    test_a, test_b = test.T
    y_fit = train_a*train_b
    y = test_a*test_b
    deficient = []
    repaired = []
    for kind in ('missing','additive','interaction'):
        d = design(train_a, train_b, kind)
        coef = np.linalg.lstsq(d, y_fit, rcond=None)[0]
        p = design(test_a, test_b, kind) @ coef
        if kind == 'interaction':
            repaired.extend([p,p])
        else:
            deficient.append(p)
    gain = torch.tensor(-1.0, dtype=torch.float64, requires_grad=True)
    refit = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
    y_t = torch.from_numpy(y_fit)
    for scalar, steps in ((gain,20),(refit,40)):
        optimizer = torch.optim.SGD([scalar],lr=.2)
        for _ in range(steps):
            loss = ((scalar.relu()*y_t-y_t)**2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    deficient.append(gain.detach().relu().item()*y)
    repaired.append(refit.detach().relu().item()*y)
    old_coef = np.linalg.lstsq(np.zeros((4,1)), np.zeros(4), rcond=None)[0][0]
    new_coef = np.linalg.lstsq(y_fit[:,None], y_fit, rcond=None)[0][0]
    deficient.append(old_coef*y)
    repaired.append(new_coef*y)
    previous = np.r_[0,y[:-1]]
    result = []
    for p, q, row in zip(deficient,repaired,exact_fit['cases']):
        np.testing.assert_allclose(p, 0, atol=1e-12)
        assert measure(q,y)<1e-12
        result.append({**row,'frozen_mse':measure(p,y),'persistence_mse':measure(previous,y),
                       'repaired_mse':measure(q,y),'n_scored':N})
    write_json(HERE/'results'/'summaries'/'known_cases_independent.json',
               {'replay_seed':SEED,'distribution':'IID equiprobable ordered signs', 'cases':result,
                'fit_uses_factorial_support':True, 'same_observed_target_sequence':True,
                'same_frozen_predictions_to_tolerance':True})


if __name__=='__main__':
    verify()
