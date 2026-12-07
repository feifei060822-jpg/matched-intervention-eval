"""Matched random-reset training and fresh tests of fixed GRU initialization policies."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from threadpoolctl import threadpool_limits

from decision import write, read

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'revision_20261127'))
from run_controlled import (SYSTEMS, SHIFTS, fit_scaler, tensorize, generate_audit_trajectory,
                            width_at_budget, make_model)

OUT = HERE/'results/state'
N_SEEDS = 6
STEPS = 1000
MILESTONES = (100,250,500,1000)
POLICIES = ('carry', 'reset', 'zero', 'window2', 'window4', 'window8', 'window16', 'window32',
            'period8 phase0', 'period8 phase2', 'period8 phase4', 'period8 phase6', 'mixture gate')


def paths(system, stage, shift):
    start, n, length = {'train':(983000000,48,70), 'validation':(984000000,24,140),
                        'test':(985000000,32,140)}[stage]
    start += 100000 * SYSTEMS.index(system)
    return [generate_audit_trajectory(system, shift, 'strong', start+i, length, 70) for i in range(n)]


def fit(scaler, x, y, val, width, seed, restart, dest):
    torch.manual_seed(seed)
    model = make_model('gru_dt', width, scaler.dt_mean)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-5)
    draw = np.random.default_rng(seed)
    cuts = np.random.default_rng([seed,86])
    history, milestones = [], []
    for k in range(1, STEPS+1):
        idx = draw.integers(len(x), size=16)
        f, target = x[idx], y[idx]
        if restart:
            boundaries = np.flatnonzero(cuts.uniform(size=f.shape[1]-1) < .125) + 1
            spans = [0, *boundaries, f.shape[1]]
            p = torch.cat([model(f[:,a:b])[0] for a,b in zip(spans[:-1],spans[1:])], dim=1)
        else:
            p,_ = model(f)
        loss = (p[:,5:]-target[:,5:]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        history.append(float(loss.detach()))
        if k in MILESTONES:
            with torch.no_grad():
                a,b = val
                vc = (model(a)[0][:,5:70]-b[:,5:70]).square().mean()
                vr = (model(a.reshape(-1,1,3))[0].reshape(b.shape)[:,5:70]-b[:,5:70]).square().mean()
            milestones.append(dict(step=k, carry=float(vc), reset=float(vr)))
            torch.save({'weights': model.state_dict(), 'scaler': vars(scaler), 'step': k,
                        'width': width, 'seed': seed, 'restart': restart}, dest / f'{k}.pt')
    return dict(history=history, milestones=milestones)


@torch.inference_mode()
def basic(model, x):
    y = model(x)[0].numpy().astype(float)
    r = model(x.reshape(-1,1,3))[0].numpy().reshape(y.shape).astype(float)
    return y,r


def gate_features(x, carry, reset):
    xx = x.numpy().astype(float)
    return np.stack([np.ones_like(carry), carry, reset, np.abs(carry-reset),
                     np.abs(np.diff(xx[...,0],prepend=xx[...,:1,0],axis=1)), xx[...,2]], axis=-1)


def fit_gate(model, val):
    inputs, carry, reset, target = [], [], [], []
    for x,y in val.values():
        a,b = basic(model,x)
        inputs.append(gate_features(x,a,b)[:,70:].reshape(-1,6))
        carry.append(a[:,70:].ravel()); reset.append(b[:,70:].ravel()); target.append(y.numpy()[:,70:].ravel())
    g,c,r,y = [np.concatenate(a) for a in (inputs,carry,reset,target)]
    def score(w):
        s = expit(g @ w)
        residual = r + s * (c-r) - y
        return np.mean(residual**2) + .001 * np.dot(w,w), (2/len(y))*g.T@(residual*s*(1-s)*(c-r)) + .002*w
    opt = minimize(score, np.zeros(6), jac=True, method='L-BFGS-B')
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x


@torch.inference_mode()
def policies(model,x,gate):
    n,m,d = x.shape
    c,r = basic(model,x)
    z = {'carry': c, 'reset': r, 'zero': np.zeros_like(c)}
    for w in (2,4,8,16,32):
        v = x.unfold(1,w,1).transpose(-1,-2).reshape(-1,w,d)
        w_end = np.concatenate([model(b)[0][:,-1].numpy() for b in v.split(384)]).reshape(n,-1)
        z[f'window{w}'] = np.concatenate([model(x[:,:w-1])[0].numpy(),w_end],axis=1).astype(float)
    for phase in (0,2,4,6):
        bounds = sorted({0, m, *range(phase,m,8)})
        z[f'period8 phase{phase}'] = np.concatenate([model(x[:,a:b])[0].numpy() for a,b in zip(bounds[:-1],bounds[1:])],axis=1).astype(float)
    z['mixture gate'] = r + expit(gate_features(x,c,r) @ gate) * (c-r)
    return z


def metrics(model, gate, x, y, center_over_scale):
    # Equation (5) uses physical values divided by the training scale.
    # Physical zero is not training-standardized zero (the training mean).
    target = y.numpy().astype(float)[:,70:] + center_over_scale
    rows = {}
    for pol, p in policies(model,x,gate).items():
        estimate = p[:,70:] + (0. if pol=='zero' else center_over_scale)
        mse = ((estimate-target)**2).mean(axis=1)
        square = (estimate**2).mean(axis=1)
        cross = (estimate*target).mean(axis=1)
        np.testing.assert_allclose(mse, square - 2*cross + (target**2).mean(axis=1), atol=1e-10)
        rows[pol] = dict(loss=mse.tolist(), squared=square.tolist(), product=cross.tolist())
    return rows


def main(system, score_only=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = OUT / system
    train = paths(system,'train','none')
    validation = {s:paths(system,'validation',s) for s in SHIFTS}
    scaler = fit_scaler(train)
    cpu = torch.device('cpu')
    x,y = tensorize(train,scaler,cpu)
    val = {s:tensorize(v,scaler,cpu) for s,v in validation.items()}
    width, params = width_at_budget('gru_dt',scaler)
    receipt=output/'locked_fits.json'
    if not score_only:
        rows = []
        for seed in range(301160,301160+N_SEEDS):
            for regime in ('ordinary','random reset'):
                dest = output/'checkpoints'/f'{seed}_{regime.replace(" ","_")}'
                dest.mkdir(parents=True, exist_ok=True)
                info = fit(scaler,x,y,val['none'],width,seed,regime=='random reset',dest)
                ckpt = dest/'500.pt'
                model = make_model('gru_dt',width,scaler.dt_mean)
                model.load_state_dict(torch.load(ckpt,weights_only=True)['weights'])
                model.eval()
                gate = fit_gate(model,val)
                rows.append(dict(seed=seed, regime=regime, gate=gate.tolist(), checkpoint=str(ckpt.relative_to(output)), **info))
                print(system,seed,regime,info['milestones'][-2:],flush=True)
        write(receipt,dict(width=width, params=params, scaler=vars(scaler), fits=rows,
                           train=[t.seed for t in train], validation=[t.seed for t in validation['none']]))
    from hashlib import sha256
    locked=read(receipt)
    assert locked['width']==width and locked['scaler']==vars(scaler)
    digest = sha256(receipt.read_bytes()).hexdigest()
    testing = {s:paths(system,'test',s) for s in SHIFTS}
    test = {s:tensorize(v,scaler,cpu) for s,v in testing.items()}
    torch.testing.assert_close(test['none'][0],test['conflict'][0],atol=0,rtol=0)
    np.testing.assert_array_equal(np.stack([t.y[70:] for t in testing['none']]),
                                  -np.stack([t.y[70:] for t in testing['conflict']]))
    held = []
    for row in locked['fits']:
        model = make_model('gru_dt',width,scaler.dt_mean)
        model.load_state_dict(torch.load(output/row['checkpoint'],weights_only=True)['weights'])
        model.eval()
        held.append(dict(seed=row['seed'],regime=row['regime'], rows={s:metrics(model,np.asarray(row['gate']),*parts,
                                                                              scaler.x_mean/scaler.x_std)
                                                                   for s,parts in test.items()}))
    write(output/'test_trajectory_scores.json',dict(held=held, receipt_sha256=digest,
                                                   trajectory_ids=[t.seed for t in testing['none']]))
    summary = {}
    for type_ in ('ordinary','random reset'):
        summary[type_] = {s:{a:{m:float(np.mean([r['rows'][s][a][m] for r in held if r['regime']==type_]))
                               for m in ('loss','squared','product')} for a in POLICIES} for s in SHIFTS}
    write(output/'summary.json',dict(summary=summary, receipt_sha256=digest, width=width, params=params))
    for type_, rec in summary.items():
        print(system,type_,{s:{a:round(k['loss'],4) for a,k in rec[s].items()} for s in ('none','observation','conflict')},flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system',choices=SYSTEMS,required=True)
    parser.add_argument('--score-only', action='store_true')
    with threadpool_limits(limits=1):
        args=parser.parse_args()
        main(args.system,args.score_only)
