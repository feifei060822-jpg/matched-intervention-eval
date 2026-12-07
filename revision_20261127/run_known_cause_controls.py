"""Cross the individual repairs while fixing the non-intervened resources."""

import itertools
from pathlib import Path

import numpy as np
import torch

from run_real import HERE, sha, write_json
from verify_independent_cases import N, SEED

CASES=('missing_information','restricted_class','stalled_fit','support_shift')
PROBES=('base','reveal','expand','restart','cover')
FIT_STEPS=40
EPS=1e-12


def mse(values,target):
    return float(np.mean((values-target)**2))


def lin(x,z,y):
    return z @ np.linalg.lstsq(x,y,rcond=None)[0]


def fit_gain(x,y,start):
    gain=torch.tensor(start,dtype=torch.float64,requires_grad=True)
    optim=torch.optim.SGD([gain],lr=.2)
    x,y=map(torch.from_numpy,(x,y))
    for _ in range(FIT_STEPS):
        loss=((gain.relu()*x-y)**2).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    return gain.detach().relu().item()


def observe(rows,visible):
    x=rows.copy()
    if not visible:
        x[:,1]=0
    return x


def attributes(rows,case,probe):
    a,b,v=observe(rows,case!='missing_information' or probe=='reveal').T
    if case in ('stalled_fit','support_shift'):
        return (a*b*v)[:,None]
    basis=[np.ones_like(a),a,b]
    if case=='missing_information' or probe=='expand':
        basis.append(a*b*v)
    return np.stack(basis,axis=1)


def risk_reference(deployment,case):
    raw=observe(deployment,case!='missing_information')
    tgt=np.prod(deployment,axis=1)
    mu=np.asarray([tgt[np.all(raw==x,axis=1)].mean() for x in raw])
    with_class=attributes(deployment,case,'base')
    if case=='stalled_fit':
        x=with_class[:,0]
        gain=max(0,float((x@tgt)/(x@x)))
        class_oracle=gain*x
    else:
        class_oracle=lin(with_class,with_class,tgt)
    return mse(mu,tgt),mse(class_oracle,tgt)


def probe_case(cause,probe,design,test):
    train=design.copy()
    train[:,2]=float(cause!='support_shift' or probe=='cover')
    # Ramp only the permitted ReLU initial value. The explicit expansion
    # uses a direct linear bypass and can also fix the stalled fit.
    x=attributes(train,cause,probe)
    h=attributes(test,cause,probe)
    y=np.prod(train,axis=1)
    if cause=='stalled_fit' and probe!='expand':
        hy=fit_gain(x[:,0],y,.2 if probe=='restart' else -1.)*h[:,0]
        n_changed=1
    else:
        hy=lin(x,h,y)
        n_changed=x.shape[1]
    return hy,n_changed


def main():
    torch.set_num_threads(1)
    grid=np.array(list(itertools.product([-1.,1.],repeat=2)))
    factorial=np.c_[grid,np.ones(4)]
    test=np.c_[2*np.random.default_rng(SEED).integers(0,2,size=(N,2))-1,np.ones(N)]
    target=np.prod(test,axis=1)
    previous=mse(np.r_[0,target[:-1]],target)
    observations=[]
    for cause in CASES:
        f,m=risk_reference(factorial,cause)
        f=0. if f<EPS else f
        m=0. if m<EPS else m
        performance={}
        for name in PROBES:
            p,k=probe_case(cause,name,factorial,test)
            performance[name]={'mse':mse(p,target),'fit_parameter_count':k}
        if f>EPS:
            supported='reveal'
        elif m>f+EPS:
            supported='expand'
        elif performance['restart']['mse']<=m+EPS:
            supported='restart'
        elif performance['cover']['mse']<=m+EPS:
            supported='cover'
        else:
            supported='unresolved'
        assert performance['base']['mse']==1.0 and performance[supported]['mse']<EPS
        assert performance['base']['fit_parameter_count']==performance['reveal']['fit_parameter_count']
        observations.append({'fixture':cause,'supported_probe':supported,'frozen_mse':performance['base']['mse'],
             'persistence_mse':previous,'information_floor':f,'class_floor_on_test_support':m,
             'probe_results':performance,'repaired_mse':performance[supported]['mse'],'n_scored':N})
    assert [o['supported_probe'] for o in observations]==list(PROBES[1:])
    write_json(HERE/'results/summaries/diagnostic_factorial.json',{'cases':observations,'replay_seed':SEED,
                 'updates':FIT_STEPS,'protocol_sha256':sha(HERE/'known_cause_protocol.md'),
                 'script_sha256':sha(Path(__file__))})
    for row in observations:
        print(row['fixture'],row['supported_probe'],{k:round(v['mse'],6) for k,v in row['probe_results'].items()})


if __name__=='__main__':
    main()
