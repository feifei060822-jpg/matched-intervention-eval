"""Evaluate the frozen forest and a causal probability smoother."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from river.forest import ARFClassifier
from scipy.signal import lfilter
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from run_real import HERE, SEEDS, electricity, gas, metrics, orders, sha, write_json

DEST=HERE/'results/simple_controls'
GRID=(0.,.5,.8,.95)


def smooth(values, rho):
    if rho==0:
        return values.copy()
    init=rho*values[:1]
    out,_=lfilter([1-rho],[1.,-rho],values,axis=0,zi=init)
    np.testing.assert_allclose(out[0],values[0],atol=2e-15)
    np.testing.assert_allclose(out.sum(1),1.,atol=2e-14)
    return out


def logit_memory(smoke):
    result={}
    for name,data in (('electricity',electricity('lagged')),('gas',gas())):
        x,y,(a,b),(v,w),blocks,_,_,_=data
        c=LogisticRegression(class_weight='balanced',max_iter=1000).fit(x[a:b],y[a:b])
        if smoke:
            w=min(w,v+180)
        p=c.predict_proba(x[v:w])
        validation={r:metrics(y[v:w],smooth(p,r))['macro_f1'] for r in GRID}
        selected=max(GRID,key=lambda r:(validation[r],-r))
        rows=[]
        for num,(start,end) in enumerate(blocks,1):
            end=min(start+180,end) if smoke else end
            p=c.predict_proba(x[start:end])
            pfx=p.copy()
            pfx[len(p)//2:]=pfx[len(p)//2:,::-1]
            np.testing.assert_array_equal(smooth(p,selected)[:len(p)//2],smooth(pfx,selected)[:len(p)//2])
            labels=y[start:end]
            for mode,draw,ix in orders(labels,name,num):
                for kind,r in (('rowwise',0.),('history',selected)):
                    rows.append({'block':num,'order':mode,'draw':draw,'kind':kind,'rho':r,
                                 **metrics(labels[ix],smooth(p[ix],r))})
        result[name]={'selected':selected,'validation_f1':validation,'rows':rows}
    return result


def frozen_forest(out,smoke):
    x,y,(a,b),_,blocks,_,_,_=electricity('lagged')
    offline=[dict(enumerate(map(float,row))) for row in x[a:min(b,a+120) if smoke else b]]
    for seed in SEEDS[:1] if smoke else SEEDS:
        path=out/f'arf_frozen_{seed}.json'
        if path.exists():
            continue
        start_time=time.perf_counter()
        instance=ARFClassifier(n_models=10,seed=seed)
        for feature,label in zip(offline,y[a:b]):
            instance.learn_one(feature,int(label))
        rows=[]
        for block,(begin,end) in enumerate(blocks,1):
            if smoke:
                end=min(end,begin+120)
            prediction=[]
            for row in x[begin:end]:
                p=instance.predict_proba_one(dict(enumerate(map(float,row))))
                prediction.append([p.get(0,0.),p.get(1,0.)] if p else [.5,.5])
            rows.append({'block':block,**metrics(y[begin:end],np.asarray(prediction))})
        write_json(path,{'method':'arf_frozen','seed':seed,'rows':rows,
                         'seconds':time.perf_counter()-start_time})
        print(f'frozen ARF: seed={seed}',flush=True)


def main(smoke):
    out=DEST/('smoke' if smoke else 'formal')
    stamp=out/'provenance.json'
    metadata={'script_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'additional_controls_protocol.md')}
    if stamp.exists() and json.loads(stamp.read_text(encoding='utf-8'))!=metadata:
        raise ValueError('The saved supplement uses a different protocol or program.')
    if not stamp.exists():
        write_json(stamp,metadata)
    p=out/'logistic_smoother.json'
    if not p.exists():
        write_json(p,logit_memory(smoke))
        print('Causal probability smoother completed.',flush=True)
    frozen_forest(out,smoke)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.smoke)
