"""Retrospective calculations from paired loss ledgers. Run from project or beside a public checkout."""
import os,json,itertools as it,hashlib,math,sys
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent; ROOT=Path(os.environ.get('MATCHED_SOURCE',str(H.parent)))
B=ROOT/'revision_20261130/results';O=H/'measurements'
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=1,allow_nan=False)+'\n',encoding='utf-8')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def blind():
    v=load(B/'blind/locked_choices.json'); t={tuple(z['id']):z for z in load(B/'blind/test_blocks.json')}
    assert digest(B/'blind/locked_choices.json')==load(B/'blind/summary.json')['receipt_sha256']
    base='retain'; menu=[base]+v[0]['decision']['eligible'];out=[];allp=np.array(list(it.permutations(range(1,len(menu)))),int); switches=[];tally=[];cs=[];tt=[]
    signs=np.array(list(it.product([-1,1],repeat=8)));detail=[]
    for z in v:
        test=t[tuple(z['id'])]; assert menu[1:]==z['decision']['eligible']
        dv=np.array([z['validation'][k] for k in menu]);dt=np.array([test['loss'][k] for k in menu]);g=dv[0]-dv;w=(g>0).mean(1);gain=g.mean(1);mean=dv.mean(1);margin=z['decision']['margin'];scale=mean[0]
        assert dv.shape==(7,8) and dt.shape==(7,12)
        def possible(threshold,wins,near=.02):
            take=(gain>0)&(gain>=threshold*scale)&(w>=wins)
            if not np.any(take):return []
            return np.flatnonzero(take&(gain[take].max()-gain<=scale*near)).tolist()
        def first(c):return c[0] if c else 0
        tie=possible(.02,2/3);lock=first(tie);assert [menu[i] for i in tie]==z['decision']['near_ties'] and menu[lock]==z['decision']['selected']
        winner=int(mean.argmin())
        pv=(signs@g[1:].T>=g[1:].sum(1)-1e-12*np.maximum(1.,np.abs(g[1:]).sum(1))).mean(0)
        ids=np.argsort(pv);hol=np.empty_like(pv);hol[ids]=np.maximum.accumulate(np.minimum(1,pv[ids]*np.arange(6,0,-1)))
        choices={'Full':lock,'Min MSE':winner,'Min + gain':winner if gain[winner]>=margin else 0,'Min + wins':winner if w[winner]>=2/3 else 0,
                 'Min + sign flip':winner if winner and pv[winner-1]<=.05 else 0,'Min + Holm':winner if winner and hol[winner-1]<=.05 else 0,
                 'Gates, no tie margin':first(possible(.02,2/3,0)),'Reverse order':tie[-1] if tie else 0}
        for th,win in it.product([0,.01,.02,.05],[.5,2/3,.75]):choices[f'grid {th:.2f} {win:.4f}']=first(possible(th,win))
        testd=dt[0]-dt; tg=testd.mean(1);scores=np.column_stack([(tg>0)&(tg>=margin)&(3*(testd>0).sum(1)>=24),tg<0,dt.mean(1)])
        assert bool(scores[lock,0])==test['audit']['supported'] and bool(scores[lock,1])==test['audit']['harmful']
        picks=allp[np.arange(len(allp)),np.isin(allp,tie).argmax(1)] if tie else np.zeros(len(allp),int)
        tally.append(scores[picks]);switches.append(picks!=lock);cs.append(test['case']);tt.append(len(tie)>1)
        out.append({k:scores[a].tolist()+[a==0] for k,a in choices.items()})
        detail.append(dict(id=z['id'],stratum=test['case'],raw_p=pv.tolist(),Holm_p=hol.tolist(),near=[menu[k] for k in tie],choices={k:menu[j] for k,j in choices.items()}))
    case=np.array(cs);stable=case=='stable';shift=case=='second shift';assert stable.sum()==shift.sum()==30
    def summ(mat):
        return dict(verified=int(mat[:,0].sum()),harm=int(mat[:,1].sum()),mse=float(mat[:,2].mean()),stable=int(mat[stable,1].sum()),second=int(mat[shift,1].sum()),retained=int(mat[:,3].sum()))
    by={k:summ(np.array([x[k] for x in out])) for k in out[0]}
    ar=np.stack(tally);sw=np.stack(switches);pm=[]
    for j,seq in enumerate(allp):
        pm.append(dict(order=[menu[i] for i in seq],different=int(sw[:,j].sum()),verified=int(ar[:,j,0].sum()),harm=int(ar[:,j,1].sum()),stable=int(ar[stable,j,1].sum()),second=int(ar[shift,j,1].sum()),mse=float(ar[:,j,2].mean())))
    ranges={k:np.quantile([d[k] for d in pm],[0,.5,1]).tolist() for k in list(pm[0])[1:]}
    put(O/'selector.json',dict(rules=by,order_ranges=ranges,near=sum(bool(x) for x in tt),size=210,permutations=len(pm)));put(O/'all_orders.json',pm);put(O/'selector_validation_choices.json',detail)
    print('selector',list(by.items())[:8],ranges)
def route():
    files=['locked_choices','test_day_losses'];l,t=[load(B/'route'/f'{k}.json') for k in files];sd={r['id']:r['train_std'] for r in l['cuts']}; out=[];pairs=[]
    for ph,perm in it.product(['history-identical','transition'],['no flag','flag permitted']):
        subset=sorted([r for r in t if (r['phase'],r['permission'])==(ph,perm)],key=lambda x:x['id']);assert len(subset)==14
        elig=['retain']+subset[0]['decision']['eligible']; names=['Selected']+elig
        norm={k:[] for k in names};phys={k:[] for k in names}
        for r in subset:
            assert elig[1:]==r['decision']['eligible']; assert r['decision']['selected'] in elig
            for k in names:
                a=r['decision']['selected'] if k=='Selected' else k
                blocks=np.array(r['loss'][a]);assert len(blocks)==28
                val=float(blocks.mean());norm[k].append(val);phys[k].append(val*sd[r['id']]**2)
        for k in names:
            b=np.array(phys['retain']);x=np.array(phys[k]);assert (b>0).all() and (x>0).all();ratio=x/b
            out.append(dict(phase=ph,access=perm,policy=k,nmse=float(np.mean(norm[k])),physical=float(np.mean(x)),median=float(np.median(ratio)),geo=float(np.exp(np.log(ratio).mean()))))
        for k in ['pooled AR3']+(['flag GRU','flag AR3'] if perm=='flag permitted' else []):
            ratio=np.array(phys['Selected'])/np.array(phys[k]);pairs.append(dict(phase=ph,access=perm,versus=k,selected_raw=float(np.mean(phys['Selected'])),fixed_raw=float(np.mean(phys[k])),median=float(np.median(ratio)),geo=float(np.exp(np.log(ratio).mean())),wins=int((ratio<1).sum()),ties=int((ratio==1).sum())))
    put(O/'routing.json',dict(policies=out,pairs=pairs));print('route',pairs)
def prior():
    z=load(B/'readout/locked_settings.json');o={}
    for s,a in z.items():
        prof=[]
        for p in (.1,1,10):
            q=min((r for r in a['trials']['EWLS'] if r['setting'][1]==p),key=lambda r:np.mean(r['scores']));prof.append(dict(setting=q['setting'],mse=float(np.mean(q['scores']))))
        o[s]=prof
    put(O/'ewls_profiles.json',o);print('prior',o)
if __name__=='__main__': blind();route();prior()
