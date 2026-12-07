"""Fit -> validation ledger/locked receipts -> delayed-label evaluation. Raw data not redistributed."""
from pathlib import Path
import hashlib,json,sys,time,platform
import numpy as np
import pandas as pd
import torch
from torch import nn
from ncps.torch import CfC
from river.drift import ADWIN
from sklearn.linear_model import Ridge

H=Path(__file__).resolve().parent
OUT=H/'measurements/ett'
HASH={'ETTh1':'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066','ETTh2':'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b'}
MENU=['frozen','persistence','seasonal','ridge','EWMA','SGD','ADWIN']
def dump(p,v):
    p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n',encoding='utf-8')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(st,n):
    p=H/(st+'.csv');assert digest(p)==HASH[st]
    df=pd.read_csv(p,nrows=n); assert len(df)==n and list(df.columns)==['date','HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']
    assert (pd.to_datetime(df.date).diff().dropna()==pd.Timedelta(hours=1)).all()
    a=df.iloc[:,1:].to_numpy(dtype=np.float64); assert np.isfinite(a).all()
    center=a[:7200].mean(0);sd=a[:7200].std(0);assert (sd>0).all()
    return ((a-center)/sd).astype('float32'), float(sd[-1])
class Net(nn.Module):
    def __init__(self,kind):
        super().__init__();self.r=(nn.GRU(7,24,batch_first=True) if kind=='GRU' else CfC(7,24,return_sequences=False,backbone_units=24,backbone_layers=1));self.head=nn.Linear(24,1)
    def forward(self,x):
        o,_=self.r(x);z=o[:,-1] if o.ndim==3 else o
        return self.head(z).flatten(),z
def seq(a,idx):return torch.from_numpy(a[idx[:,None]+np.arange(-23,1)])
def infer(m,a,idx):
    m.eval()
    with torch.no_grad():
        chunks=[m(seq(a,b)) for b in np.array_split(idx,max(1,int(np.ceil(len(idx)/160))))]
        return tuple(torch.cat([c[i] for c in chunks]).numpy().astype('float64') for i in (0,1))
def fit(m,a,seed):
    rng=np.random.default_rng(seed);opt=torch.optim.Adam(m.parameters(),lr=.002); hist={};best=None; bestloss=np.inf
    for k in range(1,801):
        m.train();idx=rng.integers(23,7200-24,size=48);pred,_=m(seq(a,idx)); tar=torch.from_numpy(a[idx+24,-1])
        opt.zero_grad(); loss=(pred-tar).square().mean();loss.backward();opt.step()
        if k in (200,400,800):
            ti=np.arange(7200,8640-24);x,_=infer(m,a,ti);v=float(np.mean((x-a[ti+24,-1])**2));hist[k]=v
            if v<bestloss:bestloss=v;best={n:t.detach().clone() for n,t in m.state_dict().items()}
    m.load_state_dict(best);return hist
def ridge(a):
    ix=np.arange(23,7200-24);return Ridge(alpha=1.,solver='cholesky').fit(seq(a,ix).reshape(len(ix),-1).numpy().astype('float64'),a[ix+24,-1])
def online(g,h,y):
    n=len(g);z=np.column_stack([h,np.ones(n)]);b=0.; w=np.zeros(z.shape[1]);trigger_bias=0.;hist=[];det=ADWIN(delta=.002);alarm=[]
    res={k:np.empty(n) for k in ('EWMA','SGD','ADWIN')}
    for i in range(n):
        j=i-24
        if j>=0:
            e=y[j]-g[j];hist.append(e);b=.95*b+.05*e
            w+=.05*(e-w@z[j])*z[j]/(1e-8+z[j]@z[j])
            det.update(min(1.,abs(e)/3.))
            if det.drift_detected:trigger_bias=float(np.mean(hist[-168:]));alarm.append(i)
        res['EWMA'][i]=g[i]+b;res['SGD'][i]=g[i]+w@z[i];res['ADWIN'][i]=g[i]+trigger_bias
    return res,alarm
def clock_check():
    rng=np.random.default_rng(4);g=rng.normal(size=510);h=rng.normal(size=(510,24));y=rng.normal(size=510);old,_=online(g,h,y);y[69:]+=10.;new,_=online(g,h,y)
    assert all(np.array_equal(old[k][:93],new[k][:93]) for k in old) and any(not np.array_equal(old[k][93:],new[k][93:]) for k in old)
def ledger(m,r,a,scale,start,stop):
    ix=np.arange(start,stop-24);tar=a[ix+24,-1].astype('float64');g,h=infer(m,a,ix);pred,alarms=online(g,h,tar)
    pred.update(frozen=g,persistence=a[ix,-1],seasonal=a[ix+24-168,-1],ridge=r.predict(seq(a,ix).reshape(len(ix),-1).numpy()))
    assert len(ix)==17*168
    return {k:(((p-tar)*scale)**2).reshape(17,168).mean(1).tolist() for k,p in pred.items()},alarms
def choose(rows):
    b=np.asarray(rows['frozen']);m=.02*b.mean();eligible=[]
    for k in MENU[1:]:
        d=b-rows[k]
        if d.mean()>0 and d.mean()>=m and 3*np.sum(d>0)>=2*len(d):eligible.append((k,float(d.mean())))
    best=max((v for _,v in eligible),default=0);near=[k for k,v in eligible if best-v<=m]
    return near[0] if near else 'frozen',min(MENU,key=lambda k:np.mean(rows[k])),near
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);clock_check()
    ck=H/'local_only_checkpoints';ck.mkdir(exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);t=time.perf_counter()
    if 'score-only' not in sys.argv:
        rows=[]
        for st in HASH:
            a,sd=data(st,11520);r=ridge(a)
            for kind in ('GRU','CfC'):
                for seed in (31,47,73):
                    torch.manual_seed(seed);m=Net(kind);hist=fit(m,a,seed);v,al=ledger(m,r,a,sd,8640,11520);locked,minimum,near=choose(v)
                    key=f'{st}_{kind}_{seed}';torch.save(m.state_dict(),ck/(key+'.pt'))
                    row=dict(id=key,station=st,network=kind,seed=seed,parameters=sum(p.numel() for p in m.parameters()),tuning_standardized_mse=hist,step=min(hist,key=hist.get),validation=v,choice=locked,minimum=minimum,near=near,validation_alarms=al)
                    rows.append(row);print('locked',key,row['step'],locked,minimum,round(time.perf_counter()-t),flush=True)
        dump(OUT/'validation_lock.json',dict(raw_sha256=HASH,menu=MENU,rows=rows))
    lock=OUT/'validation_lock.json';v=json.loads(lock.read_text());rows=[]
    for st in HASH:
        a,sd=data(st,14400);r=ridge(a)
        for z in [e for e in v['rows'] if e['station']==st]:
            m=Net(z['network']);m.load_state_dict(torch.load(ck/(z['id']+'.pt'),weights_only=True))
            te,al=ledger(m,r,a,sd,11520,14400);rows.append(dict(id=z['id'],station=st,network=z['network'],seed=z['seed'],test=te,choice=z['choice'],minimum=z['minimum'],test_alarms=al))
    dump(OUT/'test_blocks.json',dict(validation_sha256=digest(lock),rows=rows));print('Test ledgers',len(rows),flush=True)
if __name__=='__main__':main()
