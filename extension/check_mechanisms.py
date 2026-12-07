"""Independent closed-form check of EWLS and a paired 500/1000 step GRU checkpoint replay."""
import sys
from recompute import H,ROOT,B,O,put,load
import numpy as np
import torch
sys.path.insert(0,str(ROOT/'revision_20261130'))
import run_state as st
import run_readout as rd
def check():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rng=np.random.default_rng(13);g=rng.normal(size=(2,3,140));y=rng.normal(size=g.shape);worst=0.;checks=0
    for d in [1,5,15,25]:
        for prior in [.1,1,10]:
            lam=.9;cap=1.5;pred=rd.predict(g,y,'EWLS',(lam,prior,cap),d);wanted=g.copy()
            for t in range(d,140):
                n=t-d+1; weights=lam**np.arange(n-1,-1,-1); xx=g[...,:n];yy=y[...,:n]
                ratio=(prior*lam**n+(weights*xx*yy).sum(-1))/(prior*lam**n+(weights*xx**2).sum(-1))
                wanted[...,t]=np.clip(ratio,-cap,cap)*g[...,t]
            worst=max(worst,float(np.max(np.abs(pred-wanted))));np.testing.assert_allclose(pred,wanted,atol=2e-14,rtol=2e-14)
            y2=y.copy();y2[...,75]+=9;p2=rd.predict(g,y2,'EWLS',(lam,prior,cap),d);np.testing.assert_array_equal(p2[...,:75+d],pred[...,:75+d]);checks+=1
    put(O/'ewls_check.json',dict(cases=checks,max_abs_error=worst,lambda_=lam,prior_fraction_at_t70={d:lam**(71-d) for d in [1,5,15,25]}))
    out=[]
    for s in st.SYSTEMS:
        entry=load(B/'state'/s/'locked_fits.json');scale=st.fit_scaler(st.paths(s,'train','none'))
        assert vars(scale)==entry['scaler'];test={k:st.tensorize(st.paths(s,'test',k),scale,torch.device('cpu')) for k in ('none','conflict')}
        for fit in entry['fits']:
            m=st.make_model('gru_dt',entry['width'],scale.dt_mean);ck=B/'state'/s/fit['checkpoint']
            for step in (500,1000):
                m.load_state_dict(torch.load(ck.with_name(f'{step}.pt'),weights_only=True)['weights']);m.eval()
                for shift,(x,y) in test.items():
                    carry,reset=st.basic(m,x);t=y.numpy().astype(float)[:,70:]
                    for mode,p in [('carry',carry),('reset',reset)]:
                        per=((p[:,70:]-t)**2).mean(axis=1);out.append(dict(system=s,seed=fit['seed'],regime=fit['regime'],step=step,shift=shift,policy=mode,mse=float(per.mean()),per_path=per.tolist()))
        archived=load(B/'state'/s/'summary.json')['summary']
        for regime in ['ordinary','random reset']:
            for shift in test:
                for mode in ('carry','reset'):
                    subset=[x['mse'] for x in out if (x['system'],x['step'],x['regime'],x['shift'],x['policy'])==(s,500,regime,shift,mode)]
                    assert len(subset)==6
                    np.testing.assert_allclose(np.mean(subset),archived[regime][shift][mode]['loss'],rtol=1e-7,atol=1e-8)
    put(O/'checkpoint_sensitivity.json',out);print('EWLS closed form',worst,'and checkpoint rows',len(out))
if __name__=='__main__':check()
