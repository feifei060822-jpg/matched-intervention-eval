"""Re-train a residual target; never fit on the final evaluation period."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--direct-script", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--direct-scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path, required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("ett_direct", args.direct_script)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.H = args.raw_dir
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest, ck = args.out, args.checkpoints
    ck.mkdir(parents=True, exist_ok=True)
    direct_val = json.loads((args.direct_scores/"validation_lock.json").read_text())
    vrows = {r["id"]:r for r in direct_val["rows"]}
    def eval_blocks(model, a, sd, begin, end):
        ix = np.arange(begin, end-24)
        g, _ = base.infer(model, a, ix)
        current, future = a[ix,-1].astype("float64"), a[ix+24,-1].astype("float64")
        l = ((current+g-future)*sd)**2
        assert len(l) == 17*168
        np.testing.assert_allclose(l, ((g-(future-current))*sd)**2, rtol=1e-11, atol=1e-12)
        return l.reshape(17,168).mean(1).tolist()
    vals = []
    for st in base.HASH:
        a, sd = base.data(st, 11520)
        for kind in ("GRU","CfC"):
            for seed in (31,47,73):
                torch.manual_seed(seed)
                m = base.Net(kind)
                opt = torch.optim.Adam(m.parameters(),lr=.002)
                rng = np.random.default_rng(seed)
                hist, best, best_val = {}, None, np.inf
                for it in range(1,801):
                    ix = rng.integers(23,7200-24,size=48)
                    m.train()
                    g,_ = m(base.seq(a,ix))
                    t = torch.from_numpy(a[ix+24,-1] - a[ix,-1])
                    opt.zero_grad(); (g-t).square().mean().backward(); opt.step()
                    if it in (200,400,800):
                        ti = np.arange(7200,8640-24)
                        pred,_ = base.infer(m,a,ti)
                        hist[it] = float(np.mean((pred-(a[ti+24,-1].astype("float64")-a[ti,-1]))**2))
                        if hist[it] < best_val:
                            best = {k:v.detach().clone() for k,v in m.state_dict().items()}
                            best_val = hist[it]
                m.load_state_dict(best)
                key = f"{st}_{kind}_{seed}"
                torch.save(m.state_dict(),ck/(key+".pt"))
                vals.append(dict(id=key,station=st,network=kind,seed=seed,step=min(hist,key=hist.get),
                                 tuning_mse=hist,validation=eval_blocks(m,a,sd,8640,11520)))
                print("validated",key,flush=True)
    lock = dest/"validation_lock.json"
    base.dump(lock,dict(target="OT(t+24)-OT(t)",raw_sha256=base.HASH,rows=vals))
    direct_test_file = args.direct_scores/"test_blocks.json"
    direct_test = json.loads(direct_test_file.read_text())
    assert direct_test["validation_sha256"] == base.digest(args.direct_scores/"validation_lock.json")
    direct = {r["id"]:r for r in direct_test["rows"]}
    test = []; retained = []
    for st in base.HASH:
        a,sd=base.data(st,14400)
        for row in (r for r in vals if r["station"]==st):
            key=row["id"]; m=base.Net(row["network"])
            m.load_state_dict(torch.load(ck/(key+".pt"),weights_only=True))
            v = vrows[key]; old = direct[key]
            assert base.choose(v["validation"])[:2] == (old["choice"],old["minimum"])
            ix = np.arange(11520,14400-24)
            naive = (((a[ix,-1].astype("float64")-a[ix+24,-1])*sd)**2).reshape(17,168).mean(1)
            np.testing.assert_allclose(naive,old["test"]["persistence"],rtol=1e-6,atol=1e-7)
            test.append(dict(id=key,station=st,network=row["network"],seed=row["seed"],step=row["step"],
                             residual=eval_blocks(m,a,sd,11520,14400),direct=old["test"]["frozen"],zero=naive.tolist()))
            if old["choice"]=="frozen":
                b=np.array(v["validation"]["frozen"]); audit=[]
                for k in base.MENU[1:]:
                    d=b-v["validation"][k]
                    audit.append(dict(candidate=k,gain_pct=float(100*d.mean()/b.mean()),wins=int((d>0).sum()),
                                      total=len(d),passes_mean=bool(d.mean()>=.02*b.mean()),passes_wins=bool(3*(d>0).sum()>=2*len(d))))
                retained.append(dict(id=key,validation_minimum=old["minimum"],candidates=audit,
                                     test_frozen=float(np.mean(old["test"]["frozen"])),
                                     test_minimum=float(np.mean(old["test"][old["minimum"]]))))
    assert len(test)==12 and len(retained)==2
    base.dump(dest/"test_blocks.json",dict(validation_sha256=base.digest(lock),direct_test_sha256=base.digest(direct_test_file),rows=test))
    base.dump(dest/"retention.json",retained)
    for st in base.HASH:
        for kind in ("GRU","CfC"):
            rr=[r for r in test if r["station"]==st and r["network"]==kind]
            print(st,kind,[(k,round(float(np.mean([r[k] for r in rr])),5)) for k in ("direct","residual","zero")])

if __name__=="__main__": main()
