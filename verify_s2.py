"""Python 3.10+, stdlib only. Verify the extracted supplementary file, then reconstruct reported contrasts."""
from pathlib import Path
from statistics import fmean,median
from collections import Counter
from itertools import product
from hashlib import sha256
import json,math,csv
R=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return sha256(p.read_bytes()).hexdigest()
def close(a,b):assert math.isclose(a,b,rel_tol=3e-12,abs_tol=1e-12),(a,b)
def run():
    manifest=j(R/'manifest.json')
    for f,sha in manifest.items():assert digest(R/f)==sha,f
    root=R/'revision_20261130/results';ext=R/'extension';m=ext/'measurements'
    v=j(root/'blind/locked_choices.json');te={tuple(r['id']):r for r in j(root/'blind/test_blocks.json')};new=j(m/'selector.json')
    scores={};alts=j(m/'selector_validation_choices.json')
    assert len(v)==len(te)==len(alts)==210
    for a,rec in zip(alts,v,strict=True):
        t=te[tuple(a['id'])];assert t['id']==rec['id'];choices=a['choices'];menu=['retain']+rec['decision']['eligible']
        minimum=min(menu,key=lambda k:fmean(rec['validation'][k]));assert choices['Min MSE']==minimum
        assert choices['Min + gain']==(minimum if fmean(rec['validation']['retain'])-fmean(rec['validation'][minimum])>=rec['decision']['margin'] else 'retain')
        assert choices['Full']==rec['decision']['selected'] and choices['Full']==t['audit']['selected']
        for key,action in choices.items():
            base=t['loss']['retain'];x=t['loss'][action];g=fmean(b-y for b,y in zip(base,x));ok=g>0 and g>=rec['decision']['margin'] and 3*sum(b>y for b,y in zip(base,x))>=2*len(x)
            scores.setdefault(key,[]).append((ok,g<0,t['case'],fmean(x)))
    for method,r in scores.items():
        z=new['rules'][method];assert [sum(q[0] for q in r),sum(q[1] for q in r),sum(q[1] for q in r if q[2]=='stable'),sum(q[1] for q in r if q[2]=='second shift')]==[z[k] for k in ('verified','harm','stable','second')];close(fmean(q[3] for q in r),z['mse'])
    orders=j(m/'all_orders.json');assert len(orders)==len({tuple(q['order']) for q in orders})==720
    assert {q['verified'] for q in orders}=={150} and {q['harm'] for q in orders}=={32}
    assert sum(len(a['near'])>1 for a in alts)==new['near']==123
    rr=j(root/'route/locked_choices.json')['cuts'];sd={z['id']:z['train_std'] for z in rr};rr=j(root/'route/test_day_losses.json')
    for z in j(m/'routing.json')['pairs']:
        sel=[];fix=[]
        for row in rr:
            if (row['phase'],row['permission'])!=(z['phase'],z['access']):continue
            assert z['versus'] in row['decision']['eligible']
            k=row['id'];sel.append(fmean(row['loss'][row['decision']['selected']])*sd[k]**2);fix.append(fmean(row['loss'][z['versus']])*sd[k]**2)
        ratio=[x/y for x,y in zip(sel,fix)];assert len(ratio)==14;close(fmean(sel),z['selected_raw']);close(fmean(fix),z['fixed_raw']);close(median(ratio),z['median']);close(math.exp(fmean(map(math.log,ratio))),z['geo'])
    e=j(m/'ett/validation_lock.json');t=j(m/'ett/test_blocks.json');assert t['validation_sha256']==digest(m/'ett/validation_lock.json')
    assert len(e['rows'])==len(t['rows'])==12
    hits=Counter()
    for v,a in zip(e['rows'],t['rows'],strict=True):
        assert a['id']==v['id'] and all(len(y)==17 for y in a['test'].values())
        xs=v['validation'];assert all(len(y)==17 for y in xs.values())
        baseline=xs['frozen'];threshold=.02*fmean(baseline);passes=[]
        for k in e['menu'][1:]:
            diff=[b-z for b,z in zip(baseline,xs[k])];g=fmean(diff)
            if g>0 and g>=threshold and sum(x>0 for x in diff)*3>=2*len(diff):passes.append((k,g))
        possible=[k for k,g in passes if max(z for _,z in passes)-g<=threshold]
        assert v['near']==possible and a['choice']==v['choice']==(possible[0] if possible else 'frozen')
        assert a['minimum']==min(e['menu'],key=lambda k:fmean(xs[k]))=='persistence'
        hits[a['choice']]+=1
    assert hits=={'persistence':10,'frozen':2}
    elec=j(ext/'electricity/electricity_feedback.json')['rows']; by=[j(ext/'electricity/blocks'/f'{k}.json') for k in range(5101,5121)]
    for z in elec:
        sel=lambda r:(r['method'],r['delay'],r['noise'])==(z['method'],z['delay'],z['noise'])
        vals=[[r['macro_f1'] for r in b['rows'] if sel(r)] for b in by];assert all(len(v)==4 for v in vals);close(fmean(map(fmean,vals)),z['macro_f1']['mean'])
    probs=j(m/'ewls_profiles.json');assert all(len({x['mse'] for x in prof})==3 for prof in probs.values())
    assert j(m/'ewls_check.json')['max_abs_error']<1e-14
    def table(k):
        with (ext/'tables'/('Table_'+k+'.tsv')).open(encoding='utf-8',newline='') as f:return list(csv.reader(f,delimiter='\t'))[1:]
    for row,k in zip(table('1B'),['Full','Min MSE','Min + gain','Min + wins','Min + sign flip','Min + Holm'],strict=True):
        z=new['rules'][k];assert row[1:]==[str(z['verified']),f"{z['mse']:.4f}",str(z['stable']),str(z['second'])]
    for row,k in zip(table('2'),['frozen','persistence','seasonal','ridge','EWMA','SGD','ADWIN','choice','minimum'],strict=True):
        vals=[fmean(fmean(a['test'][a[k] if k in ('choice','minimum') else k]) for a in t['rows'] if (a['station'],a['network'])==(st,model)) for st,model in product(['ETTh1','ETTh2'],['GRU','CfC'])]
        assert row[1:]==[f'{x:.2f}' for x in vals],(row,vals)
    for row in table('S1b'):
        th=int(row[0][:-1])/100
        for col,w in zip(row[1:],(.5,2/3,.75),strict=True):
            z=new['rules'][f'grid {th:.2f} {w:.4f}'];assert col==f"{z['verified']} / {z['stable']} / {z['retained']}"
    for row,z in zip(table('S3b'),j(m/'routing.json')['pairs'],strict=True):
        assert row[2:]==[f"{z['selected_raw']:.5f}",f"{z['fixed_raw']:.5f}",f"{z['median']:.3f}",f"{z['geo']:.3f}"]
    stat=j(m/'checkpoint_sensitivity.json')
    for row in table('S6a'):
        vals=[]
        for step,mode in product((500,1000),('carry','reset')):
            rec=[z for z in stat if (z['system'],z['regime'],z['step'],z['policy'],z['shift'])==(row[0].lower(),row[1].lower(),step,mode,'conflict')];assert len(rec)==6
            for z in rec:close(fmean(z['per_path']),z['mse'])
            vals.append(fmean(z['mse'] for z in rec))
        assert row[2:]==[f'{x:.3f}' for x in vals]
    ref=j(root/'readout/test_trajectory_losses.json')['rows'];ix={(z['system'],z['offset'],z['delay'],z['dwell'],z['method']):fmean(map(fmean,z['losses']))/z['reference_power'] for z in ref}
    for row,method in zip(table('S8a'),['frozen','latest label','EWLS','EWLS reference','latest pair','rolling','ratio EMA','Kalman','affine'],strict=True):
        assert row[1:]==[f'{ix[(s,*case,method)]:.2f}' for s,case in product(('decay','cubic'),((False,1,48),(False,9,12),(False,25,48),(True,5,48)))]
    for row in table('S8b'):
        if row[0]=='Prior weight':
            vals=[next(z['mse'] for z in probs[s] if z['setting'][1]==float(row[1])) for s in ('decay','cubic')];assert row[2:]==[f'{x:.7f}' for x in vals]
    orig=R/'revision_20261127/results/summaries';e=j(orig/'electricity.json');labels=j(orig/'simple_controls.json')['label_table']
    for row,k in zip(table('S9a'),('all_fields','no_nswprice','lagged'),strict=True):
        z=e[k];assert row[1:]==[f'{x:.3f}' for x in (z['gru']['carry']['mean'],z['gru']['reset']['mean'],z['logistic'])]
    for row in table('S9b'):
        noise=row[0].lower();d=int(row[1]);vals=[next(z['macro_f1']['mean'] for z in elec if (z['method'],z['noise'],z['delay'])==(method,noise,d)) for method in ('sgd','arf','previous_label')]
        vals.append(next(z['macro_f1'] for z in labels if (z['noise'],z['delay'])==(noise,d)));assert row[2:]==[f'{x:.3f}' for x in vals]
    print(f"Verified {len(manifest)} hashed materials; 210 paired trials, 720 orders, 14 cuts × 4 clocks, 12 transformer fits and 20 Electricity block ledgers. No raw inputs or weights needed.")
if __name__=='__main__':run()
