"""Verify the sealed v2 score archive, Python >=3.10, standard library only."""
import csv,hashlib,json,math,subprocess,sys
from pathlib import Path
from statistics import fmean
R=Path(__file__).resolve().parent
def load(n):return json.loads((R/n).read_text(encoding='utf-8'))
def read(n):return list(csv.DictReader((R/n).open(encoding='utf-8-sig',newline=''),delimiter='\t' if str(n).endswith('.tsv') else ','))
def sha(n):return hashlib.sha256((R/n).read_bytes()).hexdigest()
def main():
    for path in ('verify_release.py','verify_s2.py'):
        subprocess.run([sys.executable,'-B',str(R/path)],cwd=R,check=True)
    pair='extension_delta/scores/'; lock=load(pair+'validation_lock.json'); ter=load(pair+'test_blocks.json')
    assert ter['validation_sha256']==sha(pair+'validation_lock.json') and ter['direct_test_sha256']==sha('extension/measurements/ett/test_blocks.json')
    a=load('extension/measurements/ett/validation_lock.json');old=load('extension/measurements/ett/test_blocks.json')
    v={r['id']:r for r in a['rows']};old={r['id']:r for r in old['rows']}
    xs=read('extension/tables/Table_S11a.tsv'); assert len(xs)==len(ter['rows'])==len(lock['rows'])==12
    for t,z,row in zip(ter['rows'],lock['rows'],xs,strict=True):
        key=t['id'];assert key==z['id'] and z['step']==int(min(z['tuning_mse'],key=z['tuning_mse'].get))
        assert t['direct']==old[key]['test']['frozen'] and len(z['validation'])==17
        assert all(math.isclose(x,y,rel_tol=1e-6,abs_tol=1e-7) for x,y in zip(t['zero'],old[key]['test']['persistence'],strict=True))
        for k,lab in [('direct','Direct level'),('residual','Predict change'),('zero','Zero change')]:
            assert len(t[k])==17 and row[lab]==f'{fmean(t[k]):.3f}'
        assert row['Record / model']==t['station']+' / '+t['network'] and row['Seed']==str(t['seed'])
    ret=load(pair+'retention.json');assert {r['id'] for r in ret}=={k for k in v if v[k]['choice']=='frozen'}
    for r in ret:
        k=r['id'];vs=v[k]['validation'];base=vs['frozen']
        for c in r['candidates']:
            ds=[x-y for x,y in zip(base,vs[c['candidate']],strict=True)]
            assert math.isclose(fmean(ds)/fmean(base)*100,c['gain_pct'],abs_tol=1e-9)
            assert c['wins']==sum(y>0 for y in ds) and c['passes_mean']==(c['gain_pct']>=2.0) and c['passes_wins']==(3*c['wins']>=2*len(ds))
            assert not (c['passes_wins'] and c['passes_mean'])
    assert [(r['id'],r['candidates'][0]['wins']) for r in ret]==[('ETTh1_GRU_47',10),('ETTh2_CfC_73',11)]
    pre='archive_controls/source/'
    for n,x in load(pre+'provenance.json')['members'].items():assert sha(pre+n)==x['extracted_sha256']
    gs=read(pre+'seed_gap.csv');gap=read(pre+'gap.csv')
    for r in gap:
        for mod,col in [('cfc_dt','left_mean'),('cfc_gapblind','right_mean')]:
            ys=[float(i['post_nmse']) for i in gs if (i['strength'],i['system'],i['model'])==(r['strength'],r['system'],mod)]
            assert len(ys)==10 and math.isclose(fmean(ys),float(r[col]),abs_tol=1e-10)
    tr=read(pre+'trace.csv');re=load(pre+'trace_report.json')
    assert re['training_seed']==101 and re['trajectory_seed']==900031000 and len(tr)==140 and len([r for r in tr if r['phase']=='post'])==70
    for s in ['carry','reset']:
        assert abs(fmean(float(r[s+'_normalized_squared_error']) for r in tr if r['phase']=='post')-re['post_nmse_'+s])<2e-6
    times=read(pre+'time.csv');tab=read('extension/tables/Table_S12.tsv')
    for row in tab:
        for ds,ind in [('electricity',0),('gas',1)]:
            subset=[r for r in times if r['dataset']==ds and r['model']==row['Backbone'].lower()]
            assert len(subset)==10
            ordered=list(csv.reader((R/'extension/tables/Table_S12.tsv').open(encoding='utf-8'),delimiter='\t'));match=next(x for x in ordered if x[0]==row['Backbone'])
            assert match[3+3*ind]==f"{fmean(float(r['training_seconds']) for r in subset):.2f}"
    print('v2 verified: all 12 residual-target fits, 2 abstentions / 12 candidate-gate records, 4 time-warp contrasts, 80 timing records and 140 LTC trace points.')
if __name__=='__main__':main()
