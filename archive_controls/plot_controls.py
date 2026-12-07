"""Rebuild the historical controls from immutable aggregate/time-course records."""
from pathlib import Path
import csv,json,hashlib,argparse
from statistics import fmean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
H=Path(__file__).resolve().parent
def rows(n):
    with (H/'source'/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=H/'figures');out=p.parse_args().out;out.mkdir(exist_ok=True,parents=True)
    trace=rows('trace.csv');gap=rows('gap.csv');seed=rows('seed_gap.csv');tim=rows('time.csv')
    ref=json.loads((H/'source/trace_report.json').read_text())
    post=[r for r in trace if r['phase']=='post']
    assert len(post)==70 and len(trace)==140
    for k in ['carry','reset']:assert abs(fmean(float(r[k+'_normalized_squared_error']) for r in post)-ref['post_nmse_'+k])<2e-6
    for r in gap:
        for col,model in [('left_mean','cfc_dt'),('right_mean','cfc_gapblind')]:
            vals=[float(x['post_nmse']) for x in seed if x['model']==model and x['system']==r['system'] and x['strength']==r['strength']]
            assert len(vals)==10 and abs(fmean(vals)-float(r[col]))<1e-12
    navy='#243B53';blue='#26749D';orange='#AB5729';teal='#14796E';muted='#5E6871'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#87949E','axes.linewidth':.6,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axs=plt.subplots(2,2,figsize=(7.08,4.18));fig.subplots_adjust(left=.166,right=.978,bottom=.135,top=.915,hspace=.69,wspace=.40)
    ax,b,c,d=axs.ravel()
    def title(ax,l,s):ax.set_title(l+'   '+s,loc='left',fontsize=9,weight='bold',color=navy,pad=5)
    x=np.arange(140)
    for axes in (ax,b):
        axes.axvspan(70,139,color='#F2ECE4',zorder=-3);axes.axvline(70,color=muted,ls=':',lw=.8)
        axes.set(xlim=(0,139),xlabel='Forecast step',xticks=[0,35,70,105,139]);axes.tick_params(length=2.5)
    for k,lab,col,ls in [('evaluation_target','Target',navy,'-'),('physical_next_state','Physical','#747E89',':'),('carry_prediction','Carry',orange,'--'),('reset_prediction','Reset',teal,'-.')]:
        series=np.array([float(r[k]) for r in trace])
        if k=='physical_next_state':series[:70]=np.nan
        ax.plot(x,series,lw=1.15 if k=='physical_next_state' else .95,label=lab,color=col,ls=ls)
    ax.set_ylabel('State (model units)');title(ax,'a','One LTC trajectory')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.32),ncol=4,frameon=False,fontsize=6.8,handlelength=1.3,columnspacing=.65)
    for k,col,ls in [('carry',orange,'--'),('reset',teal,'-.')]:
        y=np.array([float(r[k+'_normalized_squared_error']) for r in trace]);yy=[y[max(0,i-4):i+1].mean() for i in x]
        b.plot(x,yy,color=col,ls=ls,lw=1.05)
    b.set_ylabel('Rolling squared error');title(b,'b','Error after the target reversal')
    c.axvline(0,ls=':',lw=.9,color=muted)
    for i,r in enumerate(gap):
        g=float(r['mean_difference']);lo=float(r['ci95_low']);hi=float(r['ci95_high'])
        c.errorbar(g,3-i,xerr=[[g-lo],[hi-g]],fmt='o' if i<2 else 's',color=blue if i<2 else orange,ms=4,capsize=2,lw=1.2)
    c.set(yticks=[3,2,1,0],yticklabels=[r['system'].title()+' / '+r['strength'] for r in gap],ylim=(-.55,3.55),xlabel='NMSE: elapsed-time − gap-blind CfC');title(c,'c','Value of elapsed time')
    for i,m in enumerate(['GRU','LSTM','CfC','LTC']):
        for key,col,off,marker in [('electricity',blue,-.13,'o'),('gas',orange,.13,'D')]:
            v=[float(r['training_seconds']) for r in tim if r['model']==m.lower() and r['dataset']==key];assert len(v)==10
            d.scatter(np.arange(10)*.014-.063+i+off,v,color=col,s=7,alpha=.52,marker=marker,edgecolors='none')
            d.plot([i+off-.085,i+off+.085],[np.mean(v)]*2,color=navy,lw=1.45)
            if i==0:d.scatter([],[],s=17,c=col,marker=marker,label=key.title())
    d.set(yscale='log',ylim=(.3,205),xticks=range(4),xticklabels=['GRU','LSTM','CfC','LTC'],ylabel='Seconds per training fit')
    d.legend(frameon=False,loc='upper left',fontsize=7,handletextpad=.3);title(d,'d','Wall time on the two streams')
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    assert min(t.get_window_extent(renderer).x0 for t in c.get_yticklabels())>4, 'clipped condition label'
    for ext in ('png','svg','pdf'):fig.savefig(out/('Figure_S2.'+ext),dpi=440,facecolor='white')
    plt.close(fig)
if __name__=='__main__':main()
