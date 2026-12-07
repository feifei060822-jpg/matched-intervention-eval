"""Figures 4–6 from the archived loss arrays. No figure pixels or scores are synthesized."""
from recompute import H,B,load
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator,FormatStrFormatter
from math import ceil
figdir=H/'figures'
ink='#1F303E'; blue='#2877A8';teal='#00796C';orange='#B4651D';violet='#78569A'; grey='#5B6974'
plt.rcParams.update({'font.family':'Arial','font.size':8.4,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.edgecolor':grey,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':8,'ytick.labelsize':8,'axes.titlesize':9,'legend.fontsize':7.5,'pdf.fonttype':42,'svg.fonttype':'none'})
def title(a,s):a.set_title(s,loc='left',weight='bold',pad=6)
def grid(a,axis):a.set_axisbelow(True);a.grid(axis=axis,c='#DBE1E5',lw=.55)
def emit(f,n):
    figdir.mkdir(exist_ok=True)
    for ext in ('pdf','svg','png'):f.savefig(figdir/(n+'.'+ext),dpi=420,facecolor='white')
    plt.close(f)
def leg(m,c,l,fc=None):return Line2D([],[],ls='',marker=m,ms=5,color=c,markerfacecolor=fc or c,label=l)
def route():
    rows=load(B/'route/test_day_losses.json')
    f,ax=plt.subplots(1,2,figsize=(6.78,3.66),sharey=True);f.subplots_adjust(left=.095,right=.985,bottom=.27,top=.9,wspace=.17)
    for a,ph,perm,label,ar,p2,m2,c2 in zip(ax,['history-identical','transition'],['flag permitted','no flag'],['a   Identical history · flag allowed','b   Transition · no flag'],['flag AR3','pooled AR3'],['flag tree','persistence'],['^','x'],[orange,violet]):
        title(a,label);s=[r for r in rows if (r['phase'],r['permission'])==(ph,perm)]
        for j,r in enumerate(s):
            loss=r['loss'];base=np.mean(loss['retain']);val=lambda k:np.mean(loss[k])/base
            a.scatter(val(r['audit']['selected']),j-.2,s=17,marker='o',facecolor=teal if r['audit']['supported'] else 'white',edgecolor=teal,lw=1,zorder=4)
            a.scatter(val(ar),j,s=14,marker='D',color=blue,lw=.4,zorder=3)
            a.scatter(val(p2),j+.2,s=18,color=c2,marker=m2,lw=.95,zorder=3)
        a.set(xscale='log',ylim=(13.65,-.65),xlabel='MSE / retained-GRU MSE');a.axvline(1,c=grey,ls='--',lw=.8)
        a.set_xticks([.05,.1,.2,.5,1,2,4],labels=['.05','.1','.2','.5','1','2','4']);a.xaxis.set_minor_locator(NullLocator());a.set_yticks(range(14),labels=[f'{r["id"]+1:02d}' for r in s]);a.tick_params(axis='y',length=0);grid(a,'y')
        a.set_xlim(.035,4.6)
        # Extend if an actual ratio is beyond this common scale; never clip observed results.
        vals=[np.mean(r['loss'][k])/np.mean(r['loss']['retain']) for r in s for k in [r['audit']['selected'],ar,p2]]
        lo,hi=a.get_xlim(); a.set_xlim(min(lo,.88*min(vals)),max(hi,1.15*max(vals)))
    lo=min(a.get_xlim()[0] for a in ax);hi=max(a.get_xlim()[1] for a in ax);[a.set_xlim(lo,hi) for a in ax];ax[0].set_ylabel('Simulated cut')
    f.legend(handles=[leg('o',teal,'Locked: verified'),leg('o',teal,'Locked: other','white'),leg('D',blue,'AR3 (flag / pooled)'),leg('^',orange,'Flag tree (a)'),leg('x',violet,'Persistence (b)')],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.52,.012),columnspacing=1.6,handletextpad=.3)
    emit(f,'Figure_4')
def state():
    f,ax=plt.subplots(2,2,figsize=(6.78,4.1));f.subplots_adjust(left=.12,right=.98,bottom=.17,top=.92,hspace=.67,wspace=.29)
    hs=['reset','window2','window4','window8','window16','window32','carry'];pol=['carry','reset','zero','mixture gate'];jitter=np.linspace(-.068,.068,6)
    for j,s in enumerate(['decay','cubic']):
        a,b=ax[:,j];token=s.capitalize();title(a,'ab'[j]+'   '+token+' · stationary');title(b,'cd'[j]+'   '+token+' · target sign reversal')
        records=load(B/f'state/{s}/test_trajectory_scores.json')['held'];summary=load(B/f'state/{s}/summary.json')['summary']
        for i,(reg,c,m,ls) in enumerate([('ordinary',blue,'o','-'),('random reset',teal,'s','--')]):
            vals=[summary[reg]['none'][k]['loss'] for k in hs]
            a.plot(range(6),vals[:6],c=c,marker=m,ms=3.2,ls=ls,lw=1);a.plot(6,vals[6],c=c,marker=m,ms=3.2)
            rr=sorted([r for r in records if r['regime']==reg],key=lambda r:r['seed']);assert len(rr)==6
            for k,key in enumerate(pol):
                v=np.array([np.mean(r['rows']['conflict'][key]['loss']) for r in rr]);assert np.isclose(v.mean(),summary[reg]['conflict'][key]['loss'])
                x=k+(i-.5)*.32;b.scatter(x+jitter,v,marker=m,s=12,facecolor='white',edgecolor=c,lw=.65,zorder=3)
                b.plot([x-.095,x+.095],[v.mean()]*2,c=c,lw=2.1,zorder=4)
        a.set(yscale='log',ylim=(.0007,1.15),xticks=range(7),xticklabels=['1','2','4','8','16','32','Carry'],xlabel='Usable history (steps)');a.axvline(5.5,c='#CCD5DA',lw=.6);a.yaxis.set_minor_locator(NullLocator())
        b.set(ylim=(0,max(5.2,b.get_ylim()[1])),xticks=range(4),xticklabels=['Carry','Reset','Zero','Gate'],xlim=(-.52,3.52));b.tick_params(axis='x',length=0);grid(a,'y');grid(b,'y')
    yl=max(a.get_ylim()[1] for a in ax[1]);[a.set_ylim(0,yl) for a in ax[1]];ax[0,0].set_ylabel('NMSE (log scale)');ax[1,0].set_ylabel('NMSE')
    f.legend(handles=[leg('o',blue,'Ordinary training','white'),leg('s',teal,'Random-reset training','white'),Line2D([],[],lw=2,c=ink,label='Six-fit mean (c, d)')],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.53,.014))
    emit(f,'Figure_5')
def feedback():
    r=load(B/'readout/summary.json')['rows'];ix={(z['system'],z['offset'],z['delay'],z['dwell'],z['method']):z['nrmse2'] for z in r}
    delays=(1,3,5,9,15,25);dw=(4,8,12,24,48,96);systems=('decay','cubic');z=[np.array([[ix[s,False,d,k,'EWLS']-ix[s,False,d,k,'latest pair'] for k in dw] for d in delays]) for s in systems]
    vv=ceil(10*max(np.abs(v).max() for v in z))/10;cm=LinearSegmentedColormap.from_list('balanced',['#28638D','#FAF9F3','#A84E17']);norm=TwoSlopeNorm(0,-vv,vv)
    f=plt.figure(figsize=(6.78,3.84)); gs=f.add_gridspec(1,3,width_ratios=[1.15,1.15,.96],left=.079,right=.976,top=.86,bottom=.29,wspace=.42);axes=[f.add_subplot(gs[i]) for i in range(3)]
    for j,(s,a,v) in enumerate(zip(systems,axes,z)):
        title(a,'ab'[j]+'   '+s.capitalize()+' · sign changes');im=a.imshow(v,cmap=cm,norm=norm,aspect='auto')
        a.set(xticks=range(6),xticklabels=dw,yticks=range(6),yticklabels=delays,xlabel='Dwell (steps)');a.tick_params(length=0,pad=3)
        for u in np.arange(.5,5,.999999):
            a.axvline(u,c='white',lw=.55);a.axhline(u,c='white',lw=.55)
        for d,k in np.ndindex(6,6):
            rgb=cm(norm(v[d,k]))[:3]; lum=np.dot([.2126,.7152,.0722],[(a/12.92 if a<=.04045 else ((a+.055)/1.055)**2.4) for a in rgb])
            n=round(float(v[d,k]),2)+0.; a.text(k,d,f'{n:.2f}'.replace('-','−').replace('0.','.'),ha='center',va='center',fontsize=7.0,color='white' if lum<.18 else '#18242D')
    axes[0].set_ylabel('Label delay (steps)');a=axes[2];title(a,'c   Additive offset')
    methods=[('frozen','Frozen'),('latest label','Last label'),('latest pair','Last pair'),('EWLS','EWLS'),('affine','Affine')]
    for j,(s,m,c) in enumerate(zip(systems,['o','s'],[blue,teal])):
        for i,(k,name) in enumerate(methods):a.scatter(ix[s,True,5,48,k],i+(j-.5)*.27,s=22,marker=m,facecolor=c if j==0 else 'white',edgecolor=c,lw=1,zorder=3)
    a.set(yticks=range(5),yticklabels=[x[1] for x in methods],ylim=(4.5,-.5),xlabel='Normalized error');a.tick_params(axis='y',length=0);grid(a,'x')
    x0=axes[0].get_position().x0;x1=axes[1].get_position().x1
    cax=f.add_axes([x0,.125,x1-x0,.035]);cb=f.colorbar(im,cax=cax,orientation='horizontal',ticks=[-vv,0,vv]);cb.outline.set_linewidth(.5);cb.set_label('EWLS minus latest-pair normalized error',labelpad=1)
    a.legend(handles=[leg('o',blue,'Decay'),leg('s',teal,'Cubic','white')],loc='upper center',bbox_to_anchor=(.5,-.24),frameon=False,ncol=2,columnspacing=.55,handletextpad=.22)
    emit(f,'Figure_6')
if __name__=='__main__':route();state();feedback()
