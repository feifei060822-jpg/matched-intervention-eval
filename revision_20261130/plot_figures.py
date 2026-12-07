"""Publication-size plots produced directly from the retained paired scores."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, ticker
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures'
OLD=HERE.parent/'revision_20261127'/'results/summaries'
C=dict(ink='#21354B', blue='#357DA5', light='#DAE6EF', teal='#127C70', violet='#77568E',
       amber='#BB6E21', slate='#5E7286', gray='#E4E8EC', black='#232D39')
plt.rcParams.update({'font.family':'Arial','font.size':8.4,'axes.titlesize':9.2,'axes.labelsize':8.5,
                     'xtick.labelsize':7.7,'ytick.labelsize':7.7,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.linewidth':.65,'xtick.major.width':.65,
                     'ytick.major.width':.65,'text.color':C['ink'],'axes.labelcolor':C['ink'],
                     'xtick.color':C['ink'],'ytick.color':C['ink'],'axes.edgecolor':C['slate'],
                     'legend.fontsize':7.5,'pdf.fonttype':42,'svg.fonttype':'none',
                     'lines.solid_capstyle':'round','axes.titlelocation':'left'})


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def panel(ax, letter, subtitle):
    ax.set_title(f'{letter}  {subtitle}',fontweight='bold',loc='left',pad=7)


def grid(ax, axis):
    ax.grid(axis=axis,color=C['gray'],lw=.6,zorder=0)
    ax.set_axisbelow(True)


def emit(fig, name, sources):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/f'{name}.svg',format='svg',facecolor='white')
    fig.savefig(FIG/f'{name}.pdf',format='pdf',facecolor='white')
    fig.savefig(FIG/f'{name}.png',format='png',dpi=450,facecolor='white')
    plt.close(fig)
    (FIG/f'{name}.sources.json').write_text(json.dumps(
        {str(p.relative_to(HERE.parent)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in [Path(__file__),*sources]},indent=2)+'\n',encoding='utf-8')


def blind():
    path=HERE/'results/blind/summary.json'
    r=load(path)
    a=r['strata'][:-1]; q=r['primary']
    fig,(aa,bb)=plt.subplots(1,2,figsize=(6.79,2.84),gridspec_kw={'width_ratios':[1.25,1]})
    fig.subplots_adjust(left=.19,right=.98,bottom=.30,top=.85,wspace=.54)
    panel(aa,'a','Held-out status')
    labels=['Missing field','Interaction','Stale history','Calibration shift','Combined','Stable','Second shift']
    left=np.zeros(len(a))
    panels=[('Supported',[x['supported'] for x in a],C['teal'],''),
            ('Retain',[x['retain'] for x in a],C['light'],''),
            ('Unconfirmed',[x['unsupported']-x['harmful'] for x in a],C['violet'],'///'),
            ('Harmful',[x['harmful'] for x in a],C['amber'],'')]
    for label,z,c,h in panels:
        aa.barh(np.arange(len(a)),z,left=left,height=.58,facecolor=c,
                edgecolor='white',linewidth=.5,hatch=h,label=label)
        left += z
    aa.set(yticks=np.arange(len(a)),yticklabels=labels,xlim=(0,31),ylim=(6.6,-.6),xlabel='Independent trials')
    aa.set_xticks([0,10,20,30]); aa.tick_params(axis='y',length=0); grid(aa,'x')
    panel(bb,'b','Versus uniform policies')
    ticks=['Refit','Expand','Reset','Latest label']
    bb.axvline(0, color=C['slate'], lw=.8)
    for i,v in enumerate(q):
        lo,hi=v['ci']
        bb.errorbar(v['gain'],i,xerr=[[v['gain']-lo],[hi-v['gain']]],fmt='D',
                    color=C['blue'],capsize=2,markersize=4.3,lw=1.25,zorder=3)
    bb.set(yticks=np.arange(4),yticklabels=ticks,xlim=(-.08,3.14),ylim=(3.6,-.6),
           xlabel='Mean MSE reduction')
    bb.set_xticks([0,1,2,3]); bb.tick_params(axis='y',length=0); grid(bb,'x')
    handles=[Patch(facecolor=c,label=l,hatch=h,edgecolor=C['slate'] if h else 'none')
             for l,z,c,h in panels]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.055),ncol=4,frameon=False,
               columnspacing=1.45)
    emit(fig,'Figure_2',[path])


def route():
    path=HERE/'results/route/test_day_losses.json'; rows=load(path)
    fig, axs=plt.subplots(1,2,figsize=(6.79,3.57),sharey=True)
    fig.subplots_adjust(left=.115,right=.985,bottom=.22,top=.87,wspace=.20)
    cases=[('history-identical','flag permitted','Identical history · flag allowed','flag AR3','flag tree'),
           ('transition','no flag','Transition · no flag','pooled AR3','persistence')]
    values=[np.mean(z['loss'][k])/np.mean(z['loss']['retain'])
            for phase,mode,_,p1,p2 in cases for z in rows
            if (z['phase'],z['permission'])==(phase,mode)
            for k in (z['audit']['selected'],p1,p2)]
    for i,(phase,mode,label,policy1,policy2) in enumerate(cases):
        ax=axs[i]; panel(ax,'ab'[i],label)
        r=[z for z in rows if (z['phase'],z['permission'])==(phase,mode)]
        for j,z in enumerate(r):
            loss=z['loss']; baseline=np.mean(loss['retain'])
            x=[np.mean(loss[k])/baseline for k in (z['audit']['selected'],policy1,policy2)]
            ax.scatter(x[0],j-.22,s=18,marker='o',edgecolor=C['teal'],linewidth=.95,
                       facecolor=C['teal'] if z['audit']['supported'] else 'white',zorder=4)
            ax.scatter(x[1],j,s=14,marker='D',facecolor=C['blue'],edgecolor='none',zorder=3)
            ax.scatter(x[2],j+.22,s=18,marker='^',facecolor=C['amber'],edgecolor='none',zorder=3)
        ax.axvline(1,color=C['slate'],lw=.8,ls='--')
        ax.set(xscale='log',xlabel='MSE / retained-GRU MSE',ylim=(13.6,-.6),
               xlim=(min(.045,.81*min(values)),max(4.4,1.10*max(values))))
        ax.set_xticks([.05,.1,.2,.5,1,2,4],labels=['.05','.1','.2','.5','1','2','4'])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_yticks(range(14),labels=[f'{r["id"]+1:02d}' for r in r]); ax.tick_params(axis='y',length=0)
        grid(ax,'y')
    axs[0].set_ylabel('Simulated cut ID')
    handles=[Line2D([],[],marker=m,linestyle='',markersize=4.7,color=c,
                         markerfacecolor=f,label=l) for m,c,f,l in
             [('o',C['teal'],C['teal'],'Locked: supported'),('o',C['teal'],'white','Locked: otherwise'),
              ('D',C['blue'],C['blue'],'Fixed AR3'),('^',C['amber'],C['amber'],'Tree (a) / persistence (b)')]]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.53,.045),ncol=4,frameon=False,
               columnspacing=1.25,handletextpad=.40)
    emit(fig,'Figure_4',[path])


def state():
    systems=('decay','cubic')
    paths=[HERE/'results/state'/s/'summary.json' for s in systems]
    rows=[load(p)['summary'] for p in paths]
    fig,axs=plt.subplots(2,2,figsize=(6.79,4.12))
    fig.subplots_adjust(left=.13,right=.985,bottom=.18,top=.905,hspace=.69,wspace=.32)
    colors=(C['blue'],C['teal'])
    types=('ordinary','random reset')
    history=('reset','window2','window4','window8','window16','window32','carry')
    for i,(s,r) in enumerate(zip(systems,rows)):
        a,b=axs[0,i],axs[1,i]
        panel(a,'ab'[i],s.capitalize()+': stationary')
        panel(b,'cd'[i],s.capitalize()+': target sign flip')
        for j,t in enumerate(types):
            c,m=colors[j],('o','s')[j]
            p=[r[t]['none'][p]['loss'] for p in history]
            a.plot(range(6),p[:6],marker=m,color=c,ls=('-','--')[j],ms=4,lw=1.1)
            a.scatter([6],[p[-1]],marker=m,color=c,s=17,zorder=3)
            labels=('carry','reset','zero','mixture gate')
            b.bar(np.arange(4)+(j-.5)*.33,[r[t]['conflict'][k]['loss'] for k in labels],width=.31,
                  color=c,edgecolor='white',linewidth=.4,hatch='' if j==0 else '//')
        a.axvline(5.52,color=C['gray'],lw=.8)
        a.set(yscale='log',ylim=(.0009,1.1),xticks=range(7),
              xticklabels=['1','2','4','8','16','32','Carry'],xlabel='Usable history (steps)')
        a.yaxis.set_minor_locator(ticker.NullLocator())
        b.set(xticks=np.arange(4),xticklabels=['Carry','Reset','Zero','Gate'],ylim=(0,5.05))
        b.set_yticks([0,1,2,3,4,5]); b.tick_params(axis='x',length=0)
        grid(a,'y'); grid(b,'y')
    axs[0,0].set_ylabel('NMSE (log scale)')
    axs[1,0].set_ylabel('NMSE')
    fig.legend(handles=[Line2D([],[],marker='o',c=colors[0],label='Ordinary training',lw=1.2,ms=4),
                         Line2D([],[],marker='s',c=colors[1],label='Random-reset training',lw=1.2,ls='--',ms=4)],
               loc='lower center',bbox_to_anchor=(.54,.037),ncol=2,frameon=False,columnspacing=2.4)
    emit(fig,'Figure_5',paths)


def feedback():
    path=HERE/'results/readout/summary.json'
    data=load(path)['rows']
    ix={(r['system'],r['offset'],r['delay'],r['dwell'],r['method']):r['nrmse2'] for r in data}
    systems=('decay','cubic'); delays=(1,3,5,9,15,25); dwells=(4,8,12,24,48,96)
    griddata=[np.array([[ix[s,False,d,k,'EWLS']-ix[s,False,d,k,'latest pair'] for k in dwells]
                       for d in delays]) for s in systems]
    vv=np.ceil(10*max(abs(z).max() for z in griddata))/10
    cm=LinearSegmentedColormap.from_list('gain',[C['blue'],'#FCFAF5',C['amber']])
    norm=TwoSlopeNorm(vmin=-vv,vcenter=0,vmax=vv)
    fig=plt.figure(figsize=(6.79,2.90))
    gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.15],wspace=.56)
    fig.subplots_adjust(left=.105,right=.98,bottom=.36,top=.88)
    axes=[fig.add_subplot(gs[0,i]) for i in range(3)]
    for i,(s,z) in enumerate(zip(systems,griddata)):
        ax=axes[i]
        panel(ax,'ab'[i],s.capitalize()+': sign changes')
        hm=ax.imshow(z,cmap=cm,norm=norm,aspect='auto',interpolation='nearest')
        ax.set(xticks=range(len(dwells)),xticklabels=dwells,yticks=range(len(delays)),yticklabels=delays,
               xlabel='Dwell (steps)')
        for e in range(len(dwells)-1):
            ax.axvline(e+.5,color='white',lw=.5)
            ax.axhline(e+.5,color='white',lw=.5)
        for k in (1,3,5):
            for d in (0,2,4,5):
                color='white' if abs(z[d,k])>.74*vv else C['black']
                val=round(float(z[d,k]),1)+0.
                ax.text(k,d,format(val,'.1f').replace('-','−'),ha='center',va='center',
                        color=color,fontsize=7.)
    axes[0].set_ylabel('Label delay (steps)')
    c=fig.add_axes([axes[0].get_position().x0,.163,
                    axes[1].get_position().x1-axes[0].get_position().x0,.046])
    cb=fig.colorbar(hm,cax=c,orientation='horizontal',ticks=[-vv,0,vv])
    cb.outline.set_linewidth(.4)
    cb.set_label('EWLS − latest-pair error',labelpad=2)
    ax=axes[2]; panel(ax,'c','Additive target shift')
    methods=('EWLS','affine','latest pair','frozen')
    color=(C['violet'],C['teal'],C['blue'],C['slate'])
    for i,s in enumerate(systems):
        for j,(m,cc) in enumerate(zip(methods,color)):
            ax.scatter(ix[s,True,5,48,m],i*1.3+(j-1.5)*.2,color=cc,s=21,
                       marker=('o','s','D','x')[j],label=('EWLS' if m=='EWLS' else m.capitalize()) if i==0 else None)
    ax.set(yticks=[0,1.3],yticklabels=['Decay','Cubic'],ylim=(1.82,-.54),xlim=(.35,1.70),
           xlabel='Normalized squared error')
    ax.set_xticks([.5,.75,1,1.25,1.5]); ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    grid(ax,'x')
    ax.legend(bbox_to_anchor=(.53,-.36),loc='upper center',frameon=False,ncol=2,
              columnspacing=.9,handletextpad=.35,handlelength=1.)
    emit(fig,'Figure_6',[path])


def cue():
    path=OLD/'cue.json'
    d=load(path)
    fig,ax=plt.subplots(1,2,figsize=(6.79,2.54),sharey=True)
    fig.subplots_adjust(left=.115,right=.98,bottom=.31,top=.86,wspace=.24)
    for i,(s,row) in enumerate(d.items()):
        pane=ax[i]; panel(pane,'ab'[i],s.capitalize())
        q=[r['q'] for r in next(iter(row.values()))]
        base=[r['bayes_risk']['mean'] for r in next(iter(row.values()))]
        pane.plot(q,base,color=C['slate'],lw=1.3,ls='--',label='Generator risk')
        for j,(label,c,m) in enumerate([('cfc',C['teal'],'o'),('gru',C['violet'],'s')]):
            values=row[label]
            for k,r in enumerate(values):
                x=r['q']+(j-.5)*.006
                z=r['conditional_risk']
                pane.scatter(x,z['mean'],s=18,marker=m,facecolor=c if r['seen_in_training'] else 'white',
                             edgecolor=c,lw=.8,label=('CfC' if label=='cfc' else 'GRU') if k==0 else None,zorder=3)
        pane.set(xlim=(.477,1.022),ylim=(-.035,1.065),xlabel='Cue reliability',
                 xticks=[.5,.6,.7,.8,.9,1.])
        grid(pane,'y')
    ax[0].set_ylabel('Risk / no-cue reference')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.53,.057),ncol=3,
               frameon=False,columnspacing=1.5)
    emit(fig,'Figure_S1',[path])


if __name__=='__main__':
    blind(); route(); state(); feedback(); cue()
