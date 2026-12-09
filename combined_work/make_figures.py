"""Publication figures from the combined study's saved numerical results."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'combined_results';FIG=DATA/'figures';FIG.mkdir(exist_ok=True)
COLORS={'B':'#3F4850','M18':'#207B60','N':'#28618D','Q':'#AF4235','Tree03':'#8A6A37','Tree05':'#806697'}
LABELS={'B':'Baseline','M18':r'$m_{Z_2}>18$ GeV','N':'NN reference','Q':'NN + mass cut','Tree03':'Tree 0.3','Tree05':'Tree 0.5'}
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix',
    'font.size':9,'axes.labelsize':10,'axes.titlesize':10,'legend.fontsize':8,
    'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.7,'lines.linewidth':1.3,
    'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.pad_inches':.04})

def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),dpi=250,bbox_inches='tight');plt.close(fig)

def interval(n):
    n=np.asarray(n,float);alpha=1-.68268949
    lo=np.where(n>0,.5*chi2.ppf(alpha/2,2*n),0.)
    hi=.5*chi2.ppf(1-alpha/2,2*(n+1));return lo,hi

def profile_interval(points,best,value,level=1.):
    pairs=[(p['value'],max(0,p['q']-best['q'])) for p in points]+[(value,0.)]
    pairs=sorted({round(x,10):y for x,y in pairs}.items());x=np.array([p[0] for p in pairs]);y=np.array([p[1] for p in pairs])
    spans=[];left=x[0] if y[0]<=level else None
    for i in range(len(x)-1):
        if y[i]>level and y[i+1]<=level:
            left=x[i]+(x[i+1]-x[i])*(level-y[i])/(y[i+1]-y[i])
        if y[i]<=level and y[i+1]>level:
            right=x[i]+(x[i+1]-x[i])*(level-y[i])/(y[i+1]-y[i]);spans.append([float(left),float(right)]);left=None
    if left is not None:spans.append([float(left),float(x[-1])])
    return spans

def base_figures():
    metrics=pd.read_csv(DATA/'cut_efficiencies.csv');test=metrics[metrics.split.eq('test')].set_index('selection')
    ci=json.loads((DATA/'bootstrap_intervals.json').read_text())['intervals'];names=['M18','N','Q','Tree03','Tree05']
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.55),layout='constrained')
    for i,name in enumerate(names):
        es,eb=test.loc[name,['eff_higgs','eff_background']]
        sc=np.array(ci[name]['signal_efficiency_95']);bc=np.array(ci[name]['background_efficiency_95'])
        axes[0].errorbar(100*(1-eb),100*es,xerr=100*np.array([[bc[1]-eb],[eb-bc[0]]]),yerr=100*np.array([[es-sc[0]],[sc[1]-es]]),
            fmt=['o','s','D','^','v'][i],ms=5,color=COLORS[name],capsize=2,label=LABELS[name])
        v=test.loc[name,'S_over_sqrtB_gain'];c=np.array(ci[name]['S_over_sqrtB_gain_95'])
        axes[1].errorbar(v,4-i,xerr=np.array([[v-c[0]],[c[1]-v]]),fmt='o',color=COLORS[name],capsize=3,ms=5)
    axes[0].set(xlim=(25,60),ylim=(55,94),xlabel='Background rejected [%]',ylabel='Higgs retained [%]')
    axes[0].legend(frameon=False,ncol=1,loc='lower left')
    axes[1].axvline(1,color='#888888',ls='--',lw=.8)
    axes[1].set(yticks=range(5),yticklabels=[LABELS[n] for n in names[::-1]],xlabel=r'Relative $S/\sqrt{B}$',xlim=(.84,1.16),ylim=(-.6,4.6))
    axes[1].tick_params(axis='y',length=0)
    save(fig,'test_performance')

    mc=pd.read_pickle(ROOT/'event_cache/mc_scored.pkl')
    sys.path.insert(0,str(ROOT/'combined_work'));from cuts import selection_masks
    masks=selection_masks(mc);k=mc.split.eq('test')&mc.m4l.ge(120)&mc.m4l.lt(130)&masks['B']
    fig,ax=plt.subplots(figsize=(3.45,2.35),layout='constrained');bins=np.arange(12,62,2)
    for label,process,color in [('Higgs','higgs',COLORS['Q']),('Background',None,COLORS['N'])]:
        j=k&(mc.process.eq(process) if process else mc.label.eq(0));w=mc.loc[j,'weight'].to_numpy()
        h=np.histogram(mc.loc[j,'mZ2'],bins,weights=w)[0]/w.sum()
        ax.stairs(h,bins,color=color,label=label,fill=False)
    ax.axvline(18,color=COLORS['M18'],ls='--');ax.text(18.6,.95,'18 GeV',transform=ax.get_xaxis_transform(),va='top',fontsize=8,color=COLORS['M18'])
    ax.set(xlabel=r'$m_{Z_2}$ [GeV]',ylabel='Fraction / 2 GeV',xlim=(12,54),ylim=(0,None));ax.legend(frameon=False)
    save(fig,'second_pair_mass')

    # Grouped ratio variance retains multiple candidates from the same MC event.
    fig,ax=plt.subplots(figsize=(7.05,2.35),layout='constrained');bins=np.arange(80,251,5)
    bkg=mc.split.eq('test')&mc.label.eq(0)&masks['B'];m=mc.m4l.to_numpy();w=mc.weight.to_numpy()
    for name in ['M18','N','Q']:
        vals=[];errs=[]
        for lo,hi in zip(bins[:-1],bins[1:]):
            ix=bkg&mc.m4l.ge(lo)&mc.m4l.lt(hi);part=mc.loc[ix,['_stat_group','weight']].copy()
            part['passing']=part.weight*masks[name][ix];g=part.groupby('_stat_group')[['weight','passing']].sum();total=g.weight.sum()
            e=g.passing.sum()/total if total else np.nan
            err=np.sqrt(np.sum((g.passing-e*g.weight)**2))/total if total else np.nan
            vals.append(e);errs.append(err)
        vals=np.array(vals);errs=np.array(errs)
        ax.plot((bins[1:]+bins[:-1])/2,vals,color=COLORS[name],label=LABELS[name])
        ax.fill_between((bins[1:]+bins[:-1])/2,np.maximum(0,vals-errs),np.minimum(1,vals+errs),color=COLORS[name],alpha=.1,lw=0)
    ax.axvspan(120,130,color='#999999',alpha=.15,lw=0)
    ax.set(xlabel=r'$m_{4\ell}$ [GeV]',ylabel='Background retention',xlim=(80,250),ylim=(0,1.03));ax.legend(frameon=False,ncol=3)
    save(fig,'mass_acceptance')

    expected=json.loads((DATA/'expected_binning.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.35),layout='constrained')
    for name in ['B','M18','N','Q']:
        a=sorted([r for r in expected if r['fold']=='test' and r['selection']==name],key=lambda r:r['bin_width_GeV'])
        x=np.arange(len(a));z=np.array([r['Asimov_Z'] for r in a]);axes[0].plot(x,z,'o-',color=COLORS[name],label=LABELS[name],ms=3)
        base=np.array([next(v['Asimov_Z'] for v in expected if v['fold']=='test' and v['selection']=='B' and v['bin_width_GeV']==r['bin_width_GeV']) for r in a])
        axes[1].plot(x,100*(z/base-1),'o-',color=COLORS[name],ms=3)
    for ax in axes:ax.set(xticks=[0,1,2],xticklabels=['1','2','5'],xlabel='Common bin width [GeV]')
    axes[0].set(ylabel=r'Nominal expected $Z_A$');axes[0].legend(frameon=False,ncol=2)
    axes[1].axhline(0,color='#888888',ls='--',lw=.8);axes[1].set(ylabel='Change relative to baseline [%]')
    save(fig,'expected_binning')

def fit_figures(width=2.):
    names=['B','M18','N','Q','Tree03','Tree05'];prepared={};summary=[]
    sys.path.insert(0,str(ROOT/'combined_work'));from likelihood import Templates,rates,E_E,E_M
    from run_fits import data_hist
    for name in names:
        tag=f'test_{width:g}GeV_{name}';f=json.loads((DATA/f'fit_{tag}.json').read_text());pp=DATA/f'profiles_{tag}.json'
        profile=json.loads(pp.read_text()) if pp.exists() else None;best=profile['best'] if profile else f['best']
        t=Templates.from_cache(DATA/'mc_fit_inputs.npz',name,'test',width);h=t(best['shape']);mu,beta,ue,um,zd=best['x']
        eff=(1+E_E*ue)*(1+E_M*um);comp=h*np.array([mu,beta,beta*(1+.2*zd),beta])[:,None,None]*eff[None,:,:]
        n=data_hist(DATA/'data_fit_inputs.npz',name,width)
        prepared[name]={'n':n,'components':comp,'best':best,'profile':profile,'original_fit':f}
        row={'selection':name,'mass_GeV':125+best['shape'][0],'strength':mu,'background_factor':beta,'n_observed':int(n.sum()),'Qmin':best['q'],
             'Asimov_Z':f['Asimov_Z_fixed_mass'],'signal_yield':float(comp[0].sum()),'background_yield':float(comp[1:].sum())}
        if profile:
            for key,value in [('mass',row['mass_GeV']),('strength',mu)]:
                spans=profile_interval(profile[key],best,value);row[key+'_68_components']=spans
                row[key+'_68_low']=min(x[0] for x in spans);row[key+'_68_high']=max(x[1] for x in spans)
            p125=min(profile['mass'],key=lambda x:abs(x['value']-125));row['q0_fixed_125']=max(0.,f['background_only']['q']-p125['q'])
        summary.append(row)
    (DATA/'fit_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    pd.DataFrame([{k:v for k,v in r.items() if not k.endswith('_components')} for r in summary]).to_csv(DATA/'fit_summary.csv',index=False)

    def spectra(names,filename,full=False):
        ncols=3;nrows=int(np.ceil(len(names)/3));fig,axes=plt.subplots(nrows,ncols,figsize=(7.05,2.45*nrows),layout='constrained',squeeze=False)
        edges=np.arange(80,250+width/2,width)
        for ax,name in zip(axes.ravel(),names):
            d=prepared[name];n=d['n'].sum(axis=0);comp=d['components'].sum(axis=1)
            # Display in 4 GeV bins, with the final bin 2 GeV in the full range.
            ind=np.arange(0,len(n),2);n=np.add.reduceat(n,ind);comp=np.add.reduceat(comp,ind,axis=1)
            ed=np.r_[edges[ind],250.];centers=(ed[1:]+ed[:-1])/2;low,high=interval(n)
            bg=comp[1:].sum(axis=0)
            ax.stairs(bg,ed,fill=True,color='#D9E4EB',lw=0,label='Background')
            ax.stairs(bg,ed,color=COLORS['N'],lw=1)
            ax.stairs(comp.sum(axis=0),ed,color=COLORS['Q'],lw=1.25,label='Signal + background')
            ax.errorbar(centers,n,xerr=np.diff(ed)/2,yerr=[n-low,high-n],fmt='o',ms=2.5,color='black',capsize=1.5,elinewidth=.65,label='Data')
            ax.set(xlim=(80,250 if full else 160),xlabel=r'$m_{4\ell}$ [GeV]',ylabel='Entries / display bin',title=LABELS[name])
            ax.text(.97,.94,f'N = {int(d["n"].sum())}',transform=ax.transAxes,ha='right',va='top',fontsize=8)
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
        save(fig,filename)
    spectra(['B','M18','Q'],'collision_spectra_main')
    spectra(names,'collision_spectra_all',True)

    for selected,filename,size in [(['B','M18','Q'],'profiles_main',(7.05,2.45)),(names,'profiles_all',(7.05,3.0))]:
        fig,axes=plt.subplots(1,2,figsize=size,layout='constrained')
        for name in selected:
            d=prepared[name];p=d['profile']
            if not p:continue
            for ax,key in zip(axes,['mass','strength']):
                points=sorted(p[key],key=lambda x:x['value']);ax.plot([x['value'] for x in points],[max(0,x['q']-d['best']['q']) for x in points],color=COLORS[name],label=LABELS[name])
        for ax in axes:ax.axhline(1,color='#777777',ls='--',lw=.8);ax.axhline(3.84,color='#999999',ls=':',lw=.8);ax.set(ylim=(0,6),ylabel=r'Profile $q=-2\Delta\ln L$')
        axes[0].set(xlabel=r'$m_H$ [GeV]',xlim=(118,132));axes[1].set(xlabel=r'Signal strength $\mu$',xlim=(0,3.2));axes[1].legend(frameon=False,ncol=2)
        save(fig,filename)
    return prepared,summary

if __name__=='__main__':
    base_figures()
    if all((DATA/f'profiles_test_2GeV_{n}.json').exists() for n in ['B','M18','N','Q','Tree03','Tree05']):
        fit_figures(2.)
    print('Figures generated in',FIG)
