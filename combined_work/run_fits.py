"""Run the common likelihood on one frozen selection, with portable inputs."""
from pathlib import Path
import argparse,json,time
import numpy as np
from likelihood import Templates,Fit,rates

ROOT=Path(__file__).resolve().parent.parent

def data_hist(path,selection,width):
    f=np.load(path,allow_pickle=False);k=f['selection_'+selection]
    m=f['mass'][k];c=f['category'][k];nb=int(round(170/width))
    i=np.floor((m-80)/width).astype(int);ok=(i>=0)&(i<nb)
    return np.bincount(c[ok]*nb+i[ok],minlength=6*nb).reshape(6,nb).astype(float)

def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selection',required=True)
    p.add_argument('--fold',choices=['all','test'],default='test');p.add_argument('--width',type=float,default=2.)
    p.add_argument('--iterations',type=int,default=100);p.add_argument('--seeds',type=int,nargs='+',default=[42,142])
    args=p.parse_args();start=time.time();out=ROOT/'combined_results'
    tag=f'{args.fold}_{args.width:g}GeV_{args.selection}';dest=out/f'fit_{tag}.json'
    t=Templates.from_cache(out/'mc_fit_inputs.npz',args.selection,args.fold,args.width)
    n=data_hist(out/'data_fit_inputs.npz',args.selection,args.width)
    observed_fit=Fit(t,n);solutions=[]
    for seed in args.seeds:
        s=observed_fit.optimize(seed=seed,iterations=args.iterations,popsize=10,
            starts=[[-1.97,-.23,-.84]])
        solutions.append(s);print(tag,'observed start',seed,s,flush=True)
    best=min(solutions,key=lambda s:s['q'])
    nulls=[]
    for seed in args.seeds:
        s=observed_fit.optimize(mu=0.,seed=seed,iterations=args.iterations,popsize=10,starts=[best['shape']])
        nulls.append(s);print(tag,'null start',seed,s,flush=True)
    null=min(nulls,key=lambda s:s['q']);q0=max(0.,null['q']-best['q'])
    expected_n=rates(t([0,0,0]),[1,1,0,0,0])
    expfit=Fit(t,expected_n);enulls=[]
    for seed in args.seeds:
        s=expfit.optimize(mu=0.,seed=seed,iterations=args.iterations,popsize=10,starts=[[0,0,0]])
        enulls.append(s);print(tag,'Asimov null start',seed,s,flush=True)
    enull=min(enulls,key=lambda s:s['q'])
    fit_rates=rates(t(best['shape']),best['x']);mu,beta,ue,um,zd=best['x']
    # Individual fitted process yields with the same channel efficiency factors.
    from likelihood import E_E,E_M
    eff=(1+E_E*ue)*(1+E_M*um);ht=t(best['shape'])
    yields=[float(np.sum(eff*ht[0]*mu)),float(np.sum(eff*ht[1]*beta)),
            float(np.sum(eff*ht[2]*beta*(1+.2*zd))),float(np.sum(eff*ht[3]*beta))]
    result={'selection':args.selection,'template_fold':args.fold,'bin_width_GeV':args.width,'fit_range_GeV':[80,250],
        'n_observed':int(n.sum()),'mc_entries_in_guard_range':len(t.w),'best':best,'independent_starts':solutions,
        'background_only':null,'background_only_starts':nulls,'q0_maximum_mass_search':q0,'sqrt_q0_descriptive':float(np.sqrt(q0)),
        'Asimov_background_only':enull,'Asimov_null_starts':enulls,'Asimov_q0_fixed_mass':enull['q'],
        'Asimov_Z_fixed_mass':float(np.sqrt(max(0,enull['q']))),'fitted_process_yields':dict(zip(['higgs','zz','dy','ttbar'],yields)),
        'scope':'Five Gaussian constraints and fixed selected MC membership. No finite-MC or added resolution nuisance. sqrt(q0) after a mass search is descriptive and has no global p-value calibration.',
        'elapsed_seconds':time.time()-start,'histogram_evaluations':t.calls}
    write(dest,result)
    np.savez_compressed(out/f'spectrum_{tag}.npz',observed=n,predicted=fit_rates,
        templates_best=ht,templates_nominal=t([0,0,0]),Asimov=expected_n)
    print('SAVED',dest,result['elapsed_seconds'],'seconds',flush=True)
