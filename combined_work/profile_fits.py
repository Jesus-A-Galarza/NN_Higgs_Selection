"""Profile mass and signal strength with every nuisance refitted."""
from pathlib import Path
import argparse,json,time
import numpy as np
from likelihood import Templates,Fit
from run_fits import data_hist
ROOT=Path(__file__).resolve().parent.parent

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selection',required=True);p.add_argument('--fold',default='test')
    p.add_argument('--width',type=float,default=2.);p.add_argument('--iterations',type=int,default=30)
    args=p.parse_args();out=ROOT/'combined_results';tag=f'{args.fold}_{args.width:g}GeV_{args.selection}'
    source=out/f'fit_{tag}.json';saved=json.loads(source.read_text());best=saved['best']
    t=Templates.from_cache(out/'mc_fit_inputs.npz',args.selection,args.fold,args.width)
    n=data_hist(out/'data_fit_inputs.npz',args.selection,args.width);fit=Fit(t,n)
    # An additional independent start checks the global minimum before profiles.
    extra=fit.optimize(seed=242,iterations=150,popsize=12,starts=[best['shape']])
    if extra['q']<best['q']:best=extra
    result={'selection':args.selection,'fold':args.fold,'width_GeV':args.width,
            'best':best,'extra_global_start':extra,'mass':[],'strength':[]}
    path=out/f'profiles_{tag}.json'
    mass_values=np.unique(np.r_[115,116,117,np.arange(118.,132.001,.25),133,134,135,125+best['shape'][0]])
    strength_values=np.unique(np.r_[np.arange(0.,3.201,.1),3.5,4.,best['x'][0]])
    for kind,values,target in [('mass',mass_values,125+best['shape'][0]),('strength',strength_values,best['x'][0])]:
        values=sorted(values,key=lambda x:abs(x-target))
        previous=best['shape']
        for i,value in enumerate(values):
            kwargs={'mass':float(value)} if kind=='mass' else {'mu':float(value)}
            s=fit.optimize(**kwargs,seed=421+i,iterations=args.iterations,popsize=6,starts=[best['shape'],previous])
            previous=s['shape']
            result[kind].append({'value':float(value),**s})
            if s['q']<best['q']:
                best=s;result['best']=best
            path.write_text(json.dumps(result,indent=2)+'\n')
            print(tag,kind,i+1,len(values),value,s['q']-best['q'],flush=True)
    result['elapsed_histogram_calls']=t.calls
    result['scope']='Sampled profiles, direct unsmoothed histograms, five constrained nuisance pulls. Linear interpolation locates endpoints between sampled values.'
    for key in ['mass','strength']:result[key].sort(key=lambda x:x['value'])
    path.write_text(json.dumps(result,indent=2)+'\n')
    print('SAVED',path,flush=True)
