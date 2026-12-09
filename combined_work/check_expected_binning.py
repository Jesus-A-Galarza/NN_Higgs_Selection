"""Check nominal expected sensitivity against template granularity."""
from pathlib import Path
import json,time
import numpy as np
from likelihood import Templates,Fit,rates
ROOT=Path(__file__).resolve().parent.parent
out=ROOT/'combined_results'

if __name__=='__main__':
    rows=[]
    for fold in ['all','test']:
        for width in [1.,2.,5.]:
            for name in ['B','M18','Tree03','Tree05','N','Q']:
                source=out/f'fit_{fold}_{width:g}GeV_{name}.json'
                t=Templates.from_cache(out/'mc_fit_inputs.npz',name,fold,width)
                nominal=t([0,0,0]);n=rates(nominal,[1,1,0,0,0]);fit=Fit(t,n)
                if source.exists():
                    saved=json.loads(source.read_text());best=saved['Asimov_background_only']
                else:
                    solutions=[fit.optimize(mu=0.,seed=seed,iterations=65,popsize=8) for seed in [42,142]]
                    best=min(solutions,key=lambda s:s['q'])
                row={'selection':name,'fold':fold,'bin_width_GeV':width,'Asimov_q0':best['q'],
                     'Asimov_Z':float(np.sqrt(max(0,best['q']))),'null_scale_pulls':best['shape'][1:],
                     'nominal_signal_only_bins':int(((nominal[0]>0)&(nominal[1:].sum(axis=0)==0)).sum())}
                rows.append(row);print(row,flush=True)
                (out/'expected_binning.json').write_text(json.dumps(rows,indent=2)+'\n')
