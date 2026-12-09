"""Check portable data against saved fits, independent histograms, and gradients.

This performs no optimization and does not need the public raw CSVs or pickles.
"""
from pathlib import Path
import json
import numpy as np
from likelihood import Templates,objective_and_gradient,rates
from run_fits import data_hist

ROOT=Path(__file__).resolve().parent.parent
def independent_hist(t,shape):
    dm,ze,zm=shape;se,sm=1+.004*ze,1+.004*zm
    m2=se**2*t.A+se*sm*t.B+sm**2*t.C
    mass=np.sqrt(np.maximum(m2,0))+np.where(t.g<6,dm,0.)
    result=np.zeros((4,6,t.nb));edges=80+np.arange(t.nb+1)*t.width
    for group in range(24):
        k=(t.g==group)&(m2>0)&(mass>=80)&(mass<250)
        result[group//6,group%6]=np.histogram(mass[k],edges,weights=t.w[k])[0]
    return result
def main():
    data=ROOT/'combined_results';checks=[]
    for name in ['B','M18','N','Q','Tree03','Tree05']:
        t=Templates.from_cache(data/'mc_fit_inputs.npz',name,'test',2)
        n=data_hist(data/'data_fit_inputs.npz',name,2)
        best=json.loads((data/f'profiles_test_2GeV_{name}.json').read_text())['best']
        h=t(best['shape']);q,gradient=objective_and_gradient(best['x'],h,n)
        q+=best['shape'][1]**2+best['shape'][2]**2
        assert abs(q-best['q'])<1e-8,(name,q,best['q'])
        independent=independent_hist(t,[-1.2,.7,-.4])
        diff=float(np.max(np.abs(t([-1.2,.7,-.4])-independent)))
        assert np.allclose(t([-1.2,.7,-.4]),independent,rtol=1e-10,atol=1e-10)
        # An interior normalization point gives a meaningful independent gradient check.
        x=np.array([1.2,1.1,.2,-.1,.3]);step=1e-5
        nominal=t([0,0,0]);asimov=rates(nominal,[1,1,0,0,0])
        analytic=objective_and_gradient(x,nominal,asimov)[1];numeric=[]
        for i in range(5):
            plus=x.copy();minus=x.copy();plus[i]+=step;minus[i]-=step
            numeric.append((objective_and_gradient(plus,nominal,asimov)[0]-objective_and_gradient(minus,nominal,asimov)[0])/(2*step))
        gd=float(np.max(np.abs(analytic-numeric)));assert gd<1e-5,(name,gd)
        checks.append({'selection':name,'data_entries':int(n.sum()),'saved_objective_abs_difference':abs(q-best['q']),
            'independent_histogram_max_abs_difference':diff,'gradient_max_abs_difference':gd})
    result={'passed':True,'checks':checks,'scope':'Saved-parameter evaluation and numerical implementation checks, not proof of global minima or model adequacy.'}
    (data/'portable_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
