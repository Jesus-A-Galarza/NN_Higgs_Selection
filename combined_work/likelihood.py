"""Six-category direct-template likelihood recorded on notebook pp.22-24.

The historical source for the latest implementation was not attached. This
implementation follows its written equations and keeps its approximation scope.
"""
from pathlib import Path
from collections import OrderedDict
import ctypes,subprocess,time,shutil,os
import numpy as np
from scipy.optimize import minimize,differential_evolution
from scipy.special import xlogy

ROOT=Path(__file__).resolve().parent.parent
CATS=['2011_4e','2011_2e2mu','2011_4mu','2012_4e','2012_2e2mu','2012_4mu']
PROCS=['higgs','zz','dy','ttbar']
E_E=np.array([.100,.043,0.,.100,.043,0.])[:,None]
E_M=np.array([0.,.021,.043,0.,.021,.043])[:,None]

def category(frame):
    names=frame.year.astype(str)+'_'+frame.channel
    return names.map({c:i for i,c in enumerate(CATS)}).to_numpy(np.int32)

def fourdot(x,y):return x[:,0]*y[:,0]-np.sum(x[:,1:]*y[:,1:],axis=1)

def load_kernel():
    if os.name=='nt' or os.environ.get('COMBINED_NUMPY_ONLY') or not shutil.which('gcc'):
        return None
    src=Path(__file__).with_name('histogram.c');lib=src.with_suffix('.so')
    if not lib.exists() or lib.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(['gcc','-O3','-shared','-fPIC',str(src),'-lm','-o',str(lib)],check=True)
    library=ctypes.CDLL(str(lib))
    arr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    ints=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    library.histogram.argtypes=[ctypes.c_long,arr,arr,arr,arr,ints,
        ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int,arr]
    return library

class Templates:
    @classmethod
    def from_cache(cls,path,selection,fold='all',width=1.):
        self=cls.__new__(cls)
        self.library=load_kernel()
        f=np.load(path,allow_pickle=False);keep=f['selection_'+selection].copy()
        if fold=='test':keep &= f['test']
        elif fold!='all':raise ValueError(fold)
        for key in ['A','B','C']:setattr(self,key,np.ascontiguousarray(f[key][keep],dtype=float))
        self.w=np.ascontiguousarray(f['weight'][keep]*(5. if fold=='test' else 1.))
        self.g=np.ascontiguousarray(f['group'][keep],dtype=np.int32)
        self.low=80.;self.high=250.;self.width=width;self.nb=int(round(170/width))
        self.cache=OrderedDict();self.calls=0
        return self

    def __init__(self,frame,mask,low=80.,high=250.,width=1.):
        self.library=load_kernel()
        # Broad guard range is exact for all bounded scale and mass searches.
        sel=frame.loc[mask&frame.m4l.gt(60).to_numpy()&frame.m4l.lt(290).to_numpy()]
        pe=sel[[f'Pe_{x}' for x in ['E','px','py','pz']]].to_numpy(float)
        pm=sel[[f'Pmu_{x}' for x in ['E','px','py','pz']]].to_numpy(float)
        self.A=np.ascontiguousarray(fourdot(pe,pe));self.B=np.ascontiguousarray(2*fourdot(pe,pm));self.C=np.ascontiguousarray(fourdot(pm,pm))
        self.w=np.ascontiguousarray(sel.weight.to_numpy(float))
        p=sel.process.map({p:i for i,p in enumerate(PROCS)}).to_numpy(np.int32)
        self.g=np.ascontiguousarray(6*p+category(sel))
        self.low=low;self.high=high;self.width=width;self.nb=int(round((high-low)/width))
        self.cache=OrderedDict();self.calls=0

    def __call__(self,shape):
        dm,ze,zm=(float(x) for x in shape)
        key=(dm,ze,zm)
        if key in self.cache:return self.cache[key]
        if abs(ze)>8.001 or abs(zm)>8.001 or abs(dm)>10.001:raise ValueError('Template guard range exceeded.')
        out=np.zeros((4,6,self.nb),float)
        if self.library is not None:
            self.library.histogram(len(self.w),self.A,self.B,self.C,self.w,self.g,dm,ze,zm,self.low,self.width,self.nb,out)
        else:
            se,sm=1+.004*ze,1+.004*zm
            m2=se*se*self.A+se*sm*self.B+sm*sm*self.C
            mass=np.sqrt(np.maximum(m2,0))+np.where(self.g<6,dm,0.)
            index=np.floor((mass-self.low)/self.width).astype(int)
            valid=(m2>0)&(index>=0)&(index<self.nb)
            out=np.bincount((self.g*self.nb+index)[valid],weights=self.w[valid],
                minlength=24*self.nb).reshape(4,6,self.nb)
        self.cache[key]=out;self.calls+=1
        if len(self.cache)>2000:self.cache.popitem(last=False)
        return out

def observed(frame,mask,low=80.,high=250.,width=1.):
    f=frame.loc[mask];c=category(f);m=f.m4l.to_numpy();nb=int(round((high-low)/width))
    bin=np.floor((m-low)/width).astype(int);good=(bin>=0)&(bin<nb)
    return np.bincount(c[good]*nb+bin[good],minlength=6*nb).reshape(6,nb).astype(float)

def rates(templates,x):
    mu,beta,ue,um,zd=x
    fe=1+E_E*ue;fm=1+E_M*um;eff=fe*fm;dy=1+.2*zd
    core=mu*templates[0]+beta*(templates[1]+dy*templates[2]+templates[3])
    return eff*core

def objective_and_gradient(x,templates,n):
    mu,beta,ue,um,zd=x
    fe=1+E_E*ue;fm=1+E_M*um;eff=fe*fm;dy=1+.2*zd
    if min(mu,beta,dy)<0 or np.any(fe<=0) or np.any(fm<=0):return 1e100,np.zeros(5)
    h,zz,d,t=templates;b=zz+dy*d+t;core=mu*h+beta*b;l=eff*core
    if np.any((n>0)&(l<=0)):return 1e100,np.zeros(5)
    terms=l-n+xlogy(n,np.divide(n,l,out=np.ones_like(n),where=l>0))
    q=2*np.sum(terms)+ue*ue+um*um+zd*zd
    z=np.ones_like(l);np.subtract(z,np.divide(n,l,out=np.zeros_like(n),where=l>0),out=z)
    deriv=[eff*h,eff*b,E_E*fm*core,E_M*fe*core,eff*beta*.2*d]
    grad=np.array([2*np.sum(z*v) for v in deriv])+np.array([0,0,2*ue,2*um,2*zd])
    return float(q),grad

BOUNDS=[(0,None),(0,None),(-9.999,20),(-23.25,20),(-4.999,20)]

class Fit:
    def __init__(self,templates,n):
        self.templates=templates;self.n=n;self.best=None;self.evaluations=0

    def conditional(self,shape,mu=None,start=None):
        t=self.templates(shape)
        initial=np.array(start if start is not None else [1.,1.,0.,0.,0.],float)
        if mu is not None:initial[0]=mu
        support=t.sum(axis=0)
        if np.any((self.n>0)&(support<=0)):return 1e100,initial,False
        if mu==0 and np.any((self.n>0)&(t[1:].sum(axis=0)<=0)):return 1e100,initial,False
        if mu is None:
            result=minimize(objective_and_gradient,initial,args=(t,self.n),jac=True,method='L-BFGS-B',bounds=BOUNDS,
                options={'ftol':1e-11,'gtol':1e-7,'maxiter':120})
            x=result.x
        else:
            idx=[1,2,3,4]
            def obj(z):
                x=initial.copy();x[idx]=z;q,g=objective_and_gradient(x,t,self.n);return q,g[idx]
            result=minimize(obj,initial[idx],jac=True,method='L-BFGS-B',bounds=[BOUNDS[i] for i in idx],
                options={'ftol':1e-11,'gtol':1e-7,'maxiter':120})
            x=initial.copy();x[idx]=result.x
        q=objective_and_gradient(x,t,self.n)[0]+float(shape[1]**2+shape[2]**2)
        self.evaluations+=1
        return q,x,bool(result.success)

    def optimize(self,mu=None,mass=None,seed=42,iterations=90,popsize=10,starts=None,scale_box=6.):
        if mass is not None and not 115<=mass<=135:raise ValueError('Mass outside frozen search.')
        if mu==0:mass=125.
        bounds=[(-10.,10.),(-scale_box,scale_box),(-scale_box,scale_box)] if mass is None else [(-scale_box,scale_box)]*2
        def unpack(y):return np.asarray(y) if mass is None else np.r_[mass-125.,y]
        best={'q':1e100,'shape':np.zeros(3),'x':np.array([1.,1.,0,0,0]),'inner_converged':False}
        def objective(y):
            shape=unpack(y);q,x,ok=self.conditional(shape,mu)
            if q<best['q']:best.update(q=float(q),shape=shape.copy(),x=x.copy(),inner_converged=ok)
            return q
        nominal=np.zeros(len(bounds))
        if mass is None:nominal[0]=0
        objective(nominal)
        if starts:
            for s in starts:
                y=np.asarray(s) if mass is None else np.asarray(s)[1:]
                objective(y)
        # This objective is discontinuous in mass and scale coordinates.
        result=differential_evolution(objective,bounds,maxiter=iterations,popsize=popsize,seed=seed,
            tol=1e-7,atol=1e-5,polish=False,updating='immediate')
        starts_y=[result.x,nominal,best['shape'] if mass is None else best['shape'][1:]]
        for y in starts_y:
            minimize(objective,y,method='Powell',bounds=bounds,options={'maxiter':45,'xtol':2e-5,'ftol':1e-8})
        best['shape']=best['shape'].tolist();best['x']=best['x'].tolist()
        best['outer_converged']=bool(result.success);best['outer_message']=str(result.message)
        best['evaluations']=self.evaluations
        return best
