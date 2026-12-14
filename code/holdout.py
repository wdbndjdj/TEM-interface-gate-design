"""An independent interpolation-error experiment. It is not a supremum bound.
Fresh PCG64 draws over [-1,1]^5, no time-series dating or noise draws.
"""
import json
import numpy as np
from pathlib import Path
from scipy.special import ndtr,betaincinv
from itertools import product
from time import perf_counter
from forward import ROOT,OUT,table
from decision import field_spec,predict,Design,whitening,evaluate,engine

N=8192
SEED=191337
DELTA=.0015
A=1.651


def constants():
    folder=ROOT/'quadratic'
    par=json.loads((folder/'witness.json').read_text(encoding='utf-8'))
    U=np.array(par['seed_rows'])
    for i in range(4):
        for j in range(i):
            U[i]-=U[j]*(U[j]@U[i])
        U[i]/=np.linalg.norm(U[i])
    assert np.max(abs(U@U.T-np.eye(4)))<1.e-10
    f=np.load(folder/'model.npz')
    return f['C'],f['v'],U,par


def main():
    start=perf_counter()
    g=np.random.Generator(np.random.PCG64(SEED))
    C,v,U,par=constants()
    sp=field_spec()
    inds,W,d=whitening(Design())
    assert np.array_equal(v,d)
    ref=np.log(predict(sp,0.,np.zeros(4),0.))[inds]
    rows=[]
    summary=[]
    for i in (0,1):
        design=g.uniform(-1,1,size=(N,5))
        stress=np.array(list(product((-1.,1.),repeat=5)))
        for kind,xx in [('random',design),('corner',stress)]:
            full=[];projected=[]
            for j,z in enumerate(xx):
                y=predict(sp,2.*i,.10*z[:4],.10*z[4])
                error=W@(np.log(y[inds])-ref)-evaluate(C[i],z)
                a=np.linalg.norm(error)
                b=np.linalg.norm(U@error)
                full.append(a)
                projected.append(b)
                rows.append(dict(side=i,kind=kind,index=j,u1=z[0],u2=z[1],u3=z[2],u4=z[3],
                                 u5=z[4],euclidean=a,projected=b))
                if j%1024==0: print(i,kind,j,max(full),max(projected),round(perf_counter()-start),flush=True)
            assert np.isfinite(full).all() and np.isfinite(projected).all()
            failures=sum(x>DELTA for x in projected)
            assert sum(x>DELTA for x in full)==failures==0
            limit=betaincinv(failures+1,len(xx)-failures,.975) if kind=='random' and failures<len(xx) else None
            summary.append(dict(side=i,kind=kind,n=len(xx),full_max=max(full),
                    projected_max=max(projected),projected_median=np.median(projected),
                    failures=failures,delta=DELTA,upper_mass=limit))
    table('holdout.csv',rows)
    table('holdout_summary.csv',summary)
    p0,p1=[r['upper_mass'] for r in summary if r['kind']=='random']
    print("Fixed threshold",A+1e-5,"integrated size upper",p0+(1-p0)*ndtr(-A+DELTA),
        "integrated power lower",(1-p1)*ndtr(2.49695-A-2e-5-DELTA),flush=True)


if __name__=="__main__":
    main()
