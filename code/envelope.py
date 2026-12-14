"""Inner/outer support iteration for two continuous-response polynomial families.

Inner control sets are evaluated at parameter points. Lower support
certificates use de Casteljau subdivision of the scalar projections.
A final re-evaluation with the direct solver gives the upper bound for
the linear tests on the original families.
"""
import numpy as np
from functools import lru_cache
from heapq import heappush,heappop
from itertools import product
from scipy.optimize import minimize
from decision import *


@lru_cache(4)
def halves(n):
    t,inv=basis(n)
    return [inv@bern((t+k)*.5,n) for k in (-1.,1.)]


def projected_min(coeff,tol=1.e-7,limit=3000):
    """Lower bound on the continuous minimum of a real scalar polynomial.
    Track a feasible minimizer candidate as well as the coefficient bound.
    Boxes excluded at tolerance are accounted for in the returned lower bound.
    """
    n=len(coeff)-1
    size=coeff.ndim
    best=np.inf
    z=np.zeros(size)
    it=0
    heap=[]
    def add(b,lo,hi):
        nonlocal it,best,z
        it+=1
        if b.min()>=best: return
        # Derivative coefficients with one sign permit fixing that axis.
        for i in range(size):
            if b.shape[i]==1:continue
            d=np.diff(b,axis=i)
            if d.min()>=0.:
                b=b.take([0],axis=i)
                hi[i]=lo[i]
            elif d.max()<=0.:
                b=b.take([-1],axis=i)
                lo[i]=hi[i]
        corner=b[tuple([slice(None,None,n)]*size)]
        test=float(corner.min())
        if test<best:
            best=test
            j=np.array(np.unravel_index(corner.argmin(),corner.shape))
            z=lo+j*(hi-lo)
        lower=float(b.min())
        if lower<best:
            heappush(heap,(lower,it,b,lo,hi))
    add(coeff.copy(),-np.ones(size),np.ones(size))
    while heap and best-heap[0][0]>tol and it<limit:
        lower,idx,b,lo,hi=heappop(heap)
        activity=[np.max(abs(np.diff(b,2,axis=i))) if b.shape[i]>1 else -1 for i in range(size)]
        i=int(np.argmax(activity))
        if activity[i]<0: raise ArithmeticError("unresolved constant")
        mid=(lo[i]+hi[i])/2
        for j,H in enumerate(halves(n)):
            c=np.moveaxis(np.tensordot(H,b,axes=(1,i)),0,i)
            left,right=lo.copy(),hi.copy()
            if j==0:right[i]=mid
            else:left[i]=mid
            add(c,left,right)
    return min(best,heap[0][0] if heap else best),best,z,it


def separation(pr,tol=1.e-6,steps=35):
    """Maximise the linear margin; a feasible contrast is sufficient.
    Returns a fit, weights and explicit finite physical inner-mixture points.
    """
    nodes,_=basis(pr.plan.order)
    # Recovered samples; at full range these are the original Lobatto nodes.
    mats=[bern(nodes,pr.plan.order)]*pr.dim
    zs=np.array(list(product(nodes,repeat=pr.dim)))
    sets=[transform(c,mats).reshape(-1,len(pr.v)) for c in pr.C]
    xx=[zs.copy(),zs.copy()]
    for step in range(steps):
        u,a,b,lower,d,it,keys,w=hull_gap(*sets,pr.v,pr.q,tol=1.e-10)
        s0,bb0,z0,i0=projected_min(-(pr.C[0]@u))
        s1,bb1,z1,i1=projected_min(pr.C[1]@u)
        margin=s0+s1-pr.q*abs(pr.v@u)
        if d-margin<=tol or d<1.e-8:break
        for j,z in enumerate([z0,z1]):
            xx[j]=np.vstack((xx[j],z))
            sets[j]=np.vstack((sets[j],evaluate(pr.C[j],z)))
    # Replace inner surrogate points by *direct* physical evaluations.
    vec=np.zeros_like(pr.v)
    mix=[]
    for weight,(i,j,sgn) in zip(w,keys):
        y0=pr.no_gain(0,xx[0][i])
        y1=pr.no_gain(1,xx[1][j])
        vec+=weight*(y1-y0-sgn*pr.q*pr.v)
        mix.append((weight,xx[0][i],xx[1][j],sgn))
    u_norm=np.linalg.norm(u)
    assert abs(u_norm-1.)<1.e-9 and w.min()>=0. and abs(w.sum()-1)<1.e-9
    assert margin<=d+1.e-6
    endpoints=(np.log1p(-pr.plan.gain),np.log1p(pr.plan.gain))
    hi0=-s0+max(b*(u@pr.v) for b in endpoints)
    lo1=s1+min(b*(u@pr.v) for b in endpoints)
    return dict(margin=margin,inner_gap=d,direct_inner_norm=np.linalg.norm(vec),
                sup0_bound=hi0,inf1_bound=lo1,threshold=hi0+Z,active=len(keys),
                support_boxes=i0+i1,steps=step+1),u,mix


if __name__=="__main__":
    import time
    for h in [.5,1.,1.5,2.,2.5,3.]:
        pr=Problem(field_spec(),h,Design())
        t=time.perf_counter()
        sol,u,mix=separation(pr)
        print(h,sol,round(time.perf_counter()-t,3),flush=True)
