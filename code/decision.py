"""Testing fixed-interface versus moving-interface TEM responses.

The outward hull is exact for the specified tensor polynomial. A direct
forward pair is a necessary bound regardless of interpolation accuracy.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import math
import numpy as np
from scipy.special import ndtri,ndtr
from scipy.optimize import least_squares
from forward import Square,DATA,GATES,table

ALPHA=.05
Z=ndtri(1-ALPHA)
KAPPA=Z+ndtri(.8)
UMED=np.median(np.loadtxt(DATA/'output_uncertainty.csv',skiprows=1),axis=1)
RHO=(25.,100.,5.)
H=(5.,60.)
FIELD_RHO=(10.23,176.45,21.62,6.91)
FIELD_DEPTH=(4.,20.,60.)
MAX_CHANGE=.10
MAX_US=.10


@dataclass(frozen=True)
class Spec:
    rho: tuple=RHO
    depth: tuple=H
    wave: str="full"
    fraction: float=0.
    offset: float=14.5
    phase_us: float=0.
    # fraction is the synthetic boxcar width as a fraction of nominal t.


@dataclass(frozen=True)
class Design:
    # half-ranges of relative conductivity change, timing shift (us) and gain
    change: float=.10
    time: float=.10
    gain: float=.005
    # gate interval [first,stop) zero based, relative error scale and AR(1)
    first: int=0
    stop: int=20
    scale: float=1.
    ar: float=0.
    # SD of an independent observation of the differential log gain
    reference: float=np.inf
    order: int=4


def power(d):
    return float(ndtr(max(0.,d)-Z))


def whitening(plan):
    inds=np.arange(plan.first,plan.stop)
    sd=np.sqrt(2)*UMED[inds]*plan.scale
    cov=np.outer(sd,sd)*plan.ar**abs(inds[:,None]-inds[None,:])
    W=np.linalg.inv(np.linalg.cholesky(cov))
    v=W@np.ones(len(inds))
    if np.isfinite(plan.reference):
        assert plan.reference>0
        W=np.vstack((W,np.zeros(len(inds))))
        v=np.r_[v,1./plan.reference]
    return inds,W,v


def width(g):
    return np.log1p(g)-np.log1p(-g)


def field_spec():
    return Spec(rho=FIELD_RHO,depth=FIELD_DEPTH)


def thickness(spec,up):
    return np.diff(np.r_[0.,spec.depth[:-1],spec.depth[-1]-up])


def pair_gap(r,v,g):
    """Analytically minimise over the difference in two allowed log gains."""
    w=width(g)
    q=np.clip(r@v/(v@v),-w,w)
    return float(np.linalg.norm(r-q*v)),float(q)


def critical_gain(r,v,target=KAPPA):
    """Supremal relative half-range for one response pair, not a sufficient bound.
    Return -1 if impossible even at zero, +1 if this pair never rules it out.
    """
    n=np.linalg.norm(v)
    proj=(r@v)/n
    perp=np.linalg.norm(r-(proj/n)*v)
    if perp>=target:return 1.
    req=abs(proj)-np.sqrt(target**2-perp**2)
    if req<0:return -1.
    return float(np.tanh(req/(2*n)))


@lru_cache(12)
def engine(spec):
    return Square(offset=spec.offset,hmin=min(4.,spec.depth[0]))


def predict(spec,up,c,tau,solver=None):
    q=engine(spec) if solver is None else solver
    f=q.predict(np.array(spec.rho)/(1.+np.asarray(c)),thickness(spec,up),
                spec.phase_us+tau,spec.wave,spec.fraction)
    if np.min(f)<=0: raise ValueError("log-amplitudes require all gates positive")
    return f


@lru_cache(32)
def basis(order):
    # Column j of b gives the Bernstein basis element, evaluated at Lobatto nodes.
    x=-np.cos(np.arange(order+1)*np.pi/order)
    a=(1.+x)/2
    b=np.array([math.comb(order,j)*a**j*(1-a)**(order-j) for j in range(order+1)]).T
    return x,np.linalg.inv(b)


def transform(tensor,left):
    # Apply one matrix per axis, leaving the final data axis intact.
    h=tensor
    for i,L in enumerate(left):
        h=np.moveaxis(np.tensordot(L,h,axes=(1,i)),0,i)
    return h


def bern(x,order):
    a=.5*(1+np.asarray(x))
    return np.stack([math.comb(order,j)*a**j*(1-a)**(order-j)
                     for j in range(order+1)],axis=-1)


@lru_cache(24)
def controls(spec,up,order):
    """Bernstein coefficients of the tensor interpolant of log response.
    The stored control box spans +/-10% and +/-0.1 microsecond.
    """
    s=engine(spec)
    nodes,B=basis(order)
    timing=np.array([s.matrix(spec.phase_us+MAX_US*k,spec.wave,spec.fraction)
                     for k in nodes])
    n=len(spec.rho)
    h=thickness(spec,up)
    gre=np.stack([s.green(np.array(spec.rho)/(1+MAX_CHANGE*np.array(c)),
                                  h) for c in product(nodes,repeat=n)])
    data=(gre@timing.reshape(-1,len(s.knots)).T).reshape((order+1,)*(n+1)+(-1,))
    if data.min()<=0: raise ValueError("invalid node")
    logdata=np.log(data)
    return transform(logdata,[B]*(n+1))


def restrict(coeff,ranges,order):
    nodes,B=basis(order)
    return transform(coeff,[B@bern(a*nodes,order) for a in ranges])


def evaluate(coeff,z,jac=False):
    """Tensor Bernstein surface and Jacobian for variables in [-1,1]."""
    n=len(coeff)-1
    b=bern(z,n)
    if not jac:
        for vec in b:
            coeff=np.tensordot(vec,coeff,axes=1)
        return coeff
    lo=bern(z,n-1)
    db=(n/2.)*(np.pad(lo,((0,0),(1,0)))-np.pad(lo,((0,0),(0,1))))
    t=coeff[None,...]
    for a,v in zip(b,db):
        new=np.tensordot(t,a,axes=(1,0))
        part=np.tensordot(v,t[0],axes=1)
        t=np.concatenate((new,part[None,...]))
    return t[0],t[1:].T


def hull_gap(c0,c1,v,halfwidth,tol=1e-10,maxiter=600):
    """Wolfe active-set search for a separating direction. The subsequent
    explicit support calculation certifies its margin even if stopped early.
    The upper hull gap is the norm of a feasible convex combination.
    """
    def oracle(u):
        i=np.argmax(c0@u)
        j=np.argmin(c1@u)
        sign=1 if v@u>=0 else -1
        return (int(i),int(j),sign), c1[j]-c0[i]-sign*halfwidth*v
    x=c1.mean(axis=0)-c0.mean(axis=0)
    lab,pt=oracle(x)
    keys=[lab]
    Y=np.array([pt])
    w=np.ones(1)
    for it in range(maxiter):
        x=w@Y
        norm=np.linalg.norm(x)
        if norm<1.e-10:break
        lab,pt=oracle(x)
        if norm-x@pt/norm <tol or lab in keys:break
        keys.append(lab)
        Y=np.vstack((Y,pt))
        w=np.r_[w,0.]
        for _ in range(len(w)+3):
            coeff=np.linalg.lstsq((Y[1:]-Y[0]).T,-Y[0],rcond=1.e-13)[0]
            best=np.r_[1-coeff.sum(),coeff]
            bad=best< -1e-13
            if not np.any(bad):
                w=np.maximum(best,0.)
                w/=w.sum()
                break
            t=np.min(w[bad]/(w[bad]-best[bad]))
            w=w+t*(best-w)
            keep=w>1.e-13
            keys=[key for key,k in zip(keys,keep) if k]
            Y=Y[keep]
            w=w[keep]/w[keep].sum()
    x=w@Y
    norm=float(np.linalg.norm(x))
    if norm<1.e-10:
        u=(c1.mean(axis=0)-c0.mean(axis=0))
        u=u/np.linalg.norm(u)
    else:u=x/norm
    a=float(np.max(c0@u))
    b=float(np.min(c1@u))
    lower=b-a-halfwidth*abs(v@u)
    assert lower<=norm+1.e-6
    return u,a,b,lower,norm,it+1,keys,w


class Problem:
    def __init__(self,spec,up,plan):
        self.spec,self.up,self.plan=spec,up,plan
        self.inds,self.W,self.v=whitening(plan)
        self.q=width(plan.gain)
        a,b=plan.change/MAX_CHANGE,plan.time/MAX_US
        assert 0<=a<=1 and 0<=b<=1
        self.dim=len(spec.rho)+1
        self.ranges=np.array([a]*(self.dim-1)+[b])
        self.base=np.log(predict(spec,0.,np.zeros(self.dim-1),0.))
        self.C=[]
        for d in [0.,up]:
            data=controls(spec,d,plan.order)
            x=restrict(data,self.ranges,plan.order) if min(a,b)<1 else data
            self.C.append(np.ascontiguousarray((x[...,self.inds]-self.base[self.inds])@self.W.T))

    def no_gain(self,side,z,engine=None):
        p=self.plan
        y=predict(self.spec,self.up*side,z[:-1]*p.change,z[-1]*p.time,engine)
        return self.W@(np.log(y[self.inds])-self.base[self.inds])

    def nearest(self,starts=6):
        v=self.v
        q=self.q
        c0,c1=self.C
        n=self.dim
        def value(x):
            return evaluate(c1,x[n:-1])-evaluate(c0,x[:n])-q*x[-1]*v
        def fun(x):
            m0,J0=evaluate(c0,x[:n],True)
            m1,J1=evaluate(c1,x[n:-1],True)
            return np.column_stack((-J0,J1,-q*v))
        rng=np.random.default_rng(312011)
        pair=None
        for init in [np.zeros(2*n+1),*rng.uniform(-.9,.9,size=(starts-1,2*n+1))]:
            res=least_squares(value,init,jac=fun,
                              bounds=(-1,1),gtol=1.e-9,ftol=1.e-10,max_nfev=120)
            if pair is None or res.cost<pair.cost:pair=res
        x=pair.x
        r=self.no_gain(1,x[n:-1])-self.no_gain(0,x[:n])
        d,db=pair_gap(r,v,self.plan.gain)
        return d,db,x[:n],x[n:-1],r,float(np.linalg.norm(pair.fun))
    
    def solve(self,starts=6):
        c0,c1=[a.reshape(-1,len(self.v)) for a in self.C]
        u,a,b,margin,conv,it,keys,w=hull_gap(c0,c1,self.v,self.q)
        upper,q,x0,x1,r,dpoly=self.nearest(starts)
        raw=self.no_gain(1,np.zeros(self.dim))
        d0=float(np.linalg.norm(raw))
        naive=raw/d0
        # Use the gain pair centred within the allowed log interval.
        centre=np.log1p(-self.plan.gain**2)/2.
        null=self.no_gain(0,x0)+(centre+q/2.)*self.v
        result=dict(shift=self.up,nominal_d=d0,nominal_power=power(d0),
                    hull_margin=margin,hull_gap=conv,iterations=it,active=len(keys),
                    polynomial_power_lower=power(margin),pair_d=upper,
                    pair_power_upper=power(upper),surrogate_pair=dpoly,
                    critical_g=critical_gain(r,self.v),b0=centre+q/2,b1=centre-q/2,
                    false_alarm_naive=ndtr(naive@null-Z))
        assert max(0.,margin)<=dpoly+1.e-5
        for j,xx in enumerate([x0,x1]):
            for i,c in enumerate(xx[:-1]):result[f"c{j}_{i+1}"]=c*self.plan.change
            result[f"tau{j}_us"]=xx[-1]*self.plan.time
        return result,u,a,b


if __name__=='__main__':
    for h in (.5,1.,1.5,2.):
        for g in [0.,.002,.005,.01,.02]:
            pr=Problem(Spec(),h,Design(gain=g))
            a,u,aa,bb=pr.solve(4)
            print(h,g,np.round([a[k] for k in ('nominal_d','pair_d','surrogate_pair','hull_margin',
                                'hull_gap','pair_power_upper','polynomial_power_lower',
                                'false_alarm_naive')],4),a['iterations'],flush=True)
