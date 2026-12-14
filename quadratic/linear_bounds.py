"""Exact bounds for half-space tests in the frozen TEM polynomial experiment.

Run as python linear_bounds.py [research_root]. Dependencies are Python
3.10+ and NumPy. Inputs are model.npz, witness.json, mixtures.csv and
contrasts.csv. All model floats are exact binary64 data. CSV decimals are
exact rationals. No external numerical solver or library CDF is used.
"""
from fractions import Fraction as F
from functools import reduce
from math import comb, isqrt, lcm
from pathlib import Path
from hashlib import sha256
import csv, json, sys
import numpy as np

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else (
    Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name=='quadratic'
    else Path(__file__).resolve().parents[2]/'research')
DIR=ROOT/'quadratic'
with np.load(DIR/'model.npz',allow_pickle=False) as m:
    C=m['C']
    v=m['v']
doc=json.loads((DIR/'witness.json').read_text())
def check(val):
    if not val:
        raise ArithmeticError('A certificate condition failed')
check(C.shape==(2,5,5,5,5,5,20) and v.shape==(20,))
digest=sha256(np.r_[C.ravel(),v].astype('<f8').tobytes()).hexdigest()
check(digest==doc['model_sha256'])

def integers(xs):
    """Exact integer representation with one positive denominator."""
    q=lcm(*(v.denominator for v in xs))
    return np.array([v.numerator*(q//v.denominator) for v in xs],dtype=object),q
allX,Q=integers([F(float(x)) for x in np.r_[C.ravel(),v]])
X=allX[:-20].reshape(2,-1,20)
V=allX[-20:]
def rows(name):
    with (DIR/'linear_inputs'/name).open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if r['scenario']=='main'
                and F(r['shift'])==2 and F(r['gain'])==F(1,200)]

def log_bounds(sign):
    t=F(sign,200)
    series=sum((-1)**(j+1)*t**j/j for j in range(1,16))
    error=abs(t)**16/(16*(1-abs(t)))
    return series-error,series+error
L,H=log_bounds(-1),log_bounds(1)
check(L[0]<L[1]<0<H[0]<H[1])

def evaluate(side,z):
    """Input normalized to [-1,1]^5. Return rational no-gain mean."""
    weights=[]
    q=1
    check(len(z)==5 and all(-1<=t<=1 for t in z))
    for t in z:
        a=(1+t)/2
        n,d=a.numerator,a.denominator
        weights.append(np.array([comb(4,j)*n**j*(d-n)**(4-j)
                                 for j in range(5)],dtype=object))
        q*=d**4
    w=reduce(np.multiply.outer,weights).ravel()
    check(sum(w)==q and min(w)>=0)
    return [F(t,q*Q) for t in w@X[side]]

def upper():
    """Mixture pair with feasible gains strictly inside the log interval."""
    mix=rows('mixtures.csv')
    check(len(mix)==5)
    total=sum(F(r['weight']) for r in mix)
    check(total>0)
    vec=[F(0)]*20
    for r in mix:
        wt=F(r['weight'])/total
        s=int(r['gain_sign'])
        check(wt>=0 and s in (-1,1))
        def point(i):
            z=[F(r[f'c{i}_{j}'])*10 for j in range(1,5)]+[F(r[f'tau{i}_us'])*10]
            return evaluate(i,z)
        # sign +1 uses upper interior null and lower interior alternative.
        gap=s*(H[0]-L[1])
        vec=[p+wt*(b-a-gap*F(int(v),Q)) for p,a,b,v in
             zip(vec,point(0),point(1),V)]
    squared=sum(x*x for x in vec)
    scale=10**13
    return F(isqrt(squared.numerator*scale**2//squared.denominator)+1,scale)

def subdivide(data,q,bound):
    """Prove signed unnormalized support <= bound on every cell."""
    scale=2**43
    limit=(bound*scale).__floor__()
    vals=[-((-x*scale)//q) for x in data]
    check(max(map(abs,vals))<2**60)
    todo=[np.asarray(vals,dtype=np.int64).reshape((5,)*5)]
    leaves=0
    while todo:
        h=todo.pop()
        top=int(h.max())
        if top<=limit:
            leaves+=1
            continue
        idx=np.unravel_index(h.argmax(),h.shape)
        def curvature(k):
            a,b=list(idx),list(idx)
            a[k]-=1
            b[k]+=1
            return 2*top-int(h[tuple(a)])-int(h[tuple(b)])
        axes=[k for k,j in enumerate(idx) if 0<j<4]
        check(axes and leaves+len(todo)<5000)
        k=max(axes,key=curvature)
        t=np.moveaxis(h,k,0)
        left,right=[t[0]],[t[-1]]
        for _ in range(4):
            t=(t[:-1]+t[1:]+1)//2
            left.append(t[0])
            right.append(t[-1])
        for side in (left,right[::-1]):
            todo.append(np.stack(side,axis=k))
    return leaves

def lower():
    """Exhibit one fixed direction from the independent linear solver."""
    contrasts=sorted(rows('contrasts.csv'),key=lambda r:int(r['gate']))
    check([int(r['gate']) for r in contrasts]==list(range(1,21)))
    u,den=integers([F(r['contrast']) for r in contrasts])
    norm2=F(int(u@u),den*den)
    norm_upper=F('1.000000000001')
    check(0<norm2<=norm_upper**2)
    bounds=[F('1.15871552'),F('-2.85404860')]
    leaves=[]
    for i in (0,1):
        direction=(1-2*i)*u
        g=int(V@direction)
        b=H[1] if g>=0 else L[0]
        vals=[int(a)*b.denominator+g*b.numerator for a in X[i]@direction]
        leaves.append(subdivide(vals,Q*den*b.denominator,bounds[i]))
    margin=-sum(bounds)/norm_upper
    return margin,leaves,bounds,norm_upper

def normal(x):
    """Enclose Phi(x) via positive series, using only rational numbers.

    pi/4 = atan(1/2)+atan(1/3).  For x>=0, Phi(x)-1/2 equals
    phi(x) * (x + x^3/3 + x^5/(3*5) + ...), by differentiation.
    """
    check(0<x<=2)
    def atan(t):
        a=sum((-1)**j*t**(2*j+1)/(2*j+1) for j in range(36))
        return a,a+t**73/73
    pi0,pi1=[4*(a+b) for a,b in zip(atan(F(1,2)),atan(F(1,3)))]
    d0,d1=F('.39894228040143267'),F('.39894228040143269')
    check(2*pi1*d0*d0<1<2*pi0*d1*d1)
    t=x*x/2
    e=y=F(1)
    f=a=x
    for j in range(1,32):
        y*=t/j
        e+=y
        a*=x*x/(2*j+1)
        f+=a
    # Subsequent ratios <= 1/16, so either remaining positive tail
    # is less than the last included term.
    return F(1,2)+d0*f/(e+y),F(1,2)+d1*(f+a)/e

def decimal_up(x,places=12):
    n=(x*10**places).__ceil__()
    return f'{n//10**places}.{n%10**places:0{places}d}'
def decimal_down(x,places=12):
    n=(x*10**places).__floor__()
    return f'{n//10**places}.{n%10**places:0{places}d}'
if __name__=='__main__':
    z0,z1=F('1.64485362695147'),F('1.64485362695148')
    check(normal(z0)[1]<F(95,100)<normal(z1)[0])
    hi=upper()
    lo,leaves,bounds,norm_upper=lower()
    check(z1<lo<=hi)
    threshold=decimal_up(bounds[0]+norm_upper*z1)
    power_argument=(-bounds[1]-F(threshold))/norm_upper
    check(0<power_argument<=lo-z1)
    print(json.dumps(dict(model_sha256=digest,
        linear_margin_lower=decimal_down(lo),linear_margin_upper=decimal_up(hi,13),
        linear_power_lower=decimal_down(normal(power_argument)[0]),
        linear_power_upper=decimal_up(normal(hi-z0)[1]),
        threshold_unscaled=threshold,
        leaf_counts=leaves,mixture_count=5),indent=2))
