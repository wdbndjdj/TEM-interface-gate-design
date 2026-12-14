"""Exact-integer audit of one minimal gate rule. Adapted from exact_audit.py.
Run python -B gate_exact.py keep_1_5 (or keep_1_2 or keep_2_3_5).

Run with Python and NumPy. The integer calculation takes binary64 model/seed/A
values as exact. It enlarges the logarithmic gain interval, constructs the
Gram-Schmidt directions with integer arithmetic before normalization, and
encloses rounded projection errors analytically. All polynomial products use
arbitrary-length Python integers. Only printed summaries use floating point.
"""
from pathlib import Path
from fractions import Fraction as F
from math import gcd, isqrt, comb
from functools import reduce
import json, hashlib, sys, time
import numpy as np

if not __debug__:
    raise RuntimeError('Run this audit with assertions enabled.')
HERE=Path(__file__).resolve().parent
ROOT = HERE if (HERE/'model.npz').exists() else HERE.parents[1]/'research'/'quadratic'
src = ROOT/'gate_rules.json'
rules=json.loads(src.read_text(encoding='utf8'))
name=sys.argv[1]
expect={'keep_1_5':([2,3,4,9,18],248865),'keep_1_2':([3,4,5,9,18],248725),
        'keep_2_3_5':([1,4,9,18],248761)}
omit,D0=expect[name]
doc={**rules, **rules['rules'][name]}
assert doc['omitted']==omit
assert all(row[g-1]==0 for g in omit for row in doc['seed_rows']+[doc['origin']])
assert len(doc['seed_rows'])==4 and all(len(row)==20 for row in doc['seed_rows'])
print(name, D0/1e5, flush=True)
model = ROOT/'model.npz'
m = np.load(model)
C, v = m['C'].reshape(2,-1,20), m['v']
assert hashlib.sha256(np.r_[C.ravel(),v].astype('<f8').tobytes()).hexdigest()==doc['model_sha256']
assert C.shape == (2,3125,20) and v.shape == (20,)
assert F(doc['reference_separation'])==F(D0,100000)
assert F(doc['epsilon'])==F(1,100000)
assert [F(k) for k in doc['k']]==[F(3,2), F(3,5)]

def integerize(X):
    """Represent an entire binary64 array using its largest dyadic denominator."""
    pairs=[float(x).as_integer_ratio() for x in X.ravel()]
    den=max(b for _,b in pairs)
    return np.array([a*(den//b) for a,b in pairs],dtype=object).reshape(X.shape), den

A, R=integerize(np.asarray(doc['A']))
assert np.array_equal(A,A.T)
A2=A@A
trA2=int(A2.trace())
assert 4*trA2*10**6<9*R**2
x,Q=integerize(np.vstack([C.reshape(-1,20),v,doc['origin']]))
X=x[:-2]-x[-1]
vg=x[-2]
seeds,_=integerize(np.asarray(doc['seed_rows']))

basis=[]
for row in seeds:
    # Keep the direction of the residual, removing arbitrary positive scales.
    for e in basis:
        row=row*int(e@e)-e*int(row@e)
        row=row//reduce(gcd,row)
    assert int(row@row)>0 and all(int(row@e)==0 for e in basis)
    basis.append(row)

P=2**40
G=10**16
def exterior(sign):
    # Absolute tail of log(1+t) after 12 terms is <= |t|^13/(1-|t|).
    t=F(sign,200)
    out=sum((-1)**(k+1)*t**k/k for k in range(1,13))
    out+=sign*abs(t)**13/(1-abs(t))
    return sign*((sign*out.numerator*G+out.denominator-1)//out.denominator)
lo,hi=exterior(-1),exterior(1)
print('Gain enclosure',lo,hi,'/',G,flush=True)

def project(e):
    """Floor projected mean at lower gain and projected gain increment.

    Each error is below 2/P. The integer floor of the reciprocal square
    root contributes < 1/P by the assertion below. Final floor < 1/P.
    """
    n=int(e@e)
    s=2**(n.bit_length()//2+100)
    b=isqrt((s*s)//n)
    assert b*b*n<=s*s<(b+1)**2*n
    gv=int(vg@e)
    dot=np.r_[(X@e)*G+gv*lo, np.array([gv*(hi-lo)],dtype=object)]
    assert max(abs(dot))*P<Q*G*s
    return (dot*(P*b))//(Q*G*s)

proj=np.stack([project(e) for e in basis],axis=1)
Y=proj[:-1].reshape(2,3125,4)
inc=proj[-1]
for z in (Y,Y+inc):
    assert np.max(np.sum(z[...,1:]**2,axis=-1)) < (200*P)**2
# At all parameters: each error < 4/P, ||delta_w|| < 8/P.
# ||A||_op < .0015, ||F_i||_op <= .001514.
# ||w|| + ||w_rounded|| < 401. Budget 1e-10 covers either polynomial.
assert 4*10**10*10**6+1514*401*8*10**10<P*10**6
assert 9*401*8*10**10<P*10**6

def binom(n):
    return np.array([comb(n,j) for j in range(n+1)],dtype=object)
def tensor_binom(n):
    return reduce(np.multiply.outer,[binom(n)]*5)
weights=tensor_binom(4)
out_weights=tensor_binom(8)
def lift(y):
    """Multiply the weighted input by the degree-four weight tensor."""
    h=y.reshape((5,)*5)*weights
    M=np.array([[comb(4,j-k) if 0<=j-k<=4 else 0 for k in range(5)]
                for j in range(9)],dtype=object)
    for i in range(5):
        h=np.tensordot(M,h,axes=(1,4))
    return h

def quadratic(w,H):
    """Exact 5D weighted convolution using consecutive slices."""
    outer=(w@H)*weights.reshape(-1,1)
    inner=(w*weights.reshape(-1,1)).T.reshape((3,)+(5,)*5)
    h=np.zeros((9,)*5,dtype=object)
    for j,idx in enumerate(np.ndindex((5,)*5)):
        block=tuple(slice(k,k+5) for k in idx)
        a,b,c=outer[j]
        h[block]+=a*inner[0]+b*inner[1]+c*inner[2]
    return h

def loss(i):
    """Represent p(x,t) = p0(x) + t p1(x) + t^2 p2, then lift t."""
    sign=1-2*i
    a,b=((3,2),(3,5))[i]
    r,w=Y[i,:,0],Y[i,:,1:]
    dr,dw=inc[0],inc[1:]
    denom=b*(P*R)**2*100000
    H=100000*(-sign*b*R*A+4*a*A2)
    linear=sign*b*R**2*P*(100000*r-i*D0*P)+200000*a*trA2*P**2
    p0=quadratic(w,H)+lift(linear)
    p1=lift(100000*sign*b*R**2*P*dr+2*w@(H@dw))
    p2=(dw@H@dw)*out_weights
    nums=np.stack([2*p0,2*p0+p1,2*(p0+p1+p2)],axis=-1)
    dens=(out_weights*2*denom)[...,None]
    # Upward multiples of 2^-48. Convert to int64 once safely bounded.
    K=2**48
    enclosure=-((-nums*K)//dens)
    assert max(abs(enclosure.ravel()))*256+256<2**63
    return enclosure.astype('int64'),K

def cover(h,K):
    """Visit every resulting cell. No optimizer and no pruning by samples."""
    goal=F(999,10**8)
    highs=[]
    stack=[(h,0)]
    depth=0
    while stack:
        u,l=stack.pop()
        depth=max(depth,l)
        high=int(u.max())
        if high*goal.denominator<=goal.numerator*K:
            highs.append(high)
            continue
        if l>70:
            raise ValueError('depth exceeded')
        j=np.unravel_index(u.argmax(),u.shape)
        axes=[i for i,k in enumerate(j) if 0<k<u.shape[i]-1]
        assert axes,'failed at corner'
        def curvature(i):
            a,b=list(j),list(j)
            a[i]-=1
            b[i]+=1
            return 2*high-int(u[tuple(a)])-int(u[tuple(b)])
        axis=max(axes,key=curvature)
        t=np.moveaxis(u,axis,0)
        left,right=[t[0]],[t[-1]]
        while len(t)>1:
            t=(t[1:]+t[:-1]+1)//2
            left.append(t[0])
            right.append(t[-1])
        for seq in (left,right[::-1]):
            stack.append((np.stack(seq,axis=axis),l+1))
    high=F(max(highs),K)+F(1,10**10)
    assert high<F(1,10**5)
    return high,len(highs),depth

if __name__=='__main__':
    for i in [0,1]:
        t=time.monotonic()
        var=max(max(np.sum((w@A)**2,axis=1)) for w in
                [Y[i,:,1:],Y[i,:,1:]+inc[1:]])
        varBound=F(4*var+2*trA2*P**2,(P*R)**2)+F(1,10**10)
        assert varBound<F(12,1000)
        high,n,dep=cover(*loss(i))
        print('Side',i,'nu <=',float(varBound),'loss <=',float(high),
              'cells',n,'depth',dep,'s',round(time.monotonic()-t,2),flush=True)
