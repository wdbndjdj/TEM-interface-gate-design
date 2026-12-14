"""One sufficient and one impossible differential gain range.

This verifies the special witness in gain_witness.json, distinct from the test
for G = .005. Polynomial checks use real arithmetic at the supplied values.
The lower bound for the finite quadrature also needs the uniform radius proved
by finite_check.py. The upper bound uses a direct pair with opposite gains.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import numpy as np
from finite_pairs import read_inputs, timing, distance, state, logratio, cc, check
from finite_check import MODEL, QUAD

HERE=Path(__file__).resolve().parent
DELTA=F('.00025')
GLO=F('.005242')
GHI=F('.005256')
ZHI=F('1.64485362695148')


def log_endpoint(g):
    """Enclose log(1+g) where g is an exact rational."""
    check(abs(g)<1)
    part=sum((-1)**(j+1)*g**j/j for j in range(1,15))
    tail=abs(g)**15/(15*(1-abs(g)))
    return cc.I(cc.low(float(part-tail)),cc.high(float(part+tail)))


def loss_controls(g,side,C,v,origin,A,rows,d):
    """Analog of certificate.prepare at the two changed gain endpoints."""
    sign=1-2*side
    k=cc.K[side]
    frob2=cc.dot(cc.I(A.ravel()),cc.I(A.ravel()))
    constant=cc.interval(-sign*side*d)+frob2*(2*k)
    H=[cc.I(A[j])*(-sign)+cc.dot(cc.I(A),cc.I(A[j]))*(4*k) for j in range(3)]
    endpoints=[]
    variance_upper=0.
    for gain_sign in (-1,1):
        y=cc.I(C[side].reshape(-1,20))-cc.I(origin)+log_endpoint(g*gain_sign)*cc.I(v)
        p=cc.stack(cc.dot(y,row) for row in rows)
        w=p[:,1:]
        aw=cc.stack(cc.dot(w,cc.I(a)) for a in A)
        nu=frob2*2.+cc.dot(aw,aw)*4.
        variance_upper=max(variance_upper,float(np.max(nu.hi)))
        hw=cc.stack(cc.dot(w,row) for row in H)
        endpoints.append((p[:,0]*(sign*.5),w,hw))
    check(F(variance_upper)<cc.V_MAX)
    tensor=np.stack([cc.product_controls(endpoints[a],endpoints[b],constant)
                       for a,b in [(0,0),(0,1),(1,1)]],axis=-1)
    cover=cc.partition(tensor)
    check(F(cover['leaf_upper_numerator'],cover['leaf_upper_denominator'])<=cc.EPS)
    return dict(side=side,variance_upper=variance_upper,**cover)


def verify():
    np.seterr(over='raise',invalid='raise',divide='raise',under='ignore')
    a,C,v=read_inputs()
    par=json.loads((HERE/'gain_witness.json').read_text(encoding='utf-8-sig'))
    check(par['model_sha256']==MODEL and F(par['gain'])==GLO)
    check(F(par['epsilon'])==cc.EPS==F('0.00001'))
    d=F(par['reference_separation'])
    check(d==F('2.487005'))
    origin=np.array(par['origin'])
    A=np.array(par['A'])
    seed=np.array(par['seed_rows'])
    check(np.array_equal(A,A.T) and A.shape==(3,3))
    check(origin.shape==(20,) and seed.shape==(4,20))
    rows=cc.orthogonal_rows(seed)
    checks=[loss_controls(GLO,i,C,v,origin,A,rows,d) for i in [0,1]]
    check(cc.gaussian_bounds(ZHI)[0]>F('.95'))
    eta=cc.gaussian_bounds(F(1),cdf=False)[1]/2
    for arg,k in zip([ZHI+DELTA,d-ZHI-DELTA-2*cc.EPS],cc.K):
        check(arg>0 and k*cc.gaussian_bounds(arg+k*cc.V_MAX,cdf=False)[0]>eta)
    prob=cc.gaussian_bounds(d-ZHI-2*DELTA-2*cc.EPS)[0]
    check(prob>F('.80000283'))
    low=(prob*10**12).__floor__()
    z=[['1','-1','1','-.15611','-.49697'],['.85902','1','.78978','-1','-1']]
    clock=timing(a)
    x,y=[state(a,clock,row,i) for i,row in enumerate(z)]
    diff=cc.I(v)*(logratio(y,x)+log_endpoint(-GHI)-log_endpoint(GHI))
    cap=distance(diff)
    check(F(cap['power_upper'])<F('.799991'))
    return dict(model_sha256=MODEL,quadrature_sha256=QUAD,
          transfer_requires='Uniform error no larger than 0.00025 per side (finite_check.py)',
          gain_attainable='0.005242',threshold='1.64511362695148',
          power_lower=f'0.{low:012d}',coverage=checks,
          gain_excluded='0.005256',pair_normalized=z,upper_case=cap)


if __name__=='__main__':
    print(json.dumps(verify(),indent=2,allow_nan=False))
