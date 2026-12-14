"""A uniform comparison of finite EM quadrature and polynomial means.

No external data, optimizer, random samples or network access are used.
See THEORY.md for the real-arithmetic target and all numerical assumptions.
"""
from pathlib import Path
from math import comb
from hashlib import sha256
import json
import numpy as np
from arithmetic import U, L, up, check, power, analytic_tail, cosines, transform, dct_matrix
from timing import timing, jump_bound
from green import inputs, nodes, analytic
from transforms import check_transform,check_lebesgue

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent if (HERE.parent/'quadratic').is_dir() else HERE.parents[1]/'research'
MODEL='e767e126f1d933938010677d848b4f4f854e0eac908db92d5bb73157e4decc0c'
QUAD='f6b50f647f5162efb86c373e1ba31018521c52478914c07407cd3d34a2554bf7'

def read_inputs():
    with np.load(HERE/'quadrature.npz',allow_pickle=False) as doc:
        a=dict(doc)
    h=sha256()
    for key in sorted(a):
        t=a[key]
        h.update(str((key,t.dtype.str,t.shape)).encode())
        h.update(t.tobytes())
        check(np.isfinite(t))
    check(h.hexdigest()==QUAD,'Quadrature constants have changed')
    check((a['rho']>0)&np.isfinite(a['rho']))
    check(a['omega_mu']>0)
    check(a['k']>0)
    check(a['z']>0)
    check(a['H']>0)
    with np.load(ROOT/'quadratic'/'model.npz',allow_pickle=False) as doc:
        C,v=doc['C'],doc['v']
    check(sha256(np.r_[C.ravel(),v].astype('<f8').tobytes()).hexdigest()==MODEL)
    return a,C,v

def compare_nodes(M,table,D,C,v,extended=False):
    # M has degree 12, and the G table defines a degree-12 polynomial in
    # each of the four conductivities by nodal interpolation.
    z=cosines()
    w=0.
    for c in reversed(M.c):
        w=w*z[:,None,None]+c
    g=table.reshape(-1,56)
    check((np.abs(M.c).sum(axis=0)@np.abs(g).max(axis=0))/D<10.)
    vals=(g@w.reshape(-1,56).T).reshape((13,)*5+(20,))/D
    t=(1.+z)*.5
    s=(1.-z)*.5
    B=np.array([comb(4,j)*power(t,j)*power(s,4-j) for j in range(5)]).T
    p=transform(C/v,B,5)
    check(np.max(np.abs(p))<(.251 if extended else .221))
    e=1.
    for j in range(18,0,-1):
        e=1.+(e*p)*(1./j)
    r=vals-e
    check(np.max(np.abs(r))<(1.e-5 if extended else 1.e-6))
    cc=transform(r,dct_matrix(),5)
    # Extended comparisons use ten times the residual and rounding budget.
    # The factor allows for a positive sum of 13^5 terms.
    incl=up(1.000000001*(np.abs(cc).reshape(-1,20).sum(axis=0)+(3.e-17 if extended else 3.e-18)*13**5))
    # A uniform 2e-12 per node covers the real-polynomial evaluation,
    # the exponential and subtraction. Amplify by the tensor Lebesgue norm.
    return incl,up(2.e-12*power(L,5))

def reference(M,table,eg):
    g=table[6,6,6,6]
    m=M.c[0]
    r=M.r[0]
    D=m@g
    check(D>0)
    dh=up((np.abs(m)@eg+r@(np.abs(g)+eg)+128*U*(np.abs(m)@np.abs(g)))/D)
    check(dh<1.e-6)
    return D,dh

def norm(v):
    return float(up(np.sqrt(np.sum(v*v))))

def assess(a,C,v,side,M,end,extra,table,eg,D,dh,extended=False):
    pol,numeric=compare_nodes(M,table,D,C[side],v,extended)
    interp=analytic(a)
    roundoff=up(eg*power(L,4))
    total=up(interp+roundoff)
    supg=up(power(L,4)*np.abs(table).reshape(-1,56).max(axis=0)+total)
    m=up(np.abs(M.c).sum(axis=0))
    spline=up(M.r.sum(axis=0)+end)
    j=jump_bound(table,total,extra)
    parts=dict(
        polynomial=pol,
        node_arithmetic=np.full(20,numeric),
        exponential_tail=np.full(20,up(3*analytic_tail(5,6.))),
        green_interpolation=up((m@interp)/D),
        green_nodes=up((m@roundoff)/D),
        spline=up((spline@supg)/D),
        knot_crossings=up(j/D))
    E=up(sum(parts.values()))
    check(E<1.e-4)
    # The controls have |C/v| < 0.22, and exp(0.22)<1.25.
    # For B-D, |P| < 0.25 and exp(0.25) < 1.29.
    z=up((1.29 if extended else 1.25)*E)
    err=up(v*(z/(1.-z)+dh/(1.-dh)))
    delta=norm(err)
    check(delta<(.005 if extended else .00025),'Transfer radius exceeded')
    return dict(side=side,reference=D.tolist(),
        reference_max_relative_error=float(dh.max()),
        upper_by_gate=err.tolist(),
        parts_before_log={k:norm(x*v) for k,x in parts.items()},
        delta=delta)

def prove():
    np.seterr(all='raise')
    a,C,v=read_inputs()
    metrics=dict(model_sha256=MODEL,quadrature_sha256=QUAD,
                 polynomial=check_transform(C,v),lebesgue=check_lebesgue())
    M,end,extra=timing(a)
    setup=inputs(a)
    metrics['crossing_count']=len(extra[1])
    metrics['cases']=[]
    for side in [0,1]:
        t,eg=nodes(a,setup,side)
        if side==0:
            D,dh=reference(M,t,eg)
        case=assess(a,C,v,side,M,end,extra,t,eg,D,dh)
        metrics['cases'].append(case)
    return metrics

if __name__=='__main__':
    print(json.dumps(prove(),indent=2,allow_nan=False))
