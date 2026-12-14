"""Direct pointwise enclosures in the finite quadrature experiment.

Run with python -B finite/finite_pairs.py from the Data S1 root. No
precomputed interpolation error bound or optimizer run is required.
"""
from fractions import Fraction as F
import csv
import json
import sys
import numpy as np
from finite_check import ROOT, MODEL, QUAD, read_inputs
from arithmetic import U, Ball, check, decay, up
from green import first_layer
from timing import timing

QDIR=ROOT/'quadratic'
sys.path.insert(0,str(QDIR))
import certificate as cc

def dec(x,hi,n=12):
    scaled=F(x)*10**n
    a=-((-scaled)//1) if hi else scaled//1
    return f'{a//10**n}.{a%10**n:0{n}d}'

def enc(x):
    return cc.I(cc.low(x.c-x.r),cc.high(x.c+x.r))

def bracket(y,n=12):
    check(y.lo>=0)
    return [dec(float(y.lo),False,n),dec(float(y.hi),True,n)]

def state(a,clock,params,i,thickness=(4.,16.,40.),rise=2.):
    """No interpolation in the conductivities. Direct TE recursion."""
    u=list(map(F,params))
    check(len(u)==5 and all(abs(t)<=1 for t in u) and i in (0,1))
    z=Ball(np.array(list(map(float,u))),2*U)
    fact=1.+z[:4]/10.
    b=(fact[:,None,None]/a['rho'][:,None,None])*a['omega_mu'][:,None]
    k=a['k'][None,:]
    x=Ball(k)*k
    s=((x+(x*x+b*b).sqrt())*.5).sqrt()
    t=b/(2*s)
    p=Ball(s.c+1j*t.c,up(s.r+t.r))
    def refl(num,d):
        return Ball(1j*num.c,num.r)/(d*d)
    q=Ball(0.)
    H=(*thickness[:2],thickness[2]-rise*i)
    for j in (2,1,0):
        r=refl(b[j]-b[j+1],p[j]+p[j+1])
        q=decay((2*H[j])*p[j])*(r+q)/(1.+r*q)
    r0=refl(-b[0],k+p[0])
    dr=(1.-r0*r0)*q/(1.+r0*q)
    step=(Ball(dr.c.imag,dr.r)*a['b']).total(-1)
    g=first_layer(a,fact[:1])[0]+a['d']*(step[a['idx']]*a['sin']).total(-1)
    M,end,(J,row,idx,wt)=clock
    m=Ball(0.)
    for j in range(12,-1,-1):
        m=m*z[-1]+M[j]
    signal=(m*g).total(-1)
    jump=(J*g).total(-1).absmax()
    extra=np.bincount(row,weights=wt*jump[idx],minlength=20)
    out=Ball(signal.c,up(signal.r+end@g.absmax()+extra))
    check(out.c>out.r)
    return out

def logratio(y,x):
    # log(y/x) = 2 atanh((y-x)/(y+x)). Omitted orders start at 39.
    t=(y-x)/(y+x)
    check(t.absmax()<.25)
    q=t*t
    s=Ball(0.)
    for j in range(18,-1,-1):
        s=q*s+Ball(2.)/(2*j+1)
    l=s*t
    check(F(2,39)*F(1,4)**39*F(16,15)<F(1,10**24))
    return enc(Ball(l.c,up(l.r+1.e-24)))

def ceiling(dist):
    zlo=F('1.64485362695147')
    check(cc.gaussian_bounds(zlo)[1] < F('0.95'))
    bound=cc.gaussian_bounds(F(dist[1])-zlo)[1]
    return dec(bound,True)

def distance(y,omitted=(),power=True):
    keep=[i for i in range(20) if i+1 not in omitted]
    r=y[keep]
    d=bracket(cc.dot(r,r).sqrt())
    out=dict(omitted=list(omitted),distance=d)
    if power: out['power_upper']=ceiling(d)
    return out

def loss(m,par):
    rows=cc.orthogonal_rows(par['seed_rows'])
    A=cc.I(par['A'])
    h=m-cc.I(par['origin'])
    w=cc.stack(cc.dot(row,h) for row in rows[1:])
    aw=cc.stack(cc.dot(A[j],w) for j in range(3))
    av=cc.I(np.asarray(par['A']).ravel())
    nu=cc.dot(aw,aw)*4+cc.dot(av,av)*2
    return cc.interval(cc.D)-cc.dot(rows[0],h)+cc.dot(w,aw)+nu*cc.K[1]

def main():
    # nextafter on zero in the outward interval package may be subnormal.
    np.seterr(over='raise',invalid='raise',divide='raise',under='ignore')
    a,C,v=read_inputs()
    clock=timing(a)
    witness=json.loads((QDIR/'witness.json').read_text(encoding='ascii'))
    rules=json.loads((QDIR/'gate_rules.json').read_text(encoding='ascii'))['rules']
    V=cc.I(v)
    gain=cc.log_gain_endpoint(-1)-cc.log_gain_endpoint(1)
    def pair(z):
        y0=state(a,clock,z[0],0)
        y1=state(a,clock,z[1],1)
        return V*(logratio(y1,y0)+gain)
    out=dict(quadrature_sha256=QUAD,model_sha256=MODEL)
    out['all_20']=distance(pair(witness['pair_normalized']))
    out['minimal']={name:distance(pair(row['pair_normalized']),row['omitted'])
                      for name,row in rules.items()}
    # Two admissible pairs for 17 exclusions. Decimal strings are exact.
    P=pair([['1','-1','1','-.145','-.539'],['.861','1','.780','-1','-1']])
    Q=pair([['1','-1','1','-.144','-.620'],['.868','1','.778','-1','-1']])
    mandatory=[6,7,8,10,11,12,13,14,15,16,17,19,20]
    omit=[(j,) for j in mandatory]+[(1,2),(1,3),(1,5),(2,5)]
    out['excluded']=[dict(pair='Q' if j==(1,3) else 'P',
                          **distance(Q if j==(1,3) else P,j)) for j in omit]
    out['exclusion_power_upper']=max(u['power_upper'] for u in out['excluded'])
    # The reference cancels in every pair, including the early-gate example.
    early=pair([['.941','-1','1','-.143','-1'],['1','1','.72','-1','1']])
    out['early_deleted']=distance(early,range(1,7))
    zero=[0]*5
    ref=state(a,clock,zero,0)
    nominal=V*logratio(state(a,clock,zero,1),ref)
    out['nominal']=distance(nominal,power=False)
    out['early_squared_share_percent']=bracket(
        cc.dot(nominal[:6],nominal[:6])*100/cc.dot(nominal,nominal))
    # Same mixture inputs as the polynomial linear certificate, at the
    # physical gain endpoints. Rational weights normalized exactly.
    with (QDIR/'linear_inputs'/'mixtures.csv').open(encoding='utf-8-sig') as f:
        mix=list(csv.DictReader(f))
    weights=[F(row['weight']) for row in mix]
    check(len(weights)==5 and min(weights)>0)
    centroid=cc.I(0.)
    for row,w in zip(mix,weights):
        check(int(row['gain_sign'])==1)
        z=[[10*F(row[f'c{i}_{j}']) for j in range(1,5)]+[10*F(row[f'tau{i}_us'])]
             for i in (0,1)]
        centroid=centroid+pair(z)*F(w/sum(weights))
    out['linear_centroid']=distance(centroid)
    # Direct counterexample to reusing the sufficient polynomial inequality.
    z=['.4344542','1','1','-1','-1']
    point=state(a,clock,z,1)
    b=cc.log_gain_endpoint(-1)
    direct=loss(V*(logratio(point,ref)+b),witness)
    m=cc.I(C[1])
    for xi in z:
        f=cc.interval((1+F(xi))/2)
        for _ in range(4):
            m=(cc.I(1.)-f)*m[:-1]+f*m[1:]
        m=m[0]
    poly=loss(m+V*b,witness)
    out['loss']=dict(normalized=z,polynomial=bracket(poly,15),
                     quadrature=bracket(direct,15))
    check(F(out['loss']['polynomial'][1])<cc.EPS<F(out['loss']['quadrature'][0]))
    check(F(out['all_20']['power_upper'])<F('.80292068'))
    check(F(out['linear_centroid']['power_upper'])<F('.52013267'))
    for name,bound in [('keep_1_5','.80060958'),('keep_1_2','.80021835'),
                       ('keep_2_3_5','.80031986')]:
        check(F(out['minimal'][name]['power_upper'])<F(bound))
    check(F(out['exclusion_power_upper'])<F('.799697'))
    check(F(out['early_deleted']['power_upper'])<F('.690861'))
    return out

if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
