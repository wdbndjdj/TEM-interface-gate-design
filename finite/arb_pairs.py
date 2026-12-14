"""Independent 192-bit Arb cross-check of finite_pairs.json.

Place beside arb_nodes.py and quadrature.npz in the finite/ folder and run
python -B arb_pairs.py. If finite_pairs.json exists, each reported enclosure
and probability inequality must agree. The direct calculation uses only
the frozen model, numerical parameters and gate definitions.
"""
from arb_nodes import A,ctx,make,build,green_values,folder,np,json
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from math import comb
from bisect import bisect_right
from pathlib import Path
import csv

QDIR=folder.parent/'quadratic'
if not QDIR.is_dir():
    QDIR=Path.cwd()/'research'/'quadratic'
def load(name):
    return json.loads((QDIR/name).read_text(encoding='utf-8-sig'))

def exact(x):
    return A(str(F(x)))

def bracket(x,places=16):
    assert x.is_finite() and x>0
    t=x*10**places
    lo=t.lower().floor().unique_fmpz()
    hi=t.upper().ceil().unique_fmpz()
    def digits(z):
        a,b=divmod(int(z),10**places)
        return f'{a}.{b:0{places}d}'
    assert int(hi)-int(lo)<=2
    return [digits(lo),digits(hi)]

def dot(x,y):
    assert len(x)==len(y)
    return sum(a*b for a,b in zip(x,y))

def loss(m,r):
    rows=[]
    for row in r['seed_rows']:
        y=list(map(make,row))
        for t in rows:
            coef=dot(t,y)
            y=[a-coef*b for a,b in zip(y,t)]
        scale=dot(y,y).sqrt()
        rows.append([v/scale for v in y])
    mat=[list(map(make,h)) for h in r['A']]
    disp=[p-make(o) for p,o in zip(m,r['origin'])]
    axial=dot(rows[0],disp)
    w=[dot(t,disp) for t in rows[1:]]
    aw=[dot(t,w) for t in mat]
    variance=4*dot(aw,aw)+2*sum(dot(t,t) for t in mat)
    return exact(r['reference_separation'])-axial+dot(w,aw)+exact(r['k'][1])*variance

def state_factory(q):
    knots=list(map(make,q['knots']))
    coeff=[list(map(make,u)) for u in q['coeff']]
    # Direct evaluation at each shifted age. No Taylor expansion or knot bounds.
    @lru_cache(None)
    def receiver(delay):
        rows=[]
        for log_age,eps,weights in zip(q['log_age'],q['e'],q['W']):
            accum=[A(0)]*56
            for x,e,w in zip(log_age,eps,weights):
                f=1+exact(delay)*make(e)
                arg=make(x)+f.log()
                i=bisect_right(knots,arg)-1
                assert 5<=i<56 and knots[i]<arg<knots[i+1]
                prev={i:make(w)/(f*f*f.sqrt())}
                for d in range(1,6):
                    cur={}
                    for j,s in prev.items():
                        lo,hi=knots[j],knots[j+d]
                        t=s/(hi-lo)
                        cur[j]=cur.get(j,0)+t*(arg-lo)
                        cur[j-1]=cur.get(j-1,0)+t*(hi-arg)
                    prev=cur
                for j,s in prev.items():
                    accum[j]+=s
            rows.append([dot(accum,c) for c in zip(*coeff)])
        return rows
    @lru_cache(None)
    def green(side,x,rise):
        return green_values(q,[1+exact(u)/10 for u in x],sides=(side,),rise=exact(rise))[0]
    def state(side,x,rise=2):
        xx=tuple(map(F,x))
        assert len(xx)==5 and all(-1<=t<=1 for t in xx)
        g=green(side,xx[:4],F(rise)*side)
        y=[dot(r,g) for r in receiver(xx[4])]
        assert min(y)>0
        return y
    return state

def main():
    q=build()
    with np.load(QDIR/'model.npz',allow_pickle=False) as f:
        C=f['C']
        v=list(map(make,f['v']))
    witness=load('witness.json')
    gate=load('gate_rules.json')['rules']
    design=load('gate_design.json')
    subset=load('gate_subset.json')
    h=sha256()
    for key in sorted(q):
        t=q[key]
        h.update(str((key,t.dtype.str,t.shape)).encode())
        h.update(t.tobytes())
    digest=h.hexdigest()
    cp=sha256(np.r_[C.ravel(),np.array([float(a) for a in v])].astype('<f8').tobytes()).hexdigest()
    assert cp==witness['model_sha256']
    b=(A(199)/201).log()
    z=(A(9)/10).erfinv()*A(2).sqrt()
    state=state_factory(q)
    def pair(X,gain=b):
        s=state(0,X[0])
        r=state(1,X[1])
        return [a*((p/t).log()+gain) for a,p,t in zip(v,r,s)]
    def result(y,omit=(),prob=True):
        d=sum(x*x for j,x in enumerate(y,1) if j not in omit).sqrt()
        u=dict(omitted=list(omit),distance=bracket(d))
        if prob:
            u['bound_interval']=bracket((1+((d-z)/A(2).sqrt()).erf())/2)
        return u
    out=dict(model_sha256=cp,quadrature_sha256=digest,precision_bits=ctx.prec)
    params=[F(4344542,10**7),1,1,-1,-1]
    zero=[0]*5
    g=(A(199)/200).log()
    ref=state(0,zero)
    yt=state(1,params)
    finite=loss([a*((p/t).log()+g) for a,p,t in zip(v,yt,ref)],witness)
    # One free Bernstein axis. The other four coordinates are endpoints.
    t=(1+exact(params[0]))/2
    B=[comb(4,j)*t**j*(1-t)**(4-j) for j in range(5)]
    pm=[dot(B,list(map(make,w))) for w in C[1,:,4,4,0,0,:].T]
    poly=loss([x+a*g for x,a in zip(pm,v)],witness)
    assert poly<exact('0.00001')<finite
    out['loss']=dict(polynomial=bracket(poly,23),quadrature=bracket(finite,23))
    out['all_20']=result(pair(witness['pair_normalized']))
    out['minimal']={k:result(pair(row['pair_normalized']),row['omitted']) for k,row in gate.items()}
    cases=[pair(x) for x in subset['exclusions']['pairs_normalized']]
    out['excluded']=[result(cases[t['pair']-1],t['missing']) for t in subset['exclusions']['excluded_by']]
    out['early_deleted']=result(pair(design['early_gates']['pair_normalized']),range(1,7))
    nom=pair([zero,zero],A(0))
    out['nominal']=result(nom,prob=False)
    out['early_squared_share_percent']=bracket(100*dot(nom[:6],nom[:6])/dot(nom,nom),20)
    with (QDIR/'linear_inputs'/'mixtures.csv').open(encoding='utf-8-sig') as stream:
        rows=list(csv.DictReader(stream))
    weights=[F(r['weight']) for r in rows]
    assert len(weights)==5 and min(weights)>0
    centroid=[A(0)]*20
    for wt,r in zip(weights,rows):
        p=[[10*F(r[f'c{i}_{j}']) for j in range(1,5)]+[10*F(r[f'tau{i}_us'])] for i in (0,1)]
        d=pair(p,int(r['gain_sign'])*b)
        centroid=[a+exact(wt/sum(weights))*s for a,s in zip(centroid,d)]
    out['linear_centroid']=result(centroid)
    def contains(big,small):
        assert F(big[0])<=F(small[0])<=F(small[1])<=F(big[1]),(big,small)
    def check(r,u):
        assert r['omitted']==u['omitted']
        contains(r['distance'],u['distance'])
        if 'power_upper' in r:
            assert F(u['bound_interval'][1])<F(r['power_upper'])
    f=folder/'finite_pairs.json'
    if f.is_file():
        t=json.loads(f.read_text(encoding='utf-8-sig'))
        assert digest==t['quadrature_sha256'] and cp==t['model_sha256']
        for k in ('all_20','nominal','linear_centroid','early_deleted'):
            check(t[k],out[k])
        for k in gate:
            check(t['minimal'][k],out['minimal'][k])
        assert len(out['excluded'])==len(t['excluded'])==17
        for r in t['excluded']:
            u=next(c for c in out['excluded'] if c['omitted']==r['omitted'])
            check(r,u)
        contains(t['early_squared_share_percent'],out['early_squared_share_percent'])
        for k in ('polynomial','quadrature'):
            contains(t['loss'][k],out['loss'][k])
        out['finite_pairs_all_checks']=True
    return out

if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
