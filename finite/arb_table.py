"""Additional check of the main direct-response results with 192-bit Arb.

Run from the data root with python -B finite/arb_table.py. All point
parameters printed in the source tables are taken as exact decimal inputs.
The quadrature constants and whitening weights are exact binary64 inputs.
No continuum electromagnetic error estimate is inferred.
"""
from arb_pairs import state_factory,exact,A,build,make,F,bracket,ctx,QDIR,folder
import numpy as np
import csv,json
from finite_check import read_inputs
from pathlib import Path

def rows(name):
    with (folder/'table_inputs'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f)]

def coords(r):
    return [[10*F(r[f'c{j}_{k}']) for k in range(1,5)]+[10*F(r[f'tau{j}_us'])]
            for j in (0,1)]

def main():
    q,_,v=read_inputs()
    v=list(map(make,v))
    z=(A(9)/10).erfinv()*A(2).sqrt()
    state=state_factory(q)
    G=F('.005')
    def pair(h,p,g=G):
        x=state(0,p[0],h)
        y=state(1,p[1],h)
        b=exact((1-g)/(1+g)).log()
        return [w*((s/t).log()+b) for w,s,t in zip(v,y,x)]
    def bound(y):
        d=sum(x*x for x in y).sqrt()
        p=(1+((d-z)/A(2).sqrt()).erf())/2
        return dict(distance=bracket(d),power_interval=bracket(p))
    data=rows('main')
    mix=rows('mixtures')
    primary=[r for r in data if F(r['gain'])==G]
    zero=[[0]*5]*2
    out=dict(bits=ctx.prec,full_range=[],note='Each interval encloses one bound, not the minimax power.')
    for r in primary:
        h=F(r['shift'])
        a=pair(h,coords(r))
        nominal=bound(pair(h,zero,F(0)))
        points=[s for s in mix if F(s['gain'])==G and F(s['shift'])==h]
        w=[F(m['weight']) for m in points]
        assert min(w)>=0 and sum(w)>0
        total=[A(0)]*20
        for wt,m in zip(w,points):
            sg=int(m['gain_sign'])
            assert sg in (-1,1)
            y=pair(h,coords(m),sg*G)
            total=[b+exact(wt/sum(w))*x for b,x in zip(total,y)]
        cap,lin=bound(a),bound(total)
        for d,k in [(nominal,'nominal_d'),(cap,'pair_d'),(lin,'direct_inner_norm')]:
            assert abs(float(d['distance'][0])-float(r[k]))<1e-8
        out['full_range'].append(dict(rise_m=str(float(h)),nominal=nominal,
             pair_upper=cap,halfspace_upper=lin,n_pairs=len(points)))
    assert len(primary)==10 and len(mix)==57
    def models(g):return coords(next(r for r in data if F(r['gain'])==g and F(r['shift'])==2))
    x,y=models(G),models(F('.01'))
    points=[[(94*a+6*b)/100 for a,b in zip(u,w)] for u,w in zip(x,y)]
    out['gain_0.0053']=bound(pair(2,points,F('.0053')))
    witness=[['1','-1','1','-.15611','-.49697'],['.85902','1','.78978','-1','-1']]
    out['gain_0.005256']=bound(pair(2,witness,F('.005256')))
    assert F(out['gain_0.005256']['power_interval'][1])<F('.8')
    small=[['.2','.0834','.0153','.2',0],['.2','.2','-.089','-.2',0]]
    out['small_1m']=bound(pair(1,small,F(0)))
    assert F(out['small_1m']['power_interval'][1])<F('.7475')
    return out

if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
