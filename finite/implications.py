"""Transfer consequences of the frozen polynomial and finite quadrature proofs.

Use python -B implications.py [finite_check.json]. The optional argument is
the JSON output of finite_check.py. Without this file, all results are
conditional on a same-parameter whitened mean error <= 1/4000 under each
hypothesis. Rerun the underlying inequality verifiers as described in the
package. This post-processing script does not recertify their assumptions.
"""
from fractions import Fraction as F
from pathlib import Path
from math import factorial, isqrt
import json
import sys

POLY='e767e126f1d933938010677d848b4f4f854e0eac908db92d5bb73157e4decc0c'
QUAD='f6b50f647f5162efb86c373e1ba31018521c52478914c07407cd3d34a2554bf7'
HERE=Path(__file__).resolve().parent
ROOT=next((p/'quadratic' for p in (HERE,*HERE.parents)
           if (p/'quadratic/model.npz').is_file()), None)
if ROOT is None:
    ROOT=HERE.parents[1]/'research'/'quadratic'


def check(b):
    if not b:
        raise ArithmeticError('Transfer consequence failed')


def read(name):
    data=json.loads((ROOT/(name+'.json')).read_text(encoding='utf8'))
    check(data['model_sha256']==POLY)
    return data


def normalizer():
    # pi=16 atan(1/5)-4 atan(1/239). Bound both alternating tails.
    def atan(q,n):
        return sum(F((-1)**k,(2*k+1)*q**(2*k+1)) for k in range(n))
    pl=16*atan(5,20)-4*atan(239,7)
    ph=16*atan(5,21)-4*atan(239,6)
    lo,hi=F('.39894228040143267'),F('.39894228040143269')
    check(2*ph*lo*lo<1<2*pl*hi*hi)
    return lo,hi


N0,N1=normalizer()


def normal(x,density=False):
    check(0<x<2)
    # The Taylor terms are decreasing from k=1 onwards.
    def term(k):
        a=(-x*x/2)**k/factorial(k)
        return a if density else a*x/(2*k+1)
    s=sum(term(k) for k in range(32))
    b=F(0) if density else F(1,2)
    check(s>0)
    return b+N0*s,b+N1*(s+term(32))


def report(x,up=False,n=12):
    q=10**n
    m=-((-x*q)//1) if up else (x*q)//1
    return f'{m//q}.{m%q:0{n}d}'


def transfer(proof=None):
    delta=F(1,4000)
    q=read('certificate')
    l=read('linear_bounds')
    g=read('gate_design')
    s=read('gate_subset')
    rule=read('witness')
    if proof is not None:
        check(proof['model_sha256']==POLY and proof['quadrature_sha256']==QUAD)
        check([r['side'] for r in proof['cases']]==[0,1])
        for r in proof['cases']:
            check(0<F(r['delta'])<delta)
            # Also check the 20 signed-independent componentwise radii.
            v=[F(t) for t in r['upper_by_gate']]
            check(len(v)==20 and min(v)>=0 and sum(x*x for x in v)<delta*delta)
    eps=F(1,100000)
    z0,z1=map(F,q['probabilities']['z_bracket'])
    check(normal(z0)[1]<F('.95')<normal(z1)[0])
    check(F(rule['epsilon'])==eps and F(s['threshold'])==z1+eps)
    # The same variance penalty applies to every minimal rule.
    eta=normal(F(1),True)[1]/2
    bound=F('.012')
    k0,k1=F('1.5'),F('.6')
    a=z1+delta
    check(k0*normal(a+k0*bound,True)[0]>eta)
    out=dict(model_sha256=POLY,quadrature_sha256=QUAD,
        read_finite_proof=proof is not None,assumed_radius_per_side='0.00025',
        size_upper='0.05',quadratic_threshold=report(a+eps,True,14))

    def ceiling(d):
        return normal(d+2*delta-z0)[1]

    def bracket(d,du):
        # The polynomial probabilities at T>a+eps bound the new probabilities
        # through the Gaussian-shift inequality on the retained coordinates.
        b=d-a-2*eps
        check(0<b<1 and k1*normal(b+k1*bound,True)[0]>eta)
        p0=normal(b-delta)[0]
        p1=ceiling(du)
        check(F('.8')<p0<p1)
        return [report(p0),report(p1,True)]

    full=bracket(F(rule['reference_separation']),F('2.496950315'))
    check(F(q['pair']['distance_upper'])<F('2.496950315'))
    out['full_power_interval']=full
    # Unnormalised contrast support bounds from linear_bounds.py.
    n=F('1.000000000001')
    t=F('2.803819146955')
    h0,h1=F('1.15871552'),F('2.85404860')
    check(t>h0+n*a)
    check(F(l['linear_margin_lower'])<=(h1-h0)/n)
    lp=normal((h1-t)/n-delta)[0]
    hp=ceiling(F(l['linear_margin_upper']))
    out['linear_threshold']=report(t)
    out['linear_power_interval']=[report(lp),report(hp,True)]
    out['quadratic_advantage_lower']=report(F(full[0])-hp)
    # All fixed subsets inherit the Euclidean bound by coordinate restriction.
    check(max(F(d['distance'][1]) for d in s['exclusions']['excluded_by'])<F('2.4854'))
    cap=ceiling(F('2.4854'))
    check(cap<F('.8'))
    out['excluded_power_upper']=report(cap,True)
    rows={d['name']:bracket(F(d['reference_separation']),F(d['pair_distance'][1]))
          for d in s['minimal_designs']}
    check(F(rows['keep_1_5'][0])>max(F(rows[m][1]) for m in ('keep_1_2','keep_2_3_5')))
    out['minimal_power_intervals']=rows
    out['subset_classification']=s['classification']
    # Effect of dropping the first six gates, and fixed-conductivity rule.
    e=g['early_gates']
    hi=ceiling(F(e['pair_distance_7_to_20'][1]))
    out['omit_first_six_power_upper']=report(hi,True)
    out['early_gain_lower']=report(F(full[0])-hi)
    d0,d1=map(F,e['nominal_distance_1_to_20'])
    dlate=F(e['nominal_distance_7_to_20'][0])
    y=d1*d1-dlate*dlate
    early_upper=F(isqrt(y.numerator*10**30//y.denominator)+1,10**15)
    share=100*((early_upper+2*delta)/(d0-2*delta))**2
    check(share<F('.0012'))
    out['early_nominal_share_percent_upper']=report(share,True)
    f=g['fixed_conductivities']
    t=F(f['threshold'])
    size=1-normal((t-F(f['null_mean_upper']))/2-delta)[0]
    power=normal((F(f['alt_mean_lower'])-t)/2-delta)[0]
    check(size<F('.05') and power>F('.954'))
    out['fixed_conductivities']=dict(threshold=f['threshold'],
        size_upper=report(size,True),power_lower=report(power))
    return out


if __name__=='__main__':
    proof=None
    if len(sys.argv)>1:
        proof=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8-sig'))
    print(json.dumps(transfer(proof),indent=2))
