"""Consequences of the fixed TEM polynomial certificate. Run with Python -B.
The underlying coefficient and pair inequalities come from certificate.py.
All tests of signs and numerical inequalities below use exact rational arithmetic.
"""
from fractions import Fraction as F
from pathlib import Path
from math import factorial
from statistics import NormalDist
import json
if not __debug__:
    raise RuntimeError('Run with assertions enabled')
base = Path(__file__).resolve().parent
cert = json.loads((base / 'certificate.json').read_text())
w = json.loads((base / 'witness.json').read_text())
linear = json.loads((base / 'linear_bounds.json').read_text())
assert cert['model_sha256'] == w['model_sha256'] == linear['model_sha256']
e, d = F(w['epsilon']), F(w['reference_separation'])
K = list(map(F, w['k']))
M = F('.012')
U = F('2.496950315')
L = F(linear['linear_margin_upper'])
assert e == F('.00001') and d == F('2.49695') and K == [F('1.5'),F('.6')]
assert L == F('1.6953336165464') and F(cert['pair']['distance_upper']) < U
for row in cert['hypotheses']:
    assert F(row['variance_upper']) < M
    assert F(row['leaf_upper_numerator'],row['leaf_upper_denominator']) < e

def atan(x):
    lo = sum((-1)**j * x**(2*j+1) / (2*j+1) for j in range(20))
    return lo, lo+x**41/41

def constants():
    a,b = atan(F(1,5))
    c,h = atan(F(1,239))
    l,u = F('.39894228040143267'),F('.39894228040143269')
    assert 2*(16*b-4*c)*l*l < 1 < 2*(16*a-4*h)*u*u
    return l,u
pref = constants()

def normal(x, cdf=True):
    assert 0 <= x <= 2 and isinstance(x,F)
    def term(j):
        v = (-x*x/2)**j / factorial(j)
        return v*x/(2*j+1) if cdf else v
    s = sum(term(j) for j in range(30))
    assert s > 0
    c = F(1,2) if cdf else F(0)
    return c + pref[0]*s, c + pref[1]*(s+term(30))

def check():
    zl,zu = F('1.340'),F('1.751')
    assert normal(zl)[1] < F('.91') and normal(zu)[0] > F('.96')
    assert d-2*e-zu > 0
    eta = normal(F(1),False)[1]/2
    a = K[0]*normal(zu+K[0]*M,False)[0]
    b = K[1]*normal(d-zl+K[1]*M,False)[0]
    assert eta < F('.121') < F('.12155') < b
    assert a > F('.12516')
    assert (U-d+2*e)*pref[1] < F('.00000811')
    # Tighter bound using d-2e-z >= 0.74593 throughout this range.
    assert (U-d+2*e)*normal(d-2*e-zu,False)[1] < F('.00000614')
    print('Verified alpha in [.04,.09], uniform gap < 0.00000614')
    print('Derivative factors',float(a),float(b))
    print('Illustrative values (rounded, not directed)')
    print('alpha threshold linear_upper quadratic_lower any_upper')
    N = NormalDist()
    for pct in range(4,10):
        z = N.inv_cdf(1-pct/100)
        print('%d%% %.9f %.9f %.9f %.9f'%(pct,z+float(e),N.cdf(float(L)-z),
                  N.cdf(float(d-2*e)-z),N.cdf(float(U)-z)))
if __name__ == '__main__':
    check()
