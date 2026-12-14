"""Independent verification of exclusions for all subsets of 20 TEM gates.

Call python -B gate_audit.py [--physical] [--root /path/to/research].
The polynomial audit only uses Python and NumPy. Optional physical comparisons
use the original area and independent wire codes as unmodified numerical models.
The output is one JSON document. This program does not prove attainability.
"""
from pathlib import Path
from fractions import Fraction as R
from itertools import product
from math import comb, factorial, isqrt
import argparse
import hashlib
import json
import sys
import numpy as np

HASH = 'e767e126f1d933938010677d848b4f4f854e0eac908db92d5bb73157e4decc0c'
GATES = range(1, 21)
B = {6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20}
# One omission from B, or all gates in one of the next four sets, precludes 80%.
BAN = [(i,) for i in sorted(B)] + [(1, 2), (1, 5), (2, 5), (1, 3)]
MINIMAL = [B | a for a in ({1, 5}, {1, 2}, {2, 3, 5})]
# Integers encode each normalised coordinate in thousandths, b0=log(1.005), b1=log(.995).
PAIRS = [(-145, -539, 861, 780), (-144, -620, 868, 778)]
SCALE = 10**12
DIST = R('2.48540')
LIMIT = int(DIST**2*SCALE)
if not __debug__:
    raise RuntimeError('Run this audit with assertions enabled.')
assert LIMIT == DIST**2*SCALE
assert B.isdisjoint({1, 2, 3, 4, 5, 9, 18}) and len(B) == 13


def coordinates(tup):
    a, b, c, d = tup
    zz = [(1000, -1000, 1000, a, b), (c, 1000, d, -1000, -1000)]
    assert all(abs(x) <= 1000 for row in zz for x in row)
    return zz


def control_mean(C, row):
    """Sparse direct product basis evaluation with exact rational numbers."""
    sparse = []
    for x in row:
        t = R(x+1000, 2000)
        weights = [comb(4,i)*t**i*(1-t)**(4-i) for i in range(5)]
        assert sum(weights) == 1 and min(weights) >= 0
        sparse.append([(j, a) for j, a in enumerate(weights) if a])
    ans = [R(0) for _ in GATES]
    for case in product(*sparse):
        idx, w = zip(*case)
        wt = w[0]*w[1]*w[2]*w[3]*w[4]
        ans = [t + wt*R(float(value)) for t, value in zip(ans, C[idx])]
    return ans


def log_ratio():
    """log(201/199) = twice atanh(1/200). All omitted terms are positive."""
    r = R(1, 200)
    s = 2*sum(r**j/j for j in range(1, 16, 2))
    return s, s+2*r**17/(17*(1-r*r))


def squares(C, v, tup):
    y0, y1 = [control_mean(c, z) for c, z in zip(C, coordinates(tup))]
    out = []
    for a, b, val in zip(y0, y1, v):
        lo, hi = [b-a-r*R(float(val)) for r in reversed(log_ratio())]
        assert val > 0 and lo <= hi and lo*hi > 0
        out.append(-((-max(lo*lo, hi*hi)*SCALE)//1))
    assert all(isinstance(a, int) and a >= 0 for a in out)
    assert sum(out) < 2**62
    return np.array(out, dtype=np.int64)


def upper_norm(q, omit):
    sq = sum(int(a) for j, a in zip(GATES, q) if j not in omit)
    d = isqrt(10**12*sq) + 1
    assert R(d, SCALE)**2 > R(sq, SCALE)
    return d


def phi_upper(x):
    """Rational upper enclosure of Phi(x), 0<=x<=1.65.

    Machin's identity gives pi from the alternating series for arctan.
    On this interval, the integrated Gaussian power series alternates
    with decreasing absolute terms.
    """
    assert 0 <= x <= R(165, 100)
    def atan_series(k, n):
        return sum(R((-1)**j, (2*j+1)*k**(2*j+1)) for j in range(n))
    pi_low = 16*atan_series(5,20)-4*atan_series(239,7)
    norm = R('.398942280401433')
    assert 2*pi_low*norm**2 > 1
    integral = sum((-x*x/2)**j * x/(factorial(j)*(2*j+1)) for j in range(31))
    return R(1, 2) + norm*integral


def exhaustive(q):
    """Integer upper distances from P and Q on every kept mask."""
    def mask(a):
        return sum(1 << (j-1) for j in a)
    sums = []
    for costs in q:
        cur = np.zeros(1, dtype=np.int64)
        for c in costs:
            cur = np.r_[cur, cur+c]
        sums.append(cur)
    indices = np.arange(1<<20, dtype=np.int64)
    cand = np.ones(len(indices), dtype=bool)
    simple = np.zeros_like(cand)
    for ban in BAN:
        cand &= (indices & mask(ban)) != 0
    for subset in MINIMAL:
        simple |= (indices & mask(subset)) == mask(subset)
    ok_upper = np.minimum(*sums) >= LIMIT
    assert np.array_equal(simple, cand)
    assert np.array_equal(ok_upper, cand)
    n = [0] * 21
    for a in indices[cand]:
        n[int(a).bit_count()] += 1
    assert n == [0]*15 + [2, 10, 19, 17, 7, 1]
    return n


def direct(root):
    sys.path.insert(0, str(root/'code'))
    from forward import Square
    from offset_validation import WireTalbot
    obs = np.loadtxt(root/'data/output_uncertainty.csv', skiprows=1)
    v = 1/(np.sqrt(2.)*np.median(obs, axis=1)[:20])
    def physical(tup, engine):
        yy = []
        for side, xx in enumerate(coordinates(tup)):
            rho = np.array([10.23, 176.45, 21.62, 6.91])/(1. + np.array(xx[:4])/10000.)
            yy.append(engine.predict(rho, [4.,16.,40.-2.*side], delay_us=xx[4]/10000.)[:20])
        assert np.all(np.array(yy)>0)
        return v*(np.log(yy[1]/yy[0]) - np.log(201./199.))
    out = {}
    for tag, engine in [('area', Square()), ('wire', WireTalbot())]:
        dd = [physical(tup, engine) for tup in PAIRS]
        values = []
        for omitted in BAN:
            j = int(omitted == (1,3))
            mask = [k not in omitted for k in GATES]
            values.append(float(np.linalg.norm(dd[j][mask])))
        assert max(values) < float(DIST)
        out[tag] = dict(distances=values, maximum=max(values))
    return out


def audit(root, physical):
    with np.load(root/'quadratic/model.npz', allow_pickle=False) as z:
        C, v = z['C'], z['v']
    digest = hashlib.sha256(C.astype('<f8').tobytes()+v.astype('<f8').tobytes()).hexdigest()
    assert digest == HASH and C.shape == (2,5,5,5,5,5,20) and v.shape == (20,)
    q = [squares(C,v,p) for p in PAIRS]
    du = [upper_norm(q[int(k==(1,3))], k) for k in BAN]
    assert max(du) < DIST*SCALE
    z_lo = R('1.644853626951')
    assert phi_upper(z_lo) < R('.95')
    upper = phi_upper(DIST-z_lo)
    assert upper < R('.79970')
    ans = dict(sha256=digest, pairs_thousandths=PAIRS, forbidden_omissions=BAN,
        polynomial_distance_upper=[f"{h//SCALE}.{h%SCALE:012d}" for h in du],
        power_upper='.79970', not_excluded_by_gate_count=exhaustive(q),
        retained_minimal_candidates=[sorted(s) for s in MINIMAL])
    if physical:
        ans['numerical_checks'] = direct(root)
    return ans


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    default=Path(__file__).resolve().parents[2]/'research'
    for a in Path(__file__).resolve().parents:
        if (a/'quadratic/model.npz').is_file():
            default=a
            break
    p.add_argument('--root', type=Path, default=default)
    p.add_argument('--physical', action='store_true')
    opts=p.parse_args()
    print(json.dumps(audit(opts.root, opts.physical), indent=2))
