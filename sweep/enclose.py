"""Outward arithmetic for the extension; no SVD, random samples or optimisation."""
from fractions import Fraction as F
from functools import lru_cache
from math import ceil, floor
import numpy as np
from scipy.special import ndtri
from .models import (ALL, OUT, PROFILES, ROOT, digest, load, model, quadrature, thickness)
from .correlation import matrices
import certificate as cc
import finite_pairs as fp
from timing import timing
from certificate import I, interval, dot, high, low, stack

ZLO, ZHI = F("1.64485362695147"), F("1.64485362695148")
FLOOR = {"ind": F(1), "ar": F(1, 3), "emp": F(1, 8)}


def up(x, n=12):
    return F(ceil(F(x)*10**n), 10**n)


def down(x, n=12):
    return -up(-F(x), n)


def cdf(x, upper):
    """Outward decimal grid followed by rational normal-series bracketing.

    At |x| <= 5 the alternating tail is decreasing well before term 90.
    The prefactor proof in certificate.py uses Machin's formula.
    """
    x = (up if upper else down)(x, 13)
    if x < 0:
        return 1-cdf(-x, not upper)
    assert x <= 5
    if x == 0:
        return F(1, 2)
    a, total = x, F(0)
    for j in range(90):
        total += a/(2*j+1)
        a *= -x*x / (2*(j+1))
    assert total > 0 and a > 0
    if upper:
        total = F(1, 2) + (total+a/181)*cc.PREF_HI
        return up(total, 15)
    return down(F(1, 2)+total*cc.PREF_LO, 15)


def quantile(p, upper):
    """The numerical inverse only proposes a grid point, then verify it."""
    assert 0 < p < 1
    proposal = float(ndtri(float(p)))
    k = 1 if upper else -1
    for delta in (2e-12, 2e-11, 2e-10, 2e-9, 2e-8):
        t = (up if upper else down)(proposal+k*delta)
        if (cdf(t, not upper)-p)*k >= 0:
            return t
    raise ArithmeticError("Unverified normal quantile")


def ldl(A, shift=F(0)):
    """Exact rational LDL^T of a stored symmetric binary64 matrix minus shift I."""
    n = len(A)
    assert np.array_equal(A, A.T)
    L = [[F(int(i == j)) for j in range(n)] for i in range(n)]
    d = []
    for i in range(n):
        for j in range(i+1):
            x = F(float(A[i, j]))-sum(L[i][t]*L[j][t]*d[t] for t in range(j))
            if j == i:
                assert x > shift
                d.append(x-shift)
            else:
                L[i][j] = x/d[j]
    return L, d


@lru_cache(None)
def checked_R(noise):
    R = matrices()[noise]
    assert R.shape == (20, 20) and np.all(np.diag(R) == 1.)
    if noise == "ind":
        assert np.array_equal(R, np.eye(20))
    else:
        ldl(R, FLOOR[noise])  # Positive pivots prove the eigenvalue bound.
    return R


@lru_cache(None)
def whitener(noise, gates):
    """Enclose the exact inverse Cholesky by rational forward substitution."""
    R = checked_R(noise)
    ids = np.array(gates)-1
    assert list(gates) == sorted(set(gates)) and set(gates) <= set(ALL)
    L, d = ldl(R[np.ix_(ids, ids)])
    U = []
    for i in range(len(ids)):
        U.append([F(j == i)-sum(L[i][k]*U[k][j] for k in range(i))
                  for j in range(len(ids))])
    a = np.array(U, dtype=float)
    b = np.array(d, dtype=float)[:, None]
    return I(low(a), high(a))/I(low(b), high(b)).sqrt()


def mv(W, x):
    return dot(W, x)


def norm(y):
    return dot(y, y).sqrt()


def polynomial_point(C, z):
    a = I(C)
    for t in z:
        assert abs(t) <= 1
        s = interval((1+F(t))/2)
        for _ in range(4):
            a = (I(1)-s)*a[:-1]+s*a[1:]
        a = a[0]
    return a


@lru_cache(4)
def experiment(key):
    a = quadrature(key)
    return a, timing(a), *model(key)


@lru_cache(300)
def state(key, side, x):
    assert len(x) == 5 and all(abs(t) <= 1 for t in x)
    a, clock, C, v = experiment(key)
    return (polynomial_point(C[side], x),
            fp.state(a, clock, x, side, thickness(key), PROFILES[key][2]))


def differences(key, z, sign=1):
    """Polynomial and direct finite-quadrature feasible pairs, before decorrelation."""
    assert sign in (-1, 0, 1)
    _, _, C, v = experiment(key)
    p0, f0 = state(key, 0, tuple(z[0]))
    p1, f1 = state(key, 1, tuple(z[1]))
    g = (cc.log_gain_endpoint(-1)-cc.log_gain_endpoint(1))*sign
    return p1-p0 + g*I(v), (fp.logratio(f1, f0)+g)*I(v)


def error_radii(key, noise, gates):
    """Subvector-specific comparison; do not assume zero correlation after deletion."""
    src = ROOT/"results"/"finite_check.json" if key == "A" else OUT/f"uniform_{key}.json"
    info = load(src)
    assert info["model_sha256"] == digest(*model(key))
    checked_R(noise)
    values = []
    for side in (0, 1):
        e = info["cases"][side]["upper_by_gate"]
        assert len(e) == 20 and all(x > 0 for x in e)
        a = sum(F(e[i-1])**2 for i in gates)/FLOOR[noise]
        radius = up(float(a)**.5 + 1e-13)
        assert radius**2 >= a
        values.append(radius)
    return values


def power_up(W, point, ids):
    d = norm(mv(W, point[ids]))
    hi = up(float(d.hi))
    return dict(distance=[float(down(float(d.lo))), float(hi)],
                power_upper=float(up(cdf(hi-ZLO, True))))


def support(array, tol=0.000002, scale=cc.SCALE):
    """Cover the box by dyadic subdivisions. No pruning at unevaluated means.

    Corner controls are upper numbers too: 'best' serves only as a stopping
    heuristic, and the largest actual leaf upper control is always returned.
    """
    assert array.dtype == np.int64
    assert int(np.max(abs(array))) < (1 << 53)
    todo = [(array, 0)]
    leaves, maximum, deepest = 0, -10**18, 0
    target = floor(tol*scale)
    endpoints = tuple(slice(None, None, s-1) for s in array.shape)
    best = -10**18
    while todo:
        a, depth = todo.pop()
        high_a = int(a.max())
        best = max(best, int(a[endpoints].max()))
        if high_a <= best+target or depth >= 40 or leaves >= 5000:
            maximum = max(maximum, high_a)
            leaves += 1
            deepest = max(deepest, depth)
            continue
        ix = list(np.unravel_index(a.argmax(), a.shape))
        curves = []
        for k, j in enumerate(ix):
            if 0 < j < a.shape[k]-1:
                q, t = ix.copy(), ix.copy()
                q[k] -= 1
                t[k] += 1
                curves.append((2*high_a-int(a[tuple(q)])-int(a[tuple(t)]), k))
        assert curves
        axis = max(curves)[1]
        if a.shape[axis] == 5:
            # Degree-four scalar projection. Sum first, round upward.
            seq = np.moveaxis(a, axis, 0)
            left, right = [seq[0]], [seq[-1]]
            for _ in range(4):
                seq = (seq[1:]+seq[:-1]+1)//2
                left.append(seq[0])
                right.append(seq[-1])
            children = [np.stack(z, axis=axis) for z in (left, right[::-1])]
        else:
            children = cc.split(a, axis)
        for child in sorted(children, key=np.max):
            todo.append((child, depth+1))
    return F(maximum, scale), dict(cells=leaves, depth=deepest,
                                   upper_numerator=maximum, denominator=scale)
