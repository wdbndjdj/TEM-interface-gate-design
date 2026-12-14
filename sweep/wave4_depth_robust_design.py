"""Model A: pooled-depth minimax brackets and an independent-anchor protocol.

Run: python -B data_work/sweep/wave4_depth_robust_design.py
Audit saved records: append --check.  No work files or caches are required.
The reconstruction is intentionally CPU-intensive (21 S6 Green tables).

Coordinates are two-epoch log differences, not log voltages divided by a
synthetic 60 m reference. For each possible z both hypotheses subtract the
same *true* nominal log signal at z. Only the score is frozen. In particular,
H0 at z_a and H1 at z_b need not have the same reference in a pair bound.
All optimizations are proposals. Size and achievable power use continuous
outer covers; all-test ceilings use feasible, direct finite-quadrature pairs.
"""
import os
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"
sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("The certificate requires assertions; do not use -O.")

import argparse
import csv
import io
import json
import math
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize, brentq
from scipy.special import ndtr, ndtri
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sweep import early_robustness as er
from sweep import design, verify, enclose as enc
from sweep.models import ALL, LATE, INPUT, ROOT, OUT, load
from sweep.enclose import cc, I, dot, fp, up, down, cdf, quantile, interval
import finite_check as fc
import arithmetic as ar
import timing as tm

CSV = OUT / "wave4_depth_robust.csv"
JSON = OUT / "wave4_depth_robust_summary.json"
A0, V = er.A0, er.V
NOISE = ("ind", "emp")
TAGS = {"full": ALL, "late": LATE}
WIDTHS = (0., .5, 1., 2.5, 5.)
OFFSETS = (.1, .25, .5, 1., 2.5, 5.)
LEVELS = (.06, .10, .20)
NZ = 20
Z = ndtri(.95)
Z80 = ndtri(.80)
U = ar.U

ZERO = (0.,)*5


@lru_cache(None)
def cosgrid(n):
    """Cosines of j*pi/n within 2u. Rational bounds, independent of libm."""
    # Machin's identity, alternating tail; only arguments up to pi/2.
    def ataninv(k):
        a = sum(F((-1)**i, (2*i+1)*k**(2*i+1)) for i in range(30))
        return a, a + F(1, 61*k**61)
    a, b = ataninv(5)
    c, d = ataninv(239)
    p, q = 16*a - 4*d, 16*b - 4*c
    pi0 = F("3.141592653589793238462643383279502884")
    assert pi0 < p < q < pi0 + F(1, 10**36)
    assert n % 2 == 0
    v = []
    for j in range(n//2):
        x = j*pi0/n
        t = sum((-1)**i*x**(2*i)/math.factorial(2*i) for i in range(18))
        assert abs(F(float(t))-t)+F(2**36, math.factorial(36))+F(1, 10**36) < 2*U
        v.append(float(t))
    return np.r_[v, 0., -np.array(v)[::-1]]


def cosmat(n, degree):
    k = np.multiply.outer(np.arange(n+1), np.arange(degree+1)) % (2*n)
    return cosgrid(n)[np.minimum(k, 2*n-k)]


def dct(n):
    b = cosmat(n, n).T*(2./n)
    b[[0, -1], :] *= .5
    b[:, [0, -1]] *= .5
    return b


@lru_cache(None)
def clock():
    return fc.timing(A0)


def raw_nodes():
    """S6 at the 21 depth extrema; also enclose irrational node positions."""
    assert er.instrument_hash(A0) == fc.QUAD
    assert er.RISE == 2 and er.DEPTH == (4., 20., 60.)
    assert np.array_equal(A0["rho"], er.RHO)
    with np.errstate(all="raise"):
        h, p, B, P, rf = fc.inputs(A0)
        # Bottom thickness = 39+6*cos(j*pi/20). Approximate cosine error
        # <=2u plus a product and a sum gives relative error < 3u. Inflate
        # only the p3 used in its exponential, not the other reflections.
        r = np.array(p.r, copy=True)
        r[2] = ar.up(r[2]+8*U*ar.mag(p.c[2]))
        setup = h, ar.Ball(p.c, r), B, P, rf
        tables = np.empty((NZ+1,)+(13,)*4+(56,))
        errors = np.empty((NZ+1, 56))
        for j, z in enumerate(cosgrid(NZ)):
            tables[j], errors[j] = fc.nodes(A0, setup, 0, 16., 39.+6.*z, 2.)
            if j in (0, 5, 10, 15, 20):
                print("S6 depth tables:", j+1, "/", NZ+1, flush=True)
        return tables, errors


def applied(matrix, a, axis):
    return np.moveaxis(np.tensordot(matrix, a, axes=(1, axis)), 0, axis)


def cheb2power(n):
    m = np.zeros((n+1, n+1))
    m[0, 0] = m[1, 1] = 1.
    for j in range(2, n+1):
        m[1:, j] = 2*m[:-1, j-1]
        m[:, j] -= m[:, j-2]
    return m


def power_approx(values, order=6):
    """Propose an ordinary monomial polynomial. Certification uses its
    actual binary coefficients, not accuracy of logs, fits or transforms.
    """
    n = len(values)-1
    a = applied(dct(n)[:11], values, 0)
    a = ar.transform(a.swapaxes(0, 5), dct(order), 5).swapaxes(0, 5)
    degree = sum(np.ogrid[tuple(slice(k) for k in a.shape[:-1])])
    a[np.abs(a) < 4.e-13] = 0.
    a[degree > 11] = 0.
    for j, m in enumerate(a.shape[:-1]):
        a = applied(cheb2power(m-1), a, j)
    a[np.abs(a) < 2.e-13] = 0.
    return np.ascontiguousarray(a)


def times_at(nodes):
    t = 0.
    for coeff in clock()[0].c[::-1]:
        t = t*nodes[:, None, None]+coeff
    return t


def propose(tables):
    # Conductivity and timing extrema for degree 6 are a subset of the S6 nodes.
    grid = tables[:, ::2, ::2, ::2, ::2] @ times_at(cosgrid(6)).reshape(-1, 56).T
    grid = grid.reshape((NZ+1,)+(7,)*5+(20,))
    D = grid[NZ//2, 3, 3, 3, 3, 3].copy()
    assert (grid > 0).all()
    return power_approx(np.log(grid/D)), D


def shift_matrix(n, offset, scale):
    """Coefficients in y of (offset+scale*y)^p, p=0,...,n."""
    return np.array([[math.comb(p, k)*offset**(p-k)*scale**k if p >= k else 0.
                      for p in range(n+1)] for k in range(n+1)], dtype=float)


class Poly:
    """Sparse vector-valued polynomial. The first coordinate is (z0-60)/5."""
    def __init__(self, idx, coef):
        self.idx = np.ascontiguousarray(idx, dtype=np.int64)
        self.coef = np.ascontiguousarray(coef)
        self.power = np.arange(int(np.max(self.idx))+1)
        self.index = self.idx.T.copy()
        self.dim = self.idx.shape[1]
        self.axis = np.arange(self.dim)[:, None]

    def evaluate(self, x, jac=False):
        p = x[:, None]**self.power
        a = p[self.axis, self.index]
        if not jac:
            return np.prod(a, axis=0) @ self.coef
        b = np.cumprod(a, axis=0)
        d = p[self.axis, self.index-1]*self.index
        d[1:] *= b[:-1]
        d[:-1] *= np.cumprod(a[::-1], axis=0)[-2::-1]
        return b[-1] @ self.coef, (d @ self.coef).T

    def project(self, matrix):
        return Poly(self.idx, self.coef @ matrix.T)


class Family:
    """One fixed noise scaling and one common nominal denominator per z0."""
    def __init__(self, a, error=None):
        self.error = error
        assert a.shape[0] == 11 and a.shape[-1] == 20
        ids = np.nonzero(np.any(a, axis=(0, -1)))
        q = a[(slice(None), *ids)]
        assert all(k[0] == 0 for k in ids)
        ref = shift_matrix(10, 1./6, 5./6) @ q[:, 0]
        self.p = []
        for i in (0, 1):
            h = applied(shift_matrix(10, (1.-2*i)/6, 5./6), q, 0)
            h[:, 0] -= ref
            h *= V
            j, k = np.nonzero(np.any(h != 0., axis=-1))
            idx = np.column_stack([j]+[t[k] for t in ids])
            self.p.append(Poly(idx, h[j, k]))
        if error is not None:
            # Each depth column has l1 norm (1/6+5/6)^p = 1. Both
            # substitutions, subtraction and multiplication by V use <100u
            # on any path. The 1e-10 per-gate pad below is >10x this bound.
            assert np.max(np.sum(np.abs(q), axis=(0, 1))) < .5
            assert np.max(V) < 150
            self.error = ar.up(error+1.e-10)

    def data(self, noise, tag):
        return Data(self, noise, tag)


def nominal_rule(noise, tag):
    if noise == "ind" and tag == "full":
        return er.baseline_rules()["full"]
    return load(INPUT/f"A-{noise}-{tag}.json")


class Data:
    def __init__(self, family, noise, tag):
        self.family, self.noise, self.tag = family, noise, tag
        self.gates = TAGS[tag]
        self.ids = np.array(self.gates)-1
        self.W = enc.whitener(noise, self.gates)
        self.wh = np.linalg.inv(np.linalg.cholesky(er.R[noise][np.ix_(self.ids, self.ids)]))
        self.mat = self.wh @ np.eye(20)[self.ids]
        self.v = self.mat @ V
        self.g0 = .5*np.log1p(-.005**2)*self.v
        self.dg = .5*design.SPAN*self.v
        self.p = [p.project(self.mat) for p in family.p]
        self.frozen = nominal_rule(noise, tag)

    def signal(self, i, t):
        # t=(relative depth, four conductivities, delay, centred log gain)
        return self.p[i].evaluate(t[:-1])+self.g0+self.dg*t[-1]

    def pair(self, center, half, initial=None, starts=5):
        """Feasible cross-depth pair proposal, not a lower-bound argument."""
        low, high = band(center, half)
        mid, rad = ((low+high)/2-60)/5, (high-low)/10
        def xy(t):
            return np.r_[mid+rad*t[0], t[1:6], t[-1]], np.r_[mid+rad*t[6], t[7:12], -t[-1]]
        def fun(t, jac=False):
            x, y = xy(t)
            if not jac:
                return self.signal(1, y)-self.signal(0, x)
            a, b = [p.evaluate(q[:-1], True)[1] for p, q in zip(self.p, (x, y))]
            a[:, 0] *= rad
            b[:, 0] *= rad
            return np.column_stack((-a, b, -2*self.dg))
        u, v = self.frozen["pair"]
        seeds = [np.r_[0., u, 0., v, 1.], np.r_[-1., u, 1., v, 1.],
                 np.r_[1., u, -1., v, 1.], np.zeros(13)]
        if initial is not None:
            seed = np.r_[initial[0][:6], initial[1][:6], initial[0][6]]
            seed[[0, 6]] = np.clip((seed[[0, 6]]-mid)/max(rad, 1.e-12), -1., 1.)
            seeds.insert(0, seed)
        rng = np.random.default_rng(251120)
        seeds.extend(rng.uniform(-.97, .97, (max(0, starts-len(seeds)), 13)))
        res = min((least_squares(fun, s, jac=lambda t: fun(t, True),
                                 bounds=(-1., 1.), max_nfev=120, gtol=1.e-11,
                                 xtol=1.e-12, ftol=1.e-13) for s in seeds[:starts]),
                  key=lambda r: r.cost)
        t = np.clip(res.x, -1., 1.)
        t[np.abs(t) > 1.-1.e-8] = np.sign(t[np.abs(t) > 1.-1.e-8])
        return np.array(xy(t)), float(np.linalg.norm(fun(t)))


def band(center, half):
    assert 0 <= half <= 5. and 55. <= center-half <= center+half <= 65.
    return center-half, center+half


def mesh(center, half, step=.1):
    # Each side has an even number of subintervals on the full band.
    if not half:
        return np.array([center]), np.array([])
    n = 2*max(1, math.ceil(half/step))
    x = np.linspace(center-half, center+half, n+1)
    return x, (x[:-1]+x[1:])/2


def tensor_grid(poly, depths, nodes):
    # Evaluate from the small axes first; no empty columns for gain.
    shape = np.max(poly.idx, axis=0)+1
    a = np.zeros((*shape, poly.coef.shape[-1]))
    a[tuple(poly.idx.T)] = poly.coef
    for j in range(5, -1, -1):
        x = (depths-60)/5 if not j else nodes
        a = applied(x[:, None]**np.arange(shape[j]), a, j)
    return a.reshape(-1, a.shape[-1])


def training_grid(data, center, half, pair):
    dep = mesh(center, half)[0]
    nodes = np.array([-1., 0., 1.])
    x = np.stack(np.meshgrid((dep-60)/5, *([nodes]*5), indexing="ij"), -1).reshape(-1, 6)
    t = np.vstack([np.c_[x, np.full(len(x), s)] for s in (-1., 1.)])
    grid = []
    for i in (0, 1):
        a = tensor_grid(data.p[i], dep, nodes)+data.g0
        y = np.vstack((a-data.dg, a+data.dg))
        grid.append((np.vstack((pair[i], t)), np.vstack((data.signal(i, pair[i]), y))))
    return grid


def rule_arrays(rule):
    A = np.array(rule["A"])
    l = np.array(rule.get("linear_w", np.zeros(len(A))), dtype=float)
    rows = cc.orthogonal_rows(rule["seed_rows"])
    B = np.array([.5*(u.lo+u.hi) for u in rows])
    return A, l, B, np.array(rule["origin"])


def penalties(q, A, l, sign, k):
    r, w = q[..., 0], q[..., 1:]
    a = w@A
    return sign*(r+np.sum(w*(l-a), -1))+k*np.sum((l-2*a)**2, -1)


def local_max(data, side, rule, k, a, b, x, *, probability=False):
    """Continuous separation oracle; not used as evidence of a global bound."""
    A, l, B, origin = rule_arrays(rule)
    p = data.p[side].project(B)
    h, g = B@(data.g0-origin), B@data.dg
    sign = 1-2*side
    def f(t):
        z, j = p.evaluate(t[:-1], True)
        q = z+h+g*t[-1]
        w = q[1:]
        aw = A@w
        m = q[0]+w@(l-aw)
        d = l-2*aw
        if probability:
            scale = np.sqrt(1.+d@d)
            y = (m-float(rule["threshold"]))/scale
            grad = np.r_[1./scale, d/scale+2*y*(A@d)/scale**2]*sign
            val = y*sign
        else:
            val = sign*m+k*(d@d)
            grad = np.r_[sign, sign*d-4*k*(A@d)]
        return -val, -np.r_[grad@j, grad@g]
    sol = minimize(f, x, method="L-BFGS-B", jac=True, bounds=[(a, b)]+[(-1., 1.)]*6,
                   options=dict(ftol=3.e-14, gtol=1.e-11, maxiter=140))
    return sol.x, -float(sol.fun)


def score_seed(pair, points, rank, rotate=0.):
    m = np.array([x[1][0] for x in points])
    u = m[1]-m[0]
    dist = float(np.linalg.norm(u))
    u /= dist
    x = np.vstack([p[1]-m[i] for i, p in enumerate(points)])
    z = x-np.outer(x@u, u)
    axes = np.linalg.svd(z, full_matrices=False)[2]
    axes *= np.where(axes[:, :1] >= 0, 1., -1.)
    if rotate:
        axes[rank-1] = (axes[rank-1]+rotate*axes[rank])/np.hypot(1., rotate)
    rows = np.vstack((u, axes[:rank]))
    assert np.max(np.abs(rows@rows.T-np.eye(rank+1))) < 1.e-10
    return m, dist, rows


def fit_quadratic(rows, means, pts, k, start=None, tilt=True, cap=.06):
    """Finite convex minimax proposal using exchange and analytic gradients.

    A linear term in the transverse coordinates allows an axial tilt without
    an unstable completion of the square. The proof covers that term too.
    """
    n = len(rows)-1
    ii, jj = np.triu_indices(n)
    m = len(ii)
    basis = np.zeros((m, n, n))
    basis[np.arange(m), ii, jj] = basis[np.arange(m), jj, ii] = .002
    dim = m+n+2
    x = np.zeros(dim) if start is None else start.copy()
    rs = [((p[1]-means[i])@rows.T) for i, p in enumerate(pts)]
    def unpack(v):
        return np.einsum("i,ijk->jk", v[:m], basis), v[m:-2]*.04
    def losses(v):
        A, l = unpack(v)
        return [penalties(q, A, l, 1-2*i, k[i])+2*k[i]*np.sum(A*A) for i, q in enumerate(rs)]
    def objective(v):
        return (v[-2]+v[-1])+1.e-11*v[:-2]@v[:-2], np.r_[2.e-11*v[:-2], 1., 1.]
    bounds = [(-cap/.002, cap/.002)]*m + ([(-10., 10.)] if tilt else [(0., 0.)])*n
    bounds += [(0., None)]*2
    active = [{0}, {0}]
    for turn in range(65):
        vals = losses(x)
        if turn and all(t.max() <= x[-2+i]+2.e-9 for i, t in enumerate(vals)):
            break
        for i, t in enumerate(vals):
            worst = np.argpartition(t, -min(5, len(t)))[-5:]
            active[i].update(int(j) for j in worst if t[j] >= x[-2+i]-1.e-9)
            x[-2+i] = max(0., float(t.max()))
        qs = [r[sorted(a)] for r, a in zip(rs, active)]
        def fun(v, jac=False):
            A, l = unpack(v)
            out = []
            for i, q in enumerate(qs):
                sign, w = 1-2*i, q[:, 1:]
                if not jac:
                    out.append(v[-2+i]-penalties(q, A, l, sign, k[i])-2*k[i]*np.sum(A*A))
                else:
                    d = l-2*w@A
                    H = (4*k[i]*A-w[:, :, None]*(sign*w+4*k[i]*d)[:, None, :])
                    G = np.empty((len(w), dim))
                    G[:, :m] = -np.einsum("pij,qij->pq", H, basis)
                    G[:, m:-2] = -.04*(sign*w+2*k[i]*d)
                    G[:, -2:] = np.eye(2)[i]
                    out.append(G)
            return np.concatenate(out)
        r = minimize(objective, x, jac=True, method="SLSQP", bounds=bounds,
                     constraints=dict(type="ineq", fun=fun, jac=lambda v: fun(v, True)),
                     options=dict(maxiter=180, ftol=2.e-11))
        if not np.all(np.isfinite(r.x)):
            raise ArithmeticError("Nonfinite training proposal")
        x = r.x.copy()
        # The recomputation, not SLSQP's success flag, controls the exchange.
        if all(max(t)-x[-2+i] < 2.e-8 for i, t in enumerate(losses(x))):
            break
        if all(int(np.argmax(t)) in active[i] for i, t in enumerate(losses(x))):
            break
    A, l = unpack(x)
    return A, l, x, rs


def train(data, center, half, pair, rank=5, rotate=0., tilt=True, rounds=10,
          extra=None, k=None):
    pts = training_grid(data, center, half, pair)
    means, dist, rows = score_seed(pair, pts, rank, rotate)
    # Training includes the centred quadratic variance; the independent
    # verification below retains its conditional-normal remainder separately.
    if k is None:
        k = [.83, max(.01, (dist-Z)/2+.005)]
    if extra is not None:
        for i, points in enumerate(extra):
            for x in points:
                pts[i] = (np.vstack((pts[i][0], x)), np.vstack((pts[i][1], data.signal(i, x))))
    current, best = None, None
    lo, hi = ((d-60)/5 for d in band(center, half))
    for turn in range(rounds):
        A, l, current, rs = fit_quadratic(rows, means, pts, k, current, tilt)
        rec = dict(seed_rows=rows.tolist(), A=A.tolist(), linear_w=l.tolist(),
                   origin=means[0].tolist(), gates=list(data.gates), K=list(k),
                   pair=pair.tolist(), training=dict(distance=dist, round=turn, rank=rank,
                                                     rotate=rotate, tilt=tilt))
        losses, gaps = [], []
        for i in (0, 1):
            vals = penalties(rs[i], A, l, 1-2*i, k[i])
            xs = pts[i][0]
            chosen = []
            for j in np.argsort(-vals):
                if all(np.max(abs(xs[j]-x)) > .12 for x in chosen):
                    chosen.append(xs[j])
                if len(chosen) == 4:
                    break
            new = [local_max(data, i, rec, k[i], lo, hi, x) for x in chosen]
            peak = max(value for x, value in new)+i*dist
            losses.append(max(float(vals.max()), peak))
            gaps.append(peak-vals.max())
            for x, val in new:
                if val+i*dist > vals.max()+1.e-8:
                    pts[i] = np.vstack((pts[i][0], x)), np.vstack((pts[i][1], data.signal(i, x)))
        cost = sum(losses)+sum(k)*2*np.sum(A*A)
        rec["training"].update(estimated_loss=losses, penalized_cost=float(cost))
        if best is None or cost < best[0]:
            best = cost, rec
        if max(gaps) < 2.e-8:
            break
    return best[1], pts


# -------- Uniform S6 transfer, adding one continuous thickness variable --------

def interpolation_norm(n, bound):
    """Lebesgue bound for extrema interpolation, using a dyadic real mesh.

    The recurrence's local residual is <8u (all computed T have modulus
    <1.001); the propagation factors are U_j(x), bounded by j+1. Including
    DCT entries and length-21 dots, 1e-8 easily covers the row-sum error.
    Between mesh nodes use sum 2*j^2 as a Lipschitz constant; reflect at 0.
    """
    assert n in (12, 20)
    x = np.arange(65537)/65536.
    a = np.ones((len(x), n+1))
    a[:, 1] = x
    for j in range(2, n+1):
        a[:, j] = 2*x*a[:, j-1]-a[:, j-2]
    assert np.max(abs(a)) < 1.001
    sampled = np.sum(abs(a@dct(n)), axis=1).max()
    proof = sampled+1.e-8+sum(j*j for j in range(1, n+1))/65536.
    assert proof < bound
    return float(proof)


def vandermonde(x, n):
    m = np.ones((len(x), n+1))
    for k in range(n):
        m[:, k+1] = m[:, k]*x
    return m


def ellipses(a):
    """Real and complex modulus bounds on the stored log polynomial."""
    q = np.abs(a).reshape(11, -1, 20)
    d = sum(np.ogrid[tuple(slice(k) for k in a.shape[1:-1])]).ravel()
    # Check radius-10 product ellipses for the five nuisance axes, depth
    # real, and radius 5 for depth, nuisance axes real. No joint extension
    # of both the complex depth and conductivity is being assumed.
    real = q.sum(axis=(0, 1))
    nuisance = q.sum(axis=0).T @ (5.051**d)
    depth = (2.601**np.arange(11)) @ q.sum(axis=1)
    assert real.max() < .239 and nuisance.max() < 1.599 and depth.max() < .599
    # exp(.24)<1.28, exp(1.6)<5, exp(.6)<2. For positive l1 sums use a
    # padding exceeding gamma_(11*7^5); the complex radii also have slack.
    return dict(real=float(real.max()+1.e-8), nuisance=float(nuisance.max()+1.e-8),
                depth=float(depth.max()+1.e-8))


def residuals(tables, D, a, M):
    """Compare real polynomials on 21 x 13^5 nodes, in depth slices.

    S6 THEORY.md gives the timing and gate dot-product allowance. The log
    polynomial is in ordinary powers, with coefficient l1 norm <.4. A power
    has absolute error <=32u (degree <=10, node error <=2u). Six transforms
    cost <6*60u times that norm. The degree-22 exponential Horner residual
    plus rounding is <100u. With the checked gate envelope, 2e-12 per node
    covers all arithmetic before the DCT. The 5-axis DCT (row l1 <=2,
    row error <=128u) acts on the small stored residuals, not the signals.
    At the nominal denominator x=t=0 there is no nuisance interpolation.
    """
    nodes = cosgrid(12)
    b = vandermonde(nodes, 6)
    e = vandermonde(cosgrid(NZ), 10)
    t = times_at(nodes).reshape(-1, 56)
    mass = np.max(abs(tables.reshape(-1, 56)), axis=0)
    assert np.max(np.sum(abs(M.c), axis=0)@mass/D) < 10.
    node_err = np.zeros((NZ+1, 20))
    ref_err = np.zeros_like(node_err)
    for j, g in enumerate(tables):
        p = ar.transform((e[j] @ a.reshape(11, -1)).reshape(a.shape[1:]), b, 5)
        gval = (g.reshape(-1, 56)@t.T).reshape((13,)*5+(20,))/D
        assert np.max(abs(p)) < .4
        y = 1.
        for k in range(22, 0, -1):
            y = 1.+(y*p)*(1./k)
        residual = gval-y
        maxr = np.max(abs(residual))
        assert maxr < 1.e-5
        rc = ar.transform(residual, dct(12), 5)
        coeff_err = 5*(2.000001**4)*128*U*maxr
        node_err[j] = ar.up(1.000000001*(abs(rc.reshape(-1, 20)).sum(0)+coeff_err*13**5))
        ref_err[j] = abs(residual[(6,)*5])
    return node_err, ref_err, mass


def conductivity_tail(a):
    """S6 product ellipses, with the actual high-k top-layer attenuation.

    For sin(theta)<=.903 the admittance sector [0,pi/2+theta] bounds
    |R| and |(p1-Y2)/(p1+Y2)| by sqrt(1.903/.097)<4.5, |r0|<=1.
    Minimizing Re sqrt(k^2+i*omega*sigma) over the sector gives
    Re p1 >= k cos(theta) > .42 k (square the standard real-part
    formula, or minimize at omega*|sigma|/k^2=2 sin(theta)).
    So |q|<=4.5 exp(-3.36 k). Where this is below 1 use the smaller of
    5.5 and 2|q|/(1-|q|) for |R-r0|. A positive partial exponential sum
    bounds the reciprocal decay from below. No change to the S6 ellipses.
    """
    assert (18+1/18)/20 < .903 and .42**2+.903**2 < 1 and 1.903/.097 < 4.5**2
    x = 3.35*a["k"]
    s = 1.
    for j in range(24, 0, -1):
        s = 1.+x*s/j
    q = ar.up(4.5/s)
    amp = np.full_like(q, 5.5)
    small = q < .7
    amp[small] = ar.up(2*q[small]/(1.-q[small]))
    m = 20*a["H"]*abs(a["foot"]).sum()+abs(a["d"])*abs(a["sin"]).sum()*(amp@abs(a["b"]))
    tail = ar.up(ar.analytic_tail(4, 18.)*m)
    assert np.all(tail <= fc.analytic(a))
    return tail


def certify_forward(raw, a, D):
    """Uniform, continuous-z finite-quadrature comparison for 53--65 m.

    The order of interpolation matters. First bound G-I_c G uniformly at
    real depth by the paper's four-conductivity estimate. At *real* c
    nodes extend the third thickness h=39+6y on the radius-9 ellipse.
    min(Re h-|Im h|)=39-3 sqrt(2(9^2+9^-2))>0. Since arg p3 in [0,pi/4],
    |exp(-2 p3 h)|<=1. For the lower contact |r34|<=1/3: |p3+p4|^2
    >= omega_mu (sqrt(sigma3)+sqrt(sigma4))^2 and sigma4/sigma3<4.
    Thus |arg Y3|<=pi/4+2 atan(1/3)<pi/2 for Y3=p3(1-q)/(1+q).
    Positive real admittance propagates through the two real upper layers
    by the energy identity; no poles occur and |R|<=1. Continue Im by
    conjugate reflection as in THEORY.md. Only the reflected difference
    depends on h. The factor 2 below bounds both reflections. Amplify
    this univariate depth tail by L_c^4 and node errors by L_c^4 L_z.
    The two-dimensional interpolation orders commute for the final array.
    """
    assert NZ == 20 and 39**2 > 18*(81+F(1, 81))
    assert 1 < er.RHO[2]*.9/(er.RHO[3]*1.1) < er.RHO[2]*1.1/(er.RHO[3]*.9) < 4
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        L, H = 2.55, 2.912
        norm_check = [interpolation_norm(n, v) for n, v in [(12, L), (NZ, H)]]
        limits = ellipses(a)
        tables, errors = raw
        M, end, extra = clock()
        ng, ref, mass = residuals(tables, D, a, M)
        eg = errors.max(axis=0)
        dc = conductivity_tail(A0)
        spatial = 2*abs(A0["d"])*abs(A0["b"]).sum()*abs(A0["sin"]).sum()
        dz = ar.up(spatial*4/(ar.power(9., NZ+1)*(1.-1./9.)))
        gerr = ar.up(dc+L**4*(dz+H*eg))
        supg = ar.up(H*L**4*mass+gerr)
        jump = ar.up(H*tm.jump_bound(tables, gerr, extra))
        m, s = ar.up(abs(M.c).sum(0)), ar.up(M.r.sum(0)+end)
        # Depth interpolation of exp(P) after its nuisance comparison on
        # each depth slice. Interpolating the slice mismatch costs H, not
        # a new nuisance Lebesgue multiplier on its DCT l1 norm.
        et = ar.up(2.*4./(ar.power(5., NZ+1)*(1.-1./5.)))
        parts = dict(residual=H*ng.max(0), arithmetic=np.full(20, H*L**5*2.e-12),
                     exponential=np.full(20, H*5*ar.analytic_tail(5, 10.)+et),
                     green_c=(m@dc)/D, green_depth=(m@(L**4*dz))/D,
                     green_nodes=(m@(L**4*H*eg))/D,
                     timing=(s@supg)/D, crossings=jump/D)
        val = ar.up(sum(parts.values()))
        # At t=0 no timing tail, branch crossing, or conductivity error.
        base = ar.up(H*(ref.max(0)+2.e-12)+et+
                     (abs(M.c[0])@(dz+H*eg)+M.r[0]@(H*mass+dz+H*eg))/D)
        assert min(D) > 0. and max(val.max(), base.max()) < 1.e-4
        # F/D >= exp(-.24)-E > 0. Bound |log(1+e)| by |e|/(1-|e|).
        error = ar.up(V*(1.28*val/(1.-1.28*val)+1.28*base/(1.-1.28*base)))
        assert np.linalg.norm(error) < .001
    family = Family(a, error)
    return family, dict(depth_interval_m=[53, 65], degrees=[20, 12, 12, 12, 12, 12],
                        surrogate=[10, 6, 6, 6, 6, 6], reference_m=59, reference=D.tolist(),
                        lebesgue_check=norm_check, log_modulus=limits,
                        surrogate_sha256=sha256(a.astype("<f8").tobytes()).hexdigest(),
                        residual_per_depth_max=ng.max(1).tolist(), knot_crossings=len(extra[1]),
                        numerator_components_norm_before_log={k: fc.norm(v*V) for k, v in parts.items()},
                        numerator_before_log=val.tolist(), reference_before_log=base.tolist(),
                        upper_by_gate=family.error.tolist(), radius_ind=fc.norm(family.error))


# ---------------- Global signed quadratic loss on a seven-box ----------------

@lru_cache(None)
def bernstein(n):
    """Power coefficients on [-1,1] -> degree-n Bernstein controls.

    E[product of p draws of +/-1 without replacement] gives the column;
    every entry has modulus <=1. One rounded exact integer ratio per entry.
    """
    def C(a, b):
        return math.comb(a, b) if 0 <= b <= a else 0
    return np.array([[sum((-1)**(p-k)*C(j, k)*C(n-j, p-k) for k in range(p+1))
                      / math.comb(n, p) for p in range(n+1)] for j in range(n+1)])


@lru_cache(None)
def splitter(n):
    b = np.zeros((n+1, n+1))
    for j in range(n+1):
        b[j, :j+1] = [math.comb(j, k)/2**j for k in range(j+1)]
    return b, b[::-1, ::-1].copy()


def reduce_axes(a, axes, lo, hi):
    """An endpoint dominating every parallel control eliminates that axis."""
    axes = list(axes)
    for k in reversed(range(len(axes))):
        b = np.moveaxis(a, k, 0)
        if len(b) == 1 or np.all(b[0] >= b[1:]):
            a = b[0]
            hi[axes[k]] = lo[axes[k]]
            axes.pop(k)
        elif np.all(b[-1] >= b[:-1]):
            a = b[-1]
            lo[axes[k]] = hi[axes[k]]
            axes.pop(k)
    return np.ascontiguousarray(a) if axes else np.asarray(a), tuple(axes)


def cover(a, left, right, tol=2.e-7, limit=2500):
    """Upper bound, diagnostic argmax and unresolved hull width.

    Numerical comparisons only choose splits and the stopping time. Return
    the largest surviving *upper* control, including all pruned leaves.
    Splits are convex dyadic averages. At most 80 successive length-23
    dots on values <1000 cost <5e-10; include 2e-9 even on an early exit.
    """
    import heapq
    assert a.ndim == 7 and max(a.shape) <= 23 and np.max(abs(a)) < 999.
    queue = []
    count = 0
    best = -np.inf
    best_x = None
    def add(v, axes, low, high, depth):
        nonlocal count, best, best_x
        count += 1
        if v.max() <= best:
            return
        if depth <= 8 or not depth % 3:
            v, axes = reduce_axes(v, axes, low, high)
        corner = v[tuple(slice(None, None, max(1, k-1)) for k in v.shape)]
        value = float(corner.max())
        if value > best:
            best = value
            best_x = low.copy()
            if axes:
                which = np.unravel_index(corner.argmax(), corner.shape)
                for ax, t in zip(axes, which):
                    if t:
                        best_x[ax] = high[ax]
        peak = float(v.max())
        if peak > best:
            heapq.heappush(queue, (-peak, count, depth, v, axes, low, high))
    add(a, tuple(range(7)), np.r_[left, -np.ones(6)], np.r_[right, np.ones(6)], 0)
    while queue and count < limit:
        val, _, depth, x, axes, lo, hi = queue[0]
        if -val <= best+tol or depth >= 80:
            break
        heapq.heappop(queue)
        loc = list(np.unravel_index(x.argmax(), x.shape))
        candidates = []
        for j, p in enumerate(loc):
            if 0 < p < x.shape[j]-1:
                loc[j] -= 1
                l = x[tuple(loc)]
                loc[j] += 2
                r = x[tuple(loc)]
                loc[j] -= 1
                candidates.append((-2*val-l-r, j))
        assert candidates
        j = max(candidates)[1]
        ax = axes[j]
        mid = .5*(lo[ax]+hi[ax])
        for pos, split in enumerate(splitter(x.shape[j]-1)):
            c, d = lo.copy(), hi.copy()
            (c if pos else d)[ax] = mid
            add(applied(split, x, j), axes, c, d, depth+1)
    peak = max(best, -queue[0][0]) if queue else best
    assert np.isfinite(peak) and best_x is not None
    return peak+2.e-9, best_x, dict(nodes=count, hull_gap=float(peak-best))


def projected(data, rec, side):
    """Projection of sparse means including both *log* gain endpoints."""
    p = data.family.p[side]
    rows = list(verify.projected_rows(rec["seed_rows"], data.W))
    ids = data.ids
    S = np.asarray(rec["origin"])
    left, right = [], []
    for row, u in rows:
        point = dot(I(p.coef[:, ids]), u)
        g = dot(I(V[ids]), u)
        ends = [cc.log_gain_endpoint(j)*g for j in (-1, 1)]
        offset = (ends[0]+ends[1])*.5
        z = offset-dot(I(S), row)
        span = (ends[1]-ends[0])*.5
        left.append(np.r_[point.lo, z.lo, span.lo])
        right.append(np.r_[point.hi, z.hi, span.hi])
    l, h = np.array(left).T, np.array(right).T
    c = .5*(l+h)
    rad = np.maximum(h-c, c-l).sum(0)
    erow = np.array([np.maximum(abs(u.lo), abs(u.hi)) for _, u in rows])
    err = (rad+erow@data.family.error[ids])*1.00000001+1.e-14
    indices = np.zeros((len(c), 7), dtype=int)
    indices[:-2, :-1] = p.idx
    indices[-1, -1] = 1
    return indices, c, err


def polynomial_product(idx, L, R, lin, order=14):
    """Return sparse coefficients of lin + L.R with an l1 error bound.

    Ordinary monomials have modulus <=1. Group by total degree, and use
    absolute envelopes for discarded products. A summation bin has at most
    2*N contributions: a left exponent fixes its partner, with at most one
    doubled constant. The 1e-10 envelope covers gamma_(2*N), the projections
    onto A (rank<=14), products, transforms and relative summation errors.
    """
    deg = idx.sum(1)
    assert max(deg) <= 11 and len(idx) < 20000 and L.shape[1] <= 28
    shape = 2*idx.max(0)+1
    key = np.ravel_multi_index(idx.T, tuple(shape))
    perm = np.argsort(deg)
    key, deg, L, R, lin = (x[perm] for x in (key, deg, L, R, lin))
    end = np.searchsorted(deg, np.arange(12), side="right")
    count = sum(int(end[min(11, order-k)])*int(z) for k, z in enumerate(np.diff(np.r_[0, end])))
    codes = np.empty(count+len(key), dtype=np.int32)
    terms = np.empty(len(codes))
    codes[:len(key)], terms[:len(key)] = key, lin
    tail, base, offset = 0., 0, len(key)
    for k, stop in enumerate(end):
        j = end[min(11, order-k)]
        finish = offset+(stop-base)*j
        codes[offset:finish] = (key[base:stop, None]+key[None, :j]).ravel()
        terms[offset:finish] = (L[base:stop]@R[:j].T).ravel()
        tail += np.abs(L[base:stop]).sum(0)@np.abs(R[j:]).sum(0)
        base, offset = stop, finish
    assert offset == len(terms) and math.prod(map(int, shape)) < 2**30
    q = np.bincount(codes, terms)
    nonzero = np.flatnonzero(q)
    a = q[nonzero]
    sub = np.array(np.unravel_index(nonzero, tuple(shape))).T
    return sub, a, float(tail*1.00000001)


def compact(sub, coef, tol=3.e-7):
    """Drop small high-degree tails only after bounding their absolute sum."""
    top = []
    for j in range(7):
        size = np.bincount(sub[:, j], weights=abs(coef))
        k = len(size)-1
        while k > 1 and size[k:].sum() < tol/7:
            k -= 1
        top.append(k)
    keep = (sub <= top).all(axis=1)
    z = np.zeros(tuple(k+1 for k in top))
    z[tuple(sub[keep].T)] = coef[keep]
    return z, float(abs(coef[~keep]).sum()*1.00000001)


class Surface:
    """Envelope of sign*(r+l'w-w'Aw) + k*||l-2Aw||^2 on sub-bands.

    The polynomial part and its error are kept separate. The green and log
    comparisons enter once through the componentwise projection intervals,
    not through a transfer radius for a different reference depth.
    """
    def __init__(self, data, rec, side, k=None, tol=3.e-7):
        idx, q, e = projected(data, rec, side)
        A, l = np.array(rec["A"]), np.array(rec.get("linear_w", np.zeros(len(rec["A"]))))
        assert np.array_equal(A, A.T) and len(A) <= 14
        w = q[:, 1:]
        aw = w@A
        d = -2*aw
        d[-2] += l
        sign = 1-2*side
        self.f = up(float(enc.norm(I(A.ravel())).hi), 14)
        # Absolute forward and projection errors in the two loss terms.
        ew = e[1:]
        u = np.abs(A)@ew
        dm = np.abs(d).sum(0)+1.e-11
        e0 = e[0]+ew@(dm+u)
        e1 = 4*u@(dm+u)
        self.xmax = float(1.00000001*np.sum((dm+2*u)**2)+1.e-10)
        wmax = abs(w).sum(0)
        vmax = abs(l)+2*abs(A)@wmax
        mag = 1.+abs(q[:, 0]).sum()+wmax@vmax+vmax@vmax
        assert mag < 5000 and max(e) < .1
        self.errors = []
        self.coeff = []
        self.k = k
        modes = [(1., 0.), (0., 1.)] if k is None else [(1., float(k))]
        for m, v in modes:
            L = np.hstack((w, d)) if m and v else w if m else d
            R = np.hstack((-sign*aw, v*d)) if m and v else -sign*aw if m else d
            lin = m*sign*(q[:, 0]+w@l)
            sub, a, discarded = polynomial_product(idx, L, R, lin)
            c, dropped = compact(sub, a, tol)
            # All remaining transfers are direct linear maps with entries
            # <=1, not differences of high-degree Chebyshev coefficients.
            assert abs(c).sum() < 990.
            for j in range(1, 7):
                c = applied(bernstein(c.shape[j]-1), c, j)
            self.coeff.append(c)
            self.errors.append(dict(projected=float(1.00000001*(m*e0+abs(v)*e1)),
                                    product_tail=discarded, reduction=dropped,
                                    rounding=float(1.e-10*mag*(1.+abs(v)))))
        if k is None:
            shape = np.max([c.shape for c in self.coeff], axis=0)
            for i, c in enumerate(self.coeff):
                # Degree-elevate Bernstein axes; first (depth) is in powers.
                c = np.pad(c, [(0, shape[0]-len(c))]+[(0, 0)]*6)
                for j in range(1, 7):
                    while c.shape[j] < shape[j]:
                        n = c.shape[j]
                        h = np.arange(n+1)/n
                        a = np.eye(n+1, n)*(1-h[:, None])+np.eye(n+1, n, -1)*h[:, None]
                        c = applied(a, c, j)
                self.coeff[i] = c

    def over(self, center, half, k=None, tol=2.e-7, limit=2500):
        band(center, half)
        assert (self.k is None) == (k is not None)
        c = self.coeff[0]
        error = sum(self.errors[0].values())
        if k is not None:
            c = c+k*self.coeff[1]
            error += abs(k)*sum(self.errors[1].values())
        y, h = (center-60)/5, half/5
        if not half:
            root = (y**np.arange(len(c))) @ c.reshape(len(c), -1)
            root = root.reshape((1,)+c.shape[1:])
        else:
            if y == 0.:
                b = c*(h**np.arange(len(c))).reshape((-1,)+(1,)*6)
            else:
                b = applied(shift_matrix(len(c)-1, y, h), c, 0)
            # Drop tiny remaining depth degrees on small sub-bands.
            while len(b) > 2 and np.max(abs(b[-1])) < 1.e-9:
                error += float(np.max(abs(b[-1])))*1.00000001
                b = b[:-1]
            root = applied(bernstein(len(b)-1), b, 0)
        val, point, info = cover(root, y-h, y+h, tol, limit)
        # Guard decimal-to-binary endpoints (<2e-14 in y incl. centring),
        # powers and depth transforms on the checked degree/magnitude range.
        error += 2.e-9
        val = up(float(val+error), 12)
        info.update(upper=float(val), error=float(error), point=point.tolist())
        return val, info


# ---------------------- Probabilities and feasible pairs ----------------------

@lru_cache(maxsize=8192)
def direct_state(z, side, x):
    assert F(z)-20 == F(z-20) and F(z)-20-2*side == F(z-20-2*side)
    return fp.state(A0, clock(), x, side, (4., 16., z-20.), 2.)


def inward_depth(y, center, half):
    lo, hi = F(str(center))-F(str(half)), F(str(center))+F(str(half))
    if lo == hi:
        # All point checks with nonbinary depth use the exactly stated
        # binary64 abscissa; band witnesses are always rounded *inward*.
        return float(lo)
    z = float(np.clip(60.+5.*y, float(lo), float(hi)))
    if F(z) < lo:
        z = float(np.nextafter(z, np.inf))
    if F(z) > hi:
        z = float(np.nextafter(z, -np.inf))
    assert lo <= F(z) <= hi
    return z


def direct_mean(t, i, center, half):
    z = inward_depth(t[0], center, half)
    x = tuple(map(float, np.clip(t[1:-1], -1., 1.)))
    a = direct_state(z, i, x)
    ref = direct_state(z, 0, ZERO)
    u = F(float(np.clip(t[-1], -1., 1.)))
    gain = cc.log_gain_endpoint(1)*((1+u)/2)+cc.log_gain_endpoint(-1)*((1-u)/2)
    return (fp.logratio(a, ref)+gain)*I(V), dict(z0_m=z, x=list(x), gain_coordinate=float(u))


def direct_upper(data, pair, center, half):
    (m0, x0), (m1, x1) = [direct_mean(t, i, center, half) for i, t in enumerate(pair)]
    bounds = enc.power_up(data.W, m1-m0, data.ids)
    return dict(null=x0, rise=x1, **bounds)


def second(f):
    return up(F(".242")*f*f, 14)


def slope(b, f, xmax=None, safety=5):
    """Sufficient k for E[Phi] <= Phi(-b)+.242*f^2; see margin().

    For b<0 a chord on the entire certified variance range is sufficient.
    """
    assert f <= F(".02")
    c = b/2 if b >= 0 else F(0)
    if xmax is not None and b < 0:
        root = up(math.sqrt(1.+xmax)+1.e-11)
        assert root**2 >= 1+F(xmax)
        c = b/(1+root)
    return up(c+safety*f, 12)


def margin(b, k, f, xmax=None, safety=5):
    """Rigorous moment bound for the declared quadratic test.

    Condition on transverse N(0,I) noise E. A signed tail is the expectation
    of Phi(v+d'E +/- (E'AE-tr A)), with x=d'd. Taylor's quadratic remainder
    is <= .242||A||_F^2. Twice integrating by parts in E bounds the first
    correction by .4*f*x/(1+x)^(3/2): the expected Gaussian density second
    derivative has modulus at most .4/(1+x)^(3/2). For v<=-b-kx and
    k>=b/(1+sqrt(1+x))+c*f, the argument of the leading normal CDF is
    <= -b-c*f*x/sqrt(1+x). Use just c*f*x/(1+x)^(3/2) of that slack.
    x/(1+x)^(3/2)<.385. With f<=.02, c=5 and |b|<=1.69, phi>.08 on
    this short segment. For a stricter alpha use c=8, |b|<=1.95, phi>.05.
    These margins absorb the first correction without assuming independence
    of the linear and quadratic terms in E. The axial coordinate IS
    independent, by Gram-Schmidt after marginal whitening.
    """
    assert 0 <= f <= F(".02") and safety in (5, 8)
    c = k-safety*f
    cap = 2*c
    if c < 0:
        assert xmax is not None
        root = up(math.sqrt(1.+xmax)+1.e-11)
        assert root**2 >= 1+F(xmax)
        cap = (1+root)*c
    limit = F("1.69") if safety == 5 else F("1.95")
    r = min(b, cap, limit)
    assert -limit <= r
    return r


def calibrate(a, b, k0, k1, f, alpha=F(".05"), safety=5):
    rem = second(f)
    q = quantile(1-alpha+rem, True)
    assert q == margin(q, k0, f, safety=safety)
    t = up(q+a, 13)
    y = margin(-t-b, k1, f, safety=safety)
    power = down(cdf(y, False)-rem)
    size = up(cdf(-margin(t-a, k0, f, safety=safety), True)+rem)
    assert 0 < power < 1 and size <= alpha
    return dict(Q=float(power), size_upper=float(size), threshold=f"{float(t):.13f}",
                margins=[float(q), float(y)], remainder=float(rem))


def dec_k(k):
    # K is a verification multiplier, not a coefficient of the score.
    t = up(k, 10)
    return F(float(t)+1.e-13)


def grid_audit(point_losses, k0, k1, params, f):
    t = F(params["threshold"])
    out = {}
    for key, points in point_losses.items():
        batch = []
        for z, m0, m1 in points:
            r0 = margin(t-m0, k0, f)
            r1 = margin(-t-m1, k1, f)
            batch.append(dict(z0_m=float(z), size_upper=float(up(cdf(-r0, True)+second(f))),
                              power_lower=float(down(cdf(r1, False)-second(f)))))
        out[key] = batch
    # Both singleton and joint covers enter the very same threshold.
    pts = out["grid"]+out["midpoints"]
    out.update(max_size_upper=max(r["size_upper"] for r in pts),
               min_power_lower=min(r["power_lower"] for r in pts))
    return out


def certify_score(data, rec, center, half, *, grid=False, alpha=F(".05"), tight=False):
    f = up(float(enc.norm(I(np.ravel(rec["A"]))).hi), 14)
    safe = 5 if alpha >= F(".05") else 8
    q = quantile(1-alpha+second(f), True)
    d = F(str(rec["training"]["distance"]))
    ks = [dec_k(slope(q, f, safety=safe)), dec_k(slope(d-q+F(".00005"), f, safety=safe))]
    tol = 2.e-8 if tight else 3.e-7
    surfaces = [Surface(data, rec, i, k, tol=tol) for i, k in enumerate(ks)]
    peak, info = zip(*(s.over(center, half, tol=tol) for s in surfaces))
    if grid:
        point_losses = {}
        for key, depths in zip(("grid", "midpoints"), mesh(center, half)):
            point_losses[key] = [(float(z), *(s.over(float(z), 0.)[0] for s in surfaces))
                                 for z in depths]
        # Independently terminated singleton covers may differ at the hull
        # tolerance scale. Include all of them as well as the joint box.
        all_losses = point_losses["grid"]+point_losses["midpoints"]
        peak = [max(m, max(x[i+1] for x in all_losses)) for i, m in enumerate(peak)]
    op = calibrate(*peak, *ks, f, alpha, safe)
    for s, z, k in zip(surfaces, info, ks):
        z.update(components=s.errors[0], variance_upper=s.xmax, K=float(k))
    details = dict(**op, cover=list(info), envelopes_used=list(map(float, peak)), frobenius_upper=float(f))
    if grid:
        assert safe == 5
        details["depth_check"] = grid_audit(point_losses, *ks, op, f)
        assert details["depth_check"]["max_size_upper"] <= .05
        assert details["depth_check"]["min_power_lower"] >= op["Q"]
    return details


def score_record(data, rec, cert):
    return dict(gates=list(data.gates), noise=data.noise,
                origin=rec["origin"], seed_rows=rec["seed_rows"], A=rec["A"],
                linear_w=rec.get("linear_w", [0.]*len(rec["A"])), threshold=cert["threshold"])


def improve(data, center, half, pts, current, max_rounds=8, tight=False):
    """Retain local cuts and add the remaining continuous extremizers."""
    A, l, axes, origin = rule_arrays(current)
    base_size = 1+len(mesh(center, half)[0])*2*3**5
    for i, (x, y) in enumerate(pts):
        # All depths were in the original exchange. Keep its active face
        # and every non-grid cut. Only the full box proof can accept a rule.
        q = (y[:base_size]-origin)@axes.T
        vals = penalties(q, A, l, 1-2*i, current["K"][i])
        keep = np.unique(np.r_[0, np.argsort(-vals)[:1200], np.arange(base_size, len(x))])
        pts[i] = (x[keep], y[keep])
    means = np.array([p[1][0] for p in pts])
    rows = np.array(current["seed_rows"])
    dist = np.linalg.norm(means[1]-means[0])
    k = current["K"]
    best, start = None, None
    for j in range(max_rounds+1):
        cert = certify_score(data, current, center, half, tight=tight)
        if best is None or cert["Q"] > best[0]["Q"]:
            best = cert, current
        gaps = []
        for i, c in enumerate(cert["cover"]):
            x = np.array(c["point"])
            lo, hi = (center-half-60.)/5, (center+half-60.)/5
            x, peak = local_max(data, i, current, k[i], lo, hi, x)
            pts[i] = (np.vstack((pts[i][0], x)), np.vstack((pts[i][1], data.signal(i, x))))
            gaps.append(float(peak+i*dist))
        if sum(gaps) <= (1.e-7 if tight else 1.e-6) or j == max_rounds:
            break
        A, l, start, vals = fit_quadratic(rows, means, pts, k, start)
        slacks = [float(max(penalties(r, A, l, 1-2*i, k[i]))) for i, r in enumerate(vals)]
        current = dict(current, A=A.tolist(), linear_w=l.tolist(),
                       training=dict(current["training"], refinement=j+1, final_grid_loss=slacks))
        if j > 1 and sum(gaps)-sum(slacks) < 2.e-8:
            break
    return best


def pooled(data, center, half, *, grid=True, tight=False, rank=None, pair=None):
    if pair is None:
        pair, _ = data.pair(center, half, starts=8)
    upper = direct_upper(data, pair, center, half)
    if rank is None:
        rank = 5 if half <= 1.01 else 7 if half < 4. else 8
    k = [.85, .025] if half >= 4. else None
    rec, pts = train(data, center, half, pair, rank=rank, rounds=9, k=k)
    # Full Bernstein separation after the cheaper finite proposal stage.
    cert, rec = improve(data, center, half, pts, rec, 8 if half < 4 else 20, tight)
    if grid:
        cert = certify_score(data, rec, center, half, grid=True, tight=tight)
    assert 0 < cert["Q"] <= upper["power_upper"] < 1
    return dict(**cert, U=upper["power_upper"], witness=upper, training=rec["training"],
                rule=score_record(data, rec, cert))


def refine_wide(data, h, base):
    """For the broader bands, re-exchange a higher-rank proposal if the
    certified gap still exceeds .01 percentage point. Both proposals are
    selected on the design model, never on a measured test statistic.
    """
    if h < 2.5 or base["U"]-base["Q"] <= 1.e-4:
        return base
    initial = base["training"]["rank"]
    best, attempts = base, []
    pair = np.array([[ (x["z0_m"]-60.)/5, *x["x"], x["gain_coordinate"] ]
                     for x in [base["witness"]["null"], base["witness"]["rise"]]])
    for r in (initial+1, initial+2):
        rec, points = train(data, 60., h, pair, rank=r, rounds=9, k=[.85, .025])
        cert, rec = improve(data, 60., h, points, rec, max_rounds=24)
        attempts.append(dict(rank=r, joint_Q=cert["Q"]))
        if cert["Q"] > best["Q"]:
            cert = certify_score(data, rec, 60., h, grid=True)
            if cert["Q"] > best["Q"]:
                best = dict(**cert, U=base["U"], witness=base["witness"], training=rec["training"],
                            rule=score_record(data, rec, cert))
        if best["U"]-best["Q"] <= 1.e-4:
            break
    return dict(best, refinement=dict(initial_Q=base["Q"], initial_rank=initial, trials=attempts))


def baseline():
    """Recompute both published scores, including the special ind/full proof."""
    exp = er.Experiment()
    rows, checks = {}, {}
    for n, published in zip(NOISE, (.8028, .9074)):
        rows[n] = {}
        for tag in TAGS:
            data = er.Fit(exp, n, tag)
            case, rec = data.solve(need_linear=False)
            rows[n][tag] = dict(**{k: case[k] for k in ("Q", "U", "threshold")}, size_upper=.05,
                                transfer=case["delta"], rule=score_record(data, rec, case))
        ref = er.reference(n)
        diffs = {f"{tag}_{k}": 100*abs(rows[n][tag][k]-ref[f"{tag}_{k}"])
                 for tag in TAGS for k in ("Q", "U")}
        diffs["vs_requested_full_Q"] = 100*abs(rows[n]["full"]["Q"]-published)
        assert max(diffs.values()) < .02
        checks[n] = dict(reference=ref, absolute_errors_pp=diffs)
    return rows, checks


def density(x):
    """Outward standard-normal density on |x|<=5, by scaling and squaring."""
    y = -(x*x)*.125
    assert y.lo > -4 and y.hi <= 4
    p = I(1.)
    for j in range(52, 0, -1):
        p = I(1.)+p*y/j
    assert 55*4**53*10**25 < math.factorial(53)
    p = p+I(-1.e-25, 1.e-25)
    p = p*p
    return (p*p)*I(cc.low(float(cc.PREF_LO)), cc.high(float(cc.PREF_HI)))


def sharp_rejection(mu, data, rule):
    """Two-sided rejection probability for a specific feasible mean.

    A second-order Hermite expansion in the *centred* quadratic noise gives
    narrower point bounds than the one-sided uniform envelope. For
    a=l-2Aw, x=a'a, s=sqrt(1+x), g=(m-t)/s, T=a'Aa, B=a'A^2a:
    E[Q h] = T E[h'']; E[Q^2 h] = T^2 E[h'''']+4B E[h'']+2f^2 E[h],
    by Gaussian integration by parts, Q=E'AE-tr A. Since E Q^4<=60 f^4,
    E|Q|^3<=sqrt(120) f^3, and sup|Phi'''|<.4, remainder <=.734 f^3.
    """
    rows = list(verify.projected_rows(rule["seed_rows"], data.W))
    r = cc.stack(dot(mu[data.ids], u)-dot(I(rule["origin"]), v) for v, u in rows)
    A = I(rule["A"])
    w = r[1:]
    l = I(rule.get("linear_w", np.zeros(len(w.lo))))
    aw = dot(A, w)
    a = l-aw*2
    s = (I(1.)+dot(a, a)).sqrt()
    g = (r[0]+dot(w, l-aw)-interval(F(rule["threshold"])))/s
    da = dot(A, a)
    T, B = dot(a, da), dot(da, da)
    f2 = dot(I(np.ravel(rule["A"])), I(np.ravel(rule["A"])))
    z = g*g
    s2 = s*s
    corr = (-(T*(z-1.)/(s2*s)) +
            (T*T*g*(-z*z+z*10.-15.)/(s2*s2*s2)
             + B*4.*g*(I(3.)-z)/(s2*s2) - f2*2.*g/s2)*.5)*density(g)
    f = up(float(f2.sqrt().hi), 14)
    rad = F(".734")*f**3
    lo = down(cdf(F(float(g.lo)), False)+F(float(corr.lo))-rad)
    hi = up(cdf(F(float(g.hi)), True)+F(float(corr.hi))+rad)
    assert 0 < lo <= hi < 1
    return [float(lo), float(hi)]


class Frozen:
    def __init__(self, data, original):
        self.data, self.rec = data, original["rule"]
        self.t = F(self.rec["threshold"])
        self.surface = Surface(data, self.rec, 0, tol=2.e-8)
        self.f = self.surface.f
        self.rem = second(self.f)

    def upper(self, c, h):
        # Iterate only to propose a sharp slope. Every individual slope is
        # valid after capping its margin; use the strongest entire-box bound.
        initial = 1.645-.6*max(abs(c-60), h)
        k = dec_k(slope(F(initial), self.f, self.surface.xmax))
        best = None
        for _ in range(5):
            loss, info = self.surface.over(c, h, float(k), tol=3.e-8)
            raw = self.t-loss
            m = margin(raw, k, self.f, self.surface.xmax)
            if best is None or m > best[0]:
                best = m, info
            nxt = dec_k(slope(raw, self.f, self.surface.xmax))
            if 0 <= k-nxt < 3.e-6 or abs(k-nxt) < 1.e-8:
                break
            k = nxt
        return float(up(cdf(-best[0], True)+self.rem)), best[1]

    def witness(self, h, point, direction=None):
        if direction is None:
            a, b = -h/5, h/5
        else:
            a = b = direction*h/5
        x = np.array(point)
        x[0] = np.clip(x[0], a, b)
        x, _ = local_max(self.data, 0, self.rec, 0., a, b, x, probability=True)
        m, desc = direct_mean(x, 0, 60., h)
        return dict(**desc, rejection=sharp_rejection(m, self.data, self.rec))

    def point(self, h):
        worst, cert = self.upper(60., h)
        result = {}
        candidates = []
        for sign, name in ((-1, "shallow"), (1, "deep")):
            if not h and candidates:
                hi, witness = worst, candidates[0]
            else:
                hi, z = self.upper(60.+sign*h, 0.) if h else (worst, cert)
                witness = self.witness(h, z["point"], sign)
            candidates.append(witness)
            result[name+"_lower"] = witness["rejection"][0]
            result[name+"_upper"] = hi
            assert witness["rejection"][0] <= hi
        if abs(abs(cert["point"][0])*5-h) > 1.e-7:
            candidates.append(self.witness(h, cert["point"]))
        adv = max(candidates, key=lambda r: r["rejection"][0])
        result.update(size_lower=adv["rejection"][0], size_upper=worst,
                      adverse_z0_m=adv["z0_m"])
        assert 0 < result["size_lower"] <= worst < 1
        return result, dict(witnesses=candidates, continuous_cover=cert)

    def crossing(self, p):
        """Nested-band crossing: certified safe left, direct violation right.

        No monotonicity of either one-sided transfer curve is assumed.
        """
        target = F(str(p))
        b = quantile(1-target+self.rem, True)
        k = dec_k(slope(b, self.f))
        def fun(h, detail=False):
            val, info = self.surface.over(60., h, float(k), tol=1.e-8)
            return (val, info) if detail else float(self.t-val-b)
        root = brentq(fun, 0., 5., xtol=2.e-9)
        lo = max(0., math.floor((root-5.e-9)*1.e7)/1.e7)
        while fun(lo) < 0:
            lo = round(lo-1.e-7, 7)
        val, info = fun(lo, True)
        q = margin(self.t-val, k, self.f, self.surface.xmax)
        certified = up(cdf(-q, True)+self.rem)
        assert certified <= target
        # A nearby *feasible* point, not an upper crossing, refutes control.
        seed = np.array(info["point"])
        sign = 1 if seed[0] >= 0 else -1
        @lru_cache(None)
        def actual(h):
            return self.witness(h, seed, sign)
        def violation(h):
            return actual(h)["rejection"][0]-p
        right = lo+.0003
        while violation(right) <= 0:
            right = lo+2*(right-lo)
            assert right < 5.
        hi = math.ceil((brentq(violation, lo, right, xtol=3.e-9)+6.e-9)*1.e7)/1.e7
        while violation(hi) <= 0:
            hi = round(hi+1.e-7, 7)
        assert hi-lo < .001
        return dict(level=p, safe_through_m=lo, violated_by_m=hi,
                    size_upper_at_safe=float(certified), witness=actual(hi),
                    size_lower_at_violation=actual(hi)["rejection"][0],
                    bracket_width_m=round(hi-lo, 7), safe_cover=info, K=float(k))


def depth_precision():
    """Single-epoch local Fisher information. No nuisance regularization."""
    from sweep.inversion_compare import SquareJacobian, SD
    np.testing.assert_allclose(V*np.sqrt(2)*SD, 1., rtol=2.e-14, atol=0)
    q = SquareJacobian()
    _, J = q.exact(np.zeros(7))
    # Absolute depth in metres; the remaining columns are scaled (their
    # nonzero scaling does not affect the Schur complement).
    h = .003
    fd = []
    for e in np.eye(7):
        fd.append((-q.reference(2*h*e)+8*q.reference(h*e)
                   -8*q.reference(-h*e)+q.reference(-2*h*e))/(12*h))
    rel = np.linalg.norm(np.array(fd).T-J, axis=0)/np.linalg.norm(J, axis=0)
    assert rel.max() < 1.e-5
    J[:, 4] /= 2.
    cases = dict(known_conductivity=[], free_conductivity=[0, 1, 2, 3],
                 free_gain_delay=[5, 6], free_conductivity_gain_delay=[0, 1, 2, 3, 5, 6])
    result = dict(single_epoch_sd=SD.tolist(), jacobian_in_log_sd_units=J.tolist(),
                  columns=["0.1 fractional conductivity "+str(j) for j in range(1, 5)]+
                          ["depth m", "0.005 fractional gain", "0.1 us delay"],
                  derivative_relative_check=rel.tolist(), noise={})
    for noise in NOISE:
        D = np.linalg.solve(np.linalg.cholesky(er.R[noise]), J)
        y = D[:, 4]
        rows = {}
        for label, idx in cases.items():
            A = D[:, idx]
            z = y-A@np.linalg.lstsq(A, y, rcond=None)[0] if idx else y
            info = float(z@z)
            sigma = 1./math.sqrt(info)
            cols = [4]+idx
            design_J = D[:, cols]
            assert np.linalg.matrix_rank(design_J) == len(cols)
            np.testing.assert_allclose(sigma, np.linalg.norm(np.linalg.pinv(design_J)[0]),
                                       rtol=2.e-11)
            rows[label] = dict(fisher_per_m2=info, variance_bound_m2=1./info, sigma_m=sigma,
                               half_95_m=float(ndtri(.975)*sigma),
                               linear_coverage={str(r): float(2*ndtr(r/sigma)-1) for r in (1., 2.5)},
                               condition=float(np.linalg.cond(design_J)))
        result["noise"][noise] = rows
    return result


# -------------------- Nested power and size thresholds --------------------

def power_limit(data, baseline_case):
    """Refine opposite sides independently. Q failure cannot prove exclusion."""
    if baseline_case["U"] < .80:
        return dict(status="impossible_even_at_zero", U_at_zero=baseline_case["U"],
                    exact_max_on_1mm_grid_m=None, exact_max_on_requested_grid_m=None)
    # A quick polynomial probe is only a start. The upper end uses two
    # independently normalized, directly enclosed finite-quadrature means.
    def proxy(h):
        return data.pair(60., h, starts=2)[1]-Z-Z80
    guess = brentq(proxy, 0., 1., xtol=5.e-8)
    @lru_cache(None)
    def upper(h):
        t, _ = data.pair(60., h, starts=3)
        return direct_upper(data, t, 60., h)
    def difference(h):
        return upper(h)["power_upper"]-.80
    midpoint = brentq(difference, guess-.002, guess+.002, xtol=1.e-8)
    hi = math.ceil((midpoint+2.e-8)*1.e7)/1.e7
    while difference(hi) >= 0:
        hi = round(hi+1.e-7, 7)
    # Reorient near the target; now keep all score coefficients fixed as
    # the band varies, permitting just the common threshold to be retuned.
    trial = pooled(data, 60., guess, grid=False, tight=True)
    rule = trial["rule"]
    f = up(float(enc.norm(I(np.ravel(rule["A"]))).hi), 14)
    x0, x1 = [quantile(p+second(f), True) for p in (F(".95"), F(".8"))]
    ks = [dec_k(slope(x, f)+F(".00001")) for x in (x0, x1)]
    surfs = [Surface(data, rule, i, k, tol=2.e-8) for i, k in enumerate(ks)]
    def budget(h, inspect=False):
        vals, infos = zip(*(s.over(60., h, tol=2.e-8) for s in surfs))
        if inspect:
            return calibrate(*vals, *ks, f), infos
        return float(-sum(vals)-x0-x1)
    start = max(0., hi-.003)
    assert budget(start) > 0 and budget(hi) < 0
    crossing = brentq(budget, start, hi, xtol=1.e-8)
    lo = math.floor((crossing-2.e-8)*1.e7)/1.e7
    op, info = budget(lo, True)
    while op["Q"] < .8:
        lo = round(lo-1.e-7, 7)
        op, info = budget(lo, True)
    assert 0 < hi-lo < .001 and op["Q"] >= .80 > upper(hi)["power_upper"]
    mm = math.floor(lo*1000)
    assert lo >= mm/1000 and hi <= (mm+1)/1000
    rule = dict(rule, threshold=op["threshold"])
    return dict(status="bracketed", guaranteed_through_m=lo, excluded_from_m=hi,
                bracket_width_m=round(hi-lo, 7), Q_at_guaranteed=op["Q"],
                U_at_excluded=upper(hi)["power_upper"], exact_max_on_1mm_grid_m=mm/1000,
                exact_max_on_requested_grid_m=max(h for h in WIDTHS if h <= lo),
                feasible_rule=rule, cover=list(info), K=list(map(float, ks)),
                excluded_pair=upper(hi), size_upper=op["size_upper"],
                convention="Nested bands; all-test impossibility at hi, constructive quadratic at lo. "
                           "No interpolation between observations or identification of Q with U.")


def deletion(full, late):
    # Full observations contain the 14-gate marginal; use this dominance too.
    a = max(F(0), F(str(full["Q"]))-F(str(late["U"])))
    b = F(str(full["U"]))-F(str(late["Q"]))
    assert 0 <= a <= b
    return [float(down(100*a, 10)), float(up(100*b, 10))]


def anchor_examples(datasets, pool, precision):
    """Independent anchor plus a separate guard for reusing Epoch 1.

    Select *one* policy and covariance before looking. Under reuse, test
    every preassigned cell intersecting the CI, including the true cell on
    coverage, and require unanimity. No independence of the CI and contrast
    is needed. Local Fisher widths alone do not establish coverage.
    """
    out = dict(pilot_miss_budget=.015, reused_contrast_size_budget=.035, noise={})
    for n in NOISE:
        d = datasets[n, "full"]
        groups = {}
        for h, centres in [(1., [56., 58., 60., 62., 64.]), (2.5, [57.5, 62.5])]:
            entries = []
            for c in centres:
                if c == 60.:
                    base = pool[n][str(h)]["full"]
                    primary = dict(source="pooled 60 m solution", Q=base["Q"], U=base["U"],
                                   threshold=base["threshold"], size_upper=base["size_upper"])
                else:
                    base = pooled(d, c, h)
                    primary = base
                # These extra thresholds are for a *different* protocol;
                # never silently report its power as a five-percent test's.
                rec = dict(base["rule"], training=base["training"])
                guard = certify_score(d, rec, c, h, alpha=F(".035"))
                assert guard["size_upper"] <= .035 and guard["Q"] <= base["U"]
                entries.append(dict(center_m=c, half_width_m=h, interval_m=[c-h, c+h],
                                    independent_anchor=primary, same_baseline_guard=guard))
            groups[str(h)] = entries
        std = precision["noise"][n]["free_conductivity"]["sigma_m"]
        out["noise"][n] = dict(linearized_98_5_percent_half_width_m=float(ndtri(.9925)*std),
                              independent_center_60={str(h): {k: pool[n][str(h)]["full"][k]
                                                       for k in ("threshold", "Q", "U", "size_upper")}
                                                     for h in (1., 2.5)}, guard_partitions=groups)
    out.update(
        independent="Use a separately acquired independent pilot (or external depth constraint). "
                    "Lock its interval before the test contrast. Use a listed containing band or "
                    "re-solve around the estimate; never translate the 60 m weights. For every true "
                    "depth inside the locked band size is <=.05. This is not unconditional in CI failure.",
        reuse="For a single Epoch-1 trace used ALSO in the contrast: preselect a partition, construct "
              "a uniformly valid 98.5% confidence set, and reject only if EVERY preassigned cell "
              "intersecting the set rejects at its own .035 guard threshold. Abstain on invalid/empty "
              "or out-of-domain sets. On coverage, rejection implies rejection by the fixed true-cell "
              "test, so unconditional size <=.035+.015=.05, even under dependence. The guard Q is for "
              "one cell, not power of the intersection. Fisher intervals are local, not proof of coverage.",
        fallback="Without validated coverage, use the fixed +/-5 m pooled test on [55,65] or obtain "
                 "independent calibration. Do not adapt or select a covariance/gate set on the test data.")
    return out


def pilot_intervals(a, family, precision):
    """An exact Gaussian-pivot confidence set, not a Wald assumption.

    Fix b (a residualized Fisher direction) before the sounding. Invert
    |b' W D^-1 (log Y1 - log F(z,c))| <= z_(1-beta/2), retaining z if
    *any* admissible c fits. Here D=diag(1/(sqrt(2)V)), W whitens R and
    b is normalized exactly. At the true parameters this pivot is N(0,1)
    even for the nonlinear signal. The implemented numerical example is
    the nominal log sounding at 60 m; the sampling distribution is not
    replaced by that example. A conservative superset preserves coverage.
    """
    J = np.array(precision["jacobian_in_log_sd_units"])
    out = {}
    crit = quantile(F(".9925"), True)
    for noise in NOISE:
        D = np.linalg.solve(np.linalg.cholesky(er.R[noise]), J)
        W = enc.whitener(noise, ALL)
        out[noise] = {}
        for free in (False, True):
            d = D[:, 4].copy()
            if free:
                d -= D[:, :4]@np.linalg.lstsq(D[:, :4], d, rcond=None)[0]
            direction = d/np.linalg.norm(d)
            _, u = next(verify.projected_rows([direction], W))
            u = u*I(2.).sqrt()
            # Relative to nominal 60, the same denominator bound used in
            # Family applies, with independent depth arguments allowed.
            v = u*I(V)
            if free:
                coef = a[..., 0, :]
            else:
                coef = a[:, :1, :1, :1, :1, 0, :]
            bounds = dot(I(coef), v)
            p = (bounds.lo+bounds.hi)*.5
            err = np.sum(bounds.hi-bounds.lo)*2
            err += np.maximum(abs(u.lo), abs(u.hi))@family.error
            assert np.sum(abs(p)) < 500.
            err = up(float(err*1.00000001+1.e-8))
            # Replace a nominal log sounding by log F(60,0). The projection
            # of another input adds a known one-dimensional translation.
            p[0, 0, 0, 0, 0] -= (1./6)**np.arange(11) @ p[:, 0, 0, 0, 0]
            for j in range(1, 5):
                p = applied(bernstein(p.shape[j]-1), p, j)
            def excluded(h, s):
                # Entire outer flank on the indicated side, not its endpoint.
                offset = (1+s*(h+5)/2)/6
                scale = (5-h)/12
                m = bernstein(10)@shift_matrix(10, offset, scale)
                b = applied(m, p, 0)
                val, _, _ = cover(-s*b[..., None, None], 0., 1., tol=2.e-8)
                return -F(val)-err-crit
            result = {}
            for s, name in ((-1, "shallow"), (1, "deep")):
                if excluded(5., s) <= 0:
                    result[name] = 5.
                    continue
                r = brentq(lambda h: float(excluded(h, s)), 0., 5., xtol=1.e-7)
                h = math.ceil((r+2.e-7)*1.e5)/1.e5
                assert excluded(h, s) > 0
                result[name] = h
            radius = max(result.values())
            key = "free_conductivity" if free else "known_conductivity"
            out[noise][key] = dict(direction_seed=direction.tolist(), critical_z=float(crit),
                outer_CI_m=[round(60-result["shallow"], 5), round(60+result["deep"], 5)],
                contains_in_centered_band={str(h): radius <= h for h in (1., 2.5)},
                projection_error_upper=float(err))
    return dict(coverage_at_least=.985, domain_m=[55, 65], data="nominal noiseless Model A at 60 m",
                procedure="Invert the fixed unit direction b: retain each z admitting a baseline "
                          "conductivity with |b' chol(R)^(-1) diag(sqrt(2)*V)(log Y1-log F)| <= "
                          "z(.9925). Use an outer enclosure; calibrated timing/gain, free means "
                          "independent +/-10% conductivity ranges. The example does not certify every "
                          "realization is this precise. Detection itself is still conditional on Model A.",
                examples=out)


# ---------------------------- Report and replay -----------------------------

def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def provenance():
    paths = [ROOT/"sweep"/name for name in (
        "early_robustness.py", "design.py", "enclose.py", "verify.py", "inversion_compare.py",
        "correlation.py", "models.py")]
    paths += [ROOT/"finite"/name for name in (
        "quadrature.npz", "finite_check.py", "finite_pairs.py", "arithmetic.py", "green.py", "timing.py")]
    paths += [ROOT/"quadratic"/name for name in ("certificate.py", "model.npz", "witness.json")]
    paths += [INPUT/f"A-{n}-{g}.json" for n in NOISE for g in TAGS if (n, g) != ("ind", "full")]
    paths += [ROOT/"code"/"forward.py", ROOT/"code"/"decision.py", ROOT/"data"/"output_uncertainty.csv",
              INPUT/"correlation.json", OUT/er.SENS, ROOT/"results"/"finite_check.json"]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def historical():
    with (OUT/er.SENS).open(encoding="utf-8-sig", newline="") as f:
        r, = [a for a in csv.DictReader(f) if a["study"] == "z0" and a["noise"] == "ind"
              and float(a["z0_m"]) == 55.]
    out = {key: float(r[col]) for key, col in [
        ("fixed_size_lower", "full_fixed_size_lower"), ("fixed_size_upper", "full_fixed_size_upper"),
        ("threshold_only_Q", "full_recalibrated_Q"), ("redesign_Q", "full_Q"), ("redesign_U", "full_U")]}
    assert out["fixed_size_lower"] >= .91765 and abs(out["redesign_Q"]-.8515) < .0001
    return out


def forward_points(family):
    """Independent finite-recursion sanity checks (not the uniform proof)."""
    rng = np.random.default_rng(194705)
    checks = []
    for z in (55., 55.05, 57.55, 59.95, 60., 60.05, 62.45, 64.95, 65.):
        for side in (0, 1):
            x = np.r_[(z-60)/5, rng.uniform(-1., 1., 5), 0.]
            if z in (55., 60., 65.):
                x[1:6] = np.sign(x[1:6])
            m, rec = direct_mean(x, side, z, 0.)
            y = family.p[side].evaluate(x[:-1])+.5*math.log1p(-.005**2)*V
            assert np.all(y-family.error <= m.hi) and np.all(y+family.error >= m.lo)
            checks.append(dict(**rec, side=side, max_abs_center=float(max(abs(y-(m.lo+m.hi)/2)))))
    return checks


def curve_grid():
    # 1 cm through the 6, 10 and 20% crossings; 5 cm farther out.
    return sorted(set([j/100 for j in range(201)]+[j/20 for j in range(41, 101)]
                      +[.0005, .001, .002, .005]))


def frozen_sweep(d, original, cache):
    frozen = Frozen(d, original)
    special = {}
    for h in curve_grid():
        if h not in cache:
            cache[h] = frozen.point(h)
        if h in OFFSETS or not h:
            r, audit = cache[h]
            special[str(h)] = dict(**r, **audit)
    limits = [frozen.crossing(p) for p in (.05, *LEVELS)]
    return dict(threshold=original["threshold"], levels=limits, requested_offsets=special,
                surface_error=frozen.surface.errors, variance_upper=frozen.surface.xmax)


def make_csv(pool, curves):
    rows = []
    for n in NOISE:
        for h in [*WIDTHS, *(v for v in curve_grid() if v not in WIDTHS)]:
            record = dict(study="pooled" if h in WIDTHS else "frozen", noise=n,
                          center_m=60., delta_z0_m=h, z_min_m=round(60.-h, 6), z_max_m=round(60.+h, 6))
            if h in WIDTHS:
                study = pool[n][str(h)]
                grid, mid = mesh(60., h)
                record.update(design_nodes=len(grid), intermediate_midpoints=len(mid))
                for tag in TAGS:
                    a = study[tag]
                    for key in ("Q", "U", "size_upper", "threshold"):
                        record[tag+"_"+key] = a[key]
                record["deletion_lower_pp"], record["deletion_upper_pp"] = study["deletion_pp"]
            for tag in TAGS:
                r = curves[n, tag][h][0]
                record.update({tag+"_fixed_"+key: val for key, val in r.items()})
            rows.append(record)
    buf = io.StringIO(newline="")
    fields = list(rows[0])
    writer = csv.DictWriter(buf, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def metadata():
    import scipy
    return dict(
        model="A", rise_m=2., center_m=60., size_ceiling=.05, power_target=.8,
        resistivities_ohm_m=list(er.RHO), interface_depths_m=list(er.DEPTH),
        gate_sets=TAGS, grid_half_widths_m=list(WIDTHS), design_step_m=.10,
        midpoint_step_m=.05, noise_labels={"ind": "independent", "emp": "Falster correlation proxy"},
        v_two_epoch=V.tolist(),
        proxy=dict(ridge=load(INPUT/"correlation.json")["ridge"], R=er.R["emp"].tolist(),
                   matrix_sha256=sha(INPUT/"correlation.json"),
                   interpretation="Fixed design proxy, not unknown-covariance or field coverage."),
        model_sha256=fc.MODEL, quadrature_sha256=fc.QUAD,
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                         pins={k: os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                 "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "SOURCE_DATE_EPOCH")}),
        conventions=dict(
            response="v*{log F(z0-2i,x,t)-log F(z0,0,0)+log_gain}; true stationary denominator "
                     "at the same z0 on each side. Each box contains the whole depth band.",
            nuisance="Each side: four independent fractional conductivity changes +/-10%, delay +/-0.1 us, "
                     "gain [0.995,1.005]. x=normalized changes and delay; gain coordinate in [-1,1] "
                     "interpolates linearly between the two LOG gain endpoints. v=1/(sqrt(2) SD).",
            rule="Cholesky whiten the retained marginal correlation of the v-scaled log differences, "
                 "subtract origin, project onto Gram-Schmidt(seed_rows) to obtain (r,w). Reject if "
                 "r + linear_w' w - w' A w + tr(A) > threshold. Decimal threshold is authoritative.",
            Q_U="Q <= optimal size-.05 minimax power <= U. Q is an achieved lower bound, U is a "
                "simple-pair Gaussian Neyman-Pearson ceiling for all tests. Different depths may bind "
                "the two sides. Optimizers only propose; coverage uses continuous Bernstein hulls. "
                "No assertion that the optimizing test is quadratic or that the two bounds coincide.",
            deletion="Percentage points: [max(0,Q_full-U_late), U_full-Q_late] x 100.",
            zero="At h=0 replay the archived Table 4 certificates and frozen scores, not looser refits.",
            depth="Generated at 0.10 m design nodes and checked at 0.05 m interleaved midpoints. "
                  "A separate seven-coordinate continuous cover includes every depth and both gain endpoints.",
            frozen="All frozen columns include the zero-width published threshold. Size denotes sup "
                   "over |z0-60|<=h, not the maximum of just two samples. Shallow/deep give endpoint "
                   "checks. Lower bounds use direct finite witnesses at binary64 depths rounded into "
                   "the band. Safe/violated radius brackets refer to nested-band worst size.",
            precision="Single epoch at 60 m, fixed upper interfaces; projection of the depth column off "
                      "unpenalized log-signal Jacobian nuisance columns, before any regularization. "
                      "Conductivity cases assume calibrated gain and timing unless stated. Fisher "
                      "precision is local; it is not a claim of global inversion accuracy.",
            units="All powers and sizes are probabilities (0 to 1). _pp means percentage points. "
                  "Depth coordinates and half-widths are in metres.",
            scope="The finite TE quadrature and S6 IEEE binary64 assumptions, not a Maxwell continuum "
                  "or a universal field guarantee. Unknown epoch-1 conductivity in the precision "
                  "calculation does not enlarge the Model A reference in the detection experiment."))


def calculate(raw=None, state=None):
    """Complete rerun. Optional state is in-memory only, never an input file."""
    state = {} if state is None else state
    hashes = provenance()
    if "zero" not in state:
        state["zero"] = baseline()
    zero, replay = state["zero"]
    print("Replayed Q(0):", *(zero[n]["full"]["Q"] for n in NOISE), flush=True)
    if "family" not in state:
        raw = raw_nodes() if raw is None else raw
        a, D = propose(raw[0])
        family, audit = certify_forward(raw, a, D)
        audit["point_tests"] = forward_points(family)
        state["family"] = a, family, audit
        del raw
    a, family, audit = state["family"]
    print("Continuous forward error radius:", audit["radius_ind"], flush=True)
    ds = {(n, t): family.data(n, t) for n in NOISE for t in TAGS}
    precision = depth_precision()
    ci = pilot_intervals(a, family, precision)
    pool = state.setdefault("pool", {n: {} for n in NOISE})
    limits = state.setdefault("limits", {n: {} for n in NOISE})
    fixed = state.setdefault("fixed", {n: {} for n in NOISE})
    curves = state.setdefault("curves", {})
    for n in NOISE:
        for h in WIDTHS:
            item = pool[n].setdefault(str(h), {})
            for tag in TAGS:
                if tag not in item:
                    item[tag] = zero[n][tag] if not h else pooled(ds[n, tag], 60., h)
                if h and "refinement" not in item[tag]:
                    item[tag] = refine_wide(ds[n, tag], h, item[tag])
            item["deletion_pp"] = deletion(item["full"], item["late"])
            print(n, h, "Q/U full, late:", *(item[t][b] for t in TAGS for b in ("Q", "U")), flush=True)
        for tag in TAGS:
            if tag not in limits[n]:
                limits[n][tag] = power_limit(ds[n, tag], zero[n][tag])
            if tag not in fixed[n]:
                fixed[n][tag] = frozen_sweep(ds[n, tag], zero[n][tag], curves.setdefault((n, tag), {}))
            print(n, tag, "80% limit (1 mm grid):", limits[n][tag]["exact_max_on_1mm_grid_m"],
                  "size crossings:", [c["violated_by_m"] for c in fixed[n][tag]["levels"]], flush=True)
    if "protocol" not in state:
        state["protocol"] = anchor_examples(ds, pool, precision)
    # Refresh the two references even on an in-memory continuation after
    # a tighter broad-band certificate. The guard partitions are separate.
    for n in NOISE:
        for width in ("1.0", "2.5"):
            state["protocol"]["noise"][n]["independent_center_60"][width] = {
                k: pool[n][width]["full"][k] for k in ("threshold", "Q", "U", "size_upper")}
    assert hashes == provenance()
    raw_csv = make_csv(pool, curves)
    result = dict(**metadata(), baseline_check=replay, forward_check=audit, pooled=pool,
                  power_80_limits=limits, frozen_60m=fixed, prior_55m_ind_full=historical(),
                  epoch1_precision=precision, epoch1_nonlinear_CI=ci, recalibration=state["protocol"],
                  fine_grid_offsets=len(curve_grid()), inputs_sha256=hashes,
                  csv_sha256=sha256(raw_csv).hexdigest(), script_sha256=sha(Path(__file__)))
    audit_result(result, raw_csv)
    raw_json = (json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False)+"\n").encode("utf-8")
    CSV.write_bytes(raw_csv)
    JSON.write_bytes(raw_json)
    assert JSON.read_bytes() == raw_json and CSV.read_bytes() == raw_csv
    audit_result(load(JSON), CSV.read_bytes())
    print("Verified", CSV, JSON, sep="\n", flush=True)
    return result


def audit_result(result, raw_csv):
    """Reopen, cross-check tables, intervals, rules, spacings and provenance."""
    assert np.array_equal(result["v_two_epoch"], V)
    assert np.array_equal(result["proxy"]["R"], er.R["emp"])
    assert result["script_sha256"] == sha(Path(__file__))
    assert result["inputs_sha256"] == provenance()
    assert result["csv_sha256"] == sha256(raw_csv).hexdigest()
    table = list(csv.DictReader(io.StringIO(raw_csv.decode("utf-8"))))
    assert len(table) == len(curve_grid())*len(NOISE)
    rows = {(r["noise"], float(r["delta_z0_m"])): r for r in table}
    assert len(rows) == len(table)
    for n in NOISE:
        assert max(result["baseline_check"][n]["absolute_errors_pp"].values()) < .02
        for h in WIDTHS:
            r = rows[n, h]
            assert r["study"] == "pooled"
            solution = result["pooled"][n][str(h)]
            for tag in TAGS:
                item = solution[tag]
                assert 0 < item["Q"] <= item["U"] < 1 and 0 < item["size_upper"] <= .05
                for k in ("Q", "U", "size_upper", "threshold"):
                    assert float(r[tag+"_"+k]) == float(item[k])
                rec = item["rule"]
                assert rec["threshold"] == item["threshold"] and tuple(rec["gates"]) == TAGS[tag]
                A, l, B, origin = rule_arrays(rec)
                assert np.array_equal(A, A.T) and len(A) == len(l) == len(B)-1
                assert B.shape[1] == len(origin) == len(TAGS[tag])
                assert np.max(abs(B@B.T-np.eye(len(B)))) < 1.e-9
                if h:
                    z = item["depth_check"]
                    assert z["max_size_upper"] <= .05 and z["min_power_lower"] >= item["Q"]
                    for name, x in zip(("grid", "midpoints"), mesh(60., h)):
                        assert [a["z0_m"] for a in z[name]] == list(x)
                        assert all(y["power_lower"] >= item["Q"] and y["size_upper"] <= .05 for y in z[name])
                    for side in ("null", "rise"):
                        assert abs(item["witness"][side]["z0_m"]-60) <= h
                    assert item["U"] == item["witness"]["power_upper"]
            assert solution["deletion_pp"] == deletion(solution["full"], solution["late"])
            assert [float(r["deletion_"+k+"_pp"]) for k in ("lower", "upper")] == solution["deletion_pp"]
        for tag in TAGS:
            limit = result["power_80_limits"][n][tag]
            if limit["status"] == "bracketed":
                assert limit["Q_at_guaranteed"] >= .80 > limit["U_at_excluded"]
                m = limit["exact_max_on_1mm_grid_m"]
                assert m <= limit["guaranteed_through_m"] < limit["excluded_from_m"] <= m+.001+1.e-14
                certified = [h for h in WIDTHS if result["pooled"][n][str(h)][tag]["Q"] >= .80]
                assert max(certified) == limit["exact_max_on_requested_grid_m"]
            else:
                assert limit["U_at_zero"] < .80
            f = result["frozen_60m"][n][tag]
            pfx = tag+"_fixed_"
            previous = 0.
            for h in curve_grid():
                row = rows[n, h]
                lo, hi = (float(row[pfx+"size_"+k]) for k in ("lower", "upper"))
                assert 0 < lo <= hi < 1 and previous <= hi and hi-lo < .002
                previous = max(lo, previous)
                for side in ("shallow", "deep"):
                    assert float(row[pfx+side+"_lower"]) <= float(row[pfx+side+"_upper"])
                if h in OFFSETS or not h:
                    assert f["requested_offsets"][str(h)]["size_lower"] == lo
                    assert f["requested_offsets"][str(h)]["size_upper"] == hi
            for p, c in zip((.05, *LEVELS), f["levels"]):
                assert c["size_upper_at_safe"] <= c["level"] == p < c["size_lower_at_violation"]
                assert 0 < c["violated_by_m"]-c["safe_through_m"] < .001
        for policy in result["recalibration"]["noise"][n]["guard_partitions"].values():
            assert policy[0]["interval_m"][0] == 55. and policy[-1]["interval_m"][1] == 65.
            assert all(a["interval_m"][1] == b["interval_m"][0] for a, b in zip(policy, policy[1:]))
            for cell in policy:
                assert cell["independent_anchor"]["size_upper"] <= .05
                assert cell["same_baseline_guard"]["size_upper"] <= .035
    old = result["prior_55m_ind_full"]
    test = result["frozen_60m"]["ind"]["full"]["requested_offsets"]["5.0"]
    assert test["shallow_lower"] <= old["fixed_size_upper"] and test["shallow_upper"] >= old["fixed_size_lower"]
    assert test["shallow_lower"] > .91765


def check():
    """Replay every nonzero pooled U and both power/size exclusion witnesses."""
    out = load(JSON)
    audit_result(out, CSV.read_bytes())
    def mean(point, side):
        x = [0., *point["x"], point["gain_coordinate"]]
        return direct_mean(x, side, point["z0_m"], 0.)[0]
    for n in NOISE:
        for tag in TAGS:
            ids = np.array(TAGS[tag])-1
            W = enc.whitener(n, TAGS[tag])
            def replay_pair(v):
                m = mean(v["rise"], 1)-mean(v["null"], 0)
                assert enc.power_up(W, m, ids)["power_upper"] == v["power_upper"]
            for h in WIDTHS[1:]:
                replay_pair(out["pooled"][n][str(h)][tag]["witness"])
            lim = out["power_80_limits"][n][tag]
            if "excluded_pair" in lim:
                replay_pair(lim["excluded_pair"])
            from types import SimpleNamespace
            data = SimpleNamespace(W=W, ids=ids)
            rec = out["pooled"][n]["0.0"][tag]["rule"]
            for v in out["frozen_60m"][n][tag]["levels"]:
                witness = v["witness"]
                assert sharp_rejection(mean(witness, 0), data, rec) == witness["rejection"]
    print("PASS: hashes, tables, continuous/grid records, direct pairs and frozen exclusions.")
    for p in (Path(__file__), CSV, JSON):
        print(p.resolve(), p.stat().st_size, sha(p))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="audit and replay direct point witnesses")
    if cli.parse_args().check:
        check()
    else:
        calculate()
