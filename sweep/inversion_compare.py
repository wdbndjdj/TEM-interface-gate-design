"""Paired Monte Carlo benchmark for the Model A two-epoch TEM experiment.

Run from the project root: python -B data_work/sweep/inversion_compare.py --jobs 3
Use --jobs 1 (default) for serial execution. Optional numerical processes only
map independent Earth models to Green functions or analytic Jacobians; the RNG,
optimization, reductions and output stay in the parent. BLAS remains single-threaded.
Only inversion_benchmark.csv and inversion_benchmark_summary.json are written.
The polynomial initializer is *not* used for synthesis, inference diagnostics,
covariances or acceptance. Every reported fit must pass the stationarity test
using the full Square quadrature with analytic derivatives of all seven columns.
"""
import os
import sys

sys.dont_write_bytecode = True
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import PPoly, make_interp_spline
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models
from decision import Design, UMED, field_spec, predict
from forward import GATES, MU, PULSE, Square, gauss
import statistic

ROOT, OUT = models.ROOT, models.OUT
CSV_FILE = OUT / "inversion_benchmark.csv"
JSON_FILE = OUT / "inversion_benchmark_summary.json"
N, SEED, WALD_CUT = 200, 20261214, 1.6449
GATE_SETS = {"all_20": models.ALL, "late_7_20": models.LATE}
SCENARIOS = ("nominal_stationary", "nominal_rise_2m",
             "adverse_stationary", "adverse_rise_2m")
# x: four fractional conductivity perturbations, depth offset (positive down),
# fractional gain, delay. Priors act on scaled nuisance coordinates, not depth.
RHO, DEPTH, RISE = models.PROFILES["A"]
BOX = Design()
SCALE = np.array([BOX.change]*4 + [RISE, BOX.gain, BOX.time])
SD = UMED[:20].copy()
COUPLING = {"inv_lci_moderate": 0.5, "inv_lci_tight": 0.1}
TOL = 2.e-6


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def inputs():
    """Check the exact frozen pair against the independent main-table record."""
    C, v = models.model("A")
    witness = statistic.DATA
    digest = models.digest(C, v)
    late = models.load(models.INPUT / "A-ind-late.json")
    require(digest == witness["model_sha256"] == late["tensor_sha256"],
            "Mismatched frozen tensors")
    require(tuple(late["gates"]) == models.LATE and late["noise"] == "ind",
            "Wrong late design")
    np.testing.assert_allclose(v, 1/(np.sqrt(2)*SD), rtol=2e-14)
    require((RHO, DEPTH, RISE) == (field_spec().rho, field_spec().depth, 2.),
            "Model A mismatch")
    main, = [r for r in read_csv(ROOT / "results/main.csv")
             if r["scenario"] == "main" and float(r["shift"]) == RISE
             and float(r["gain"]) == BOX.gain and int(r["first"]) == 0
             and int(r["stop"]) == 20 and float(r["change"]) == BOX.change
             and float(r["time"]) == BOX.time and float(r["scale"]) == 1.
             and float(r["ar"]) == 0. and np.isinf(float(r["reference"]))]
    truth = np.zeros((4, 7))
    truth[1::2, 4] = -1.
    for side, point in enumerate(witness["pair_normalized"]):
        x = truth[2+side]
        x[:4], x[5], x[6] = point[:4], 1.-2*side, point[4]
        ref = [float(main[f"c{side}_{i}"]) for i in range(1, 5)]
        ref += [math.expm1(float(main[f"b{side}"])), float(main[f"tau{side}_us"])]
        np.testing.assert_allclose((SCALE*x)[[0, 1, 2, 3, 5, 6]], ref,
                                   rtol=0, atol=2e-10)
    return truth, v, main, late


class SquareJacobian:
    """Exact discrete forward map and derivative in one-epoch log-SD units."""

    def __init__(self):
        q = self.q = Square(times=GATES[:20])
        self.base = q.predict(RHO, models.thickness("A"))
        self.v0 = 1/np.array(RHO)
        self.k2 = q.k*q.k
        # Same analytic first-layer series as finite/green.py. Average its
        # coefficients over the fixed footprint once, not once per sounding.
        z = q.r[None, :]**2 * MU/(4*RHO[0]*q.knots[:, None])
        self.zmax = float(z.max())
        K = MU*q.tx**2/(4*np.pi*np.sqrt(np.pi))*(MU/(4*RHO[0]))**1.5
        term = np.ones_like(z)
        series = []
        for j in range(61):
            series.append((4-12/(2*j+5))*K*(term @ q.w))
            term *= -z/(j+1)
        self.primary_coeff = np.stack(series)
        self.powers = np.arange(61)+1.5
        self.delta_scale = -MU/(2*np.pi**2*q.knots)
        self.green_scale = q.tx**2*q.knots**2.5
        # Convert the original degree-five log-time interpolant to local
        # polynomials once. Evaluate actual ages, including all knot crossings.
        s = make_interp_spline(np.log(q.knots), np.eye(len(q.knots)), k=5)
        self.breaks = np.unique(s.t)
        self.coef = np.stack([s(self.breaks[:-1], nu=j)/math.factorial(j)
                              for j in range(5, -1, -1)])
        a, w = gauss(10, 0., 1.)
        t0, t1, i0, i1 = PULSE[PULSE[:, 2] != PULSE[:, 3]].T
        tau = t0[:, None] + (t1-t0)[:, None]*a
        self.ages = q.times[:, None] - tau.ravel()
        self.pulse_w = ((i0-i1)[:, None]*w).ravel()

    def reference(self, x):
        """Independent reference: unmodified paper operator, no interpolation in x."""
        p = SCALE*x
        f = predict(field_spec(), -p[4], p[:4], p[6], solver=self.q)
        return (np.log(f/self.base) + np.log1p(p[5]))/SD

    def vertical(self, b):
        # Principal sqrt(k^2 + i b) for b>0, including the small imaginary
        # component at low frequencies. Same stable form as finite.green.inputs.
        real = np.sqrt(.5*(self.k2+np.sqrt(self.k2*self.k2+b*b)))
        p = np.empty(real.shape, dtype=np.complex128)
        p.real = real
        p.imag = (.5*b)/real
        return p

    def green_jac(self, x):
        """Value and 5 Earth derivatives on the exact frequency/wavenumber grid.

        At each node reverse-differentiate the scalar TE reflection recursion.
        The local reflection is (p_j - p_{j+1})/(p_j + p_{j+1}); its equivalent
        difference-of-squares form avoids cancellation at small frequencies.
        """
        q = self.q
        c = 1 + BOX.change*x[:4]
        v = c*self.v0
        h = (DEPTH[0], DEPTH[1]-DEPTH[0], DEPTH[2]-DEPTH[1]+RISE*x[4])
        # Cache-sized blocks; keep every one of the 256 x 128 quadrature nodes.
        spectra = np.empty((6, len(q.s)))
        for start in range(0, len(q.s), 32):
            s = q.s[start:start+32]
            sp = spectra[:, start:start+32]
            p = [self.vertical(s.imag*u) for u in v]
            r0den = (q.k+p[0])**2
            r0 = -s*v[0]/r0den
            layers = [None]*3
            below = 0.
            for j in (2, 1, 0):
                den = (p[j]+p[j+1])**2
                r = s*(v[j]-v[j+1])/den
                atten = np.exp((-2*h[j])*p[j])
                if j == 2:
                    div, top = 1., r*atten  # terminal half-space
                else:
                    div = 1 + r*below
                    top = (r+below)/div*atten
                layers[j] = (den, r, atten, div, below, top)
                below = top
            div = 1 + r0*below
            response = (1-r0*r0)*below/div
            adj = (1-r0*r0)/(div*div)
            dp = (2*r0+response)*(below/div)*(2*q.k/r0den)
            sp[0] = response.imag @ q.b
            for j, (den, r, atten, div, child, top) in enumerate(layers):
                qbar = adj*top
                if j == 2:
                    dr = (2*(adj*atten))/den
                else:
                    factor = adj*atten/(div*div)
                    dr = (2*factor)*(1-child*child)/den
                dp += dr*p[j+1] - (2*h[j])*qbar
                d = dp*((.5*BOX.change*self.v0[j])*s/p[j])
                sp[j+1] = d.imag @ q.b
                dp = -dr*p[j]
                if j == 2:
                    sp[5] = ((-2*RISE)*p[j]*qbar).imag @ q.b
                else:
                    adj = factor*(1-r*r)
            sp[4] = (dp*((.5*BOX.change*self.v0[3])*s/p[3])).imag @ q.b
        green = (spectra[:, q.idx] @ q.sin)*self.delta_scale
        # Uniform half-space and its analytic derivative in c1. On z<6,
        # the dimensionless tail is bounded by 4*6**61/61!/(1-6/62).
        require(0. < self.zmax*c[0] < 6., "First-layer series range exceeded")
        green *= self.green_scale
        u = c[0]**self.powers
        green[0] += u @ self.primary_coeff
        green[1] += (BOX.change/c[0])*((u*self.powers) @ self.primary_coeff)
        return green.T

    def exact(self, x):
        g = self.green_jac(x)
        tscale = BOX.time*1.e-6
        ages = self.ages + tscale*x[6]
        logages = np.log(ages)
        weights = self.pulse_w/ages**2.5
        coef = np.ascontiguousarray(self.coef @ g)
        poly = PPoly.construct_fast(coef, self.breaks, extrapolate=False)
        deriv = PPoly.construct_fast(coef[:, :, :1], self.breaks, extrapolate=False)
        steps = poly(logages)
        vals = np.einsum("ijk,ij->ik", steps, weights)
        f = vals[:, 0]
        dt = deriv(logages, nu=1)[..., 0] - 2.5*steps[..., 0]
        dfdt = np.sum(dt*(weights/ages), axis=1)*tscale
        return self.normalize(x, f, vals[:, 1:], dfdt)

    def normalize(self, x, f, df, dfdt):
        amp = BOX.gain*x[..., 5, None]
        y = (np.log(f/self.base)+np.log1p(amp))/SD
        jac = np.empty(y.shape+(7,))
        jac[..., :5] = df/(SD*f)[..., None]
        jac[..., 5] = BOX.gain/((1+amp)*SD)
        jac[..., 6] = dfdt/(SD*f)
        return y, jac


@lru_cache(maxsize=1)
def operator():
    """One local immutable instrument per numerical process."""
    return SquareJacobian()


def green_node(x):
    h = (DEPTH[0], DEPTH[1]-DEPTH[0], DEPTH[2]-DEPTH[1]+RISE*x[4])
    return operator().q.green(np.asarray(RHO)/(1+BOX.change*x[:4]), h)


def physical_model(x):
    return operator().exact(x)


def evaluate(pool, func, rows):
    """Preserve input order even when the physical model calls run concurrently."""
    if pool is None or len(rows) < 16:
        return list(map(func, rows))
    return list(pool.map(func, rows, chunksize=16))


class Initializer:
    """Fast differentiable starting models, followed by exact physical solves.

    The five-dimensional total-degree interpolation is of the 56 Green-function
    knots, not of decisions or fitted parameters. Timing is treated separately.
    The grid spans both hypotheses; no true state labels enter optimization.
    """
    def __init__(self, pool=None, degree=7):
        self.pool = pool
        # Graded ordering so all parents are available in the preceding level.
        indices = [(0,)*5]
        lookup = {indices[0]: 0}
        self.levels = []
        for _ in range(degree):
            start = len(indices)
            parents, axes = [], []
            for i in range(0 if not self.levels else self.levels[-1][0].start, start):
                for axis in range(5):
                    nxt = list(indices[i])
                    nxt[axis] += 1
                    key = tuple(nxt)
                    if key not in lookup:
                        lookup[key] = len(indices)
                        indices.append(key)
                        parents.append(i)
                        axes.append(axis)
            self.levels.append((slice(start, len(indices)), np.array(parents),
                                np.array(axes)))
        self.count = len(indices)
        grid = np.array([0., 1., -1., .55, -.55, .83, -.83, .28, -.28])
        limits = np.array([1.35, 1.65, 1.40, 1.85, 1.85])
        nodes = grid[np.asarray(indices)]*limits
        q = operator().q
        g0 = q.green(RHO, models.thickness("A"))
        values = np.stack(evaluate(pool, green_node, nodes))-g0
        a = np.linalg.solve(self.basis(nodes), values)
        a[0] += g0
        # Differentiate the power coefficients, reusing the same design matrix.
        coeff = np.zeros((self.count, len(g0), 6))
        coeff[:, :, 0] = a
        for i, idx in enumerate(indices):
            for k, power in enumerate(idx):
                if power:
                    prev = list(idx)
                    prev[k] -= 1
                    coeff[lookup[tuple(prev)], :, k+1] = power*a[i]
        self.coef = coeff.reshape(self.count, -1)
        delays = np.linspace(-5., 5., 101)
        self.wave = make_interp_spline(delays,
                                       [q.matrix(t*BOX.time) for t in delays], k=5)

    def basis(self, x):
        p = np.empty((self.count, len(x)))
        p[0] = 1.
        u = np.ascontiguousarray(x[:, :5].T)
        for dest, parents, axes in self.levels:
            np.multiply(p[parents], u[axes], out=p[dest])
        return p.T

    def batch(self, x):
        g = (self.basis(x) @ self.coef).reshape(len(x), -1, 6)
        vals = self.wave(x[:, 6]) @ g
        dfdt = np.einsum("ijk,ik->ij", self.wave(x[:, 6], nu=1), g[:, :, 0])
        return operator().normalize(x, vals[:, :, 0], vals[:, :, 1:], dfdt)


def precision(coupling):
    """Gaussian nuisance priors plus optional zero-mean epoch-difference rows."""
    diag = np.ones(7)
    diag[4] = 0.
    if coupling is None:
        return np.diag(diag)
    d = np.c_[-np.eye(7), np.eye(7)][[0, 1, 2, 3, 5]]/coupling
    return np.diag(np.tile(diag, 2)) + d.T @ d


def equations(x, y, f, jac, prior):
    """Exact penalized normal equations, without any noise re-estimation."""
    n, epochs, gates = y.shape
    r = y - f.reshape(y.shape)
    j = jac.reshape(n, epochs, gates, 7)
    t = j.swapaxes(-1, -2)
    blocks = t @ j
    H = np.broadcast_to(prior, (n, *prior.shape)).copy()
    for e in range(epochs):
        s = slice(e*7, (e+1)*7)
        H[:, s, s] += blocks[:, e]
    g = (t @ r[..., None]).reshape(x.shape) - x @ prior
    rss = (r*r).sum(axis=-1)
    obj = rss.sum(axis=1) + ((x @ prior)*x).sum(axis=1)
    step = np.linalg.solve(H, g[..., None])[..., 0]
    dec = np.sqrt(np.maximum(0., (g*step).sum(axis=1)))
    return obj, step, dec, H, rss


def warm_start(init, y, first, prior, x):
    """Damped GN initializer, vectorised over all not-yet-converged soundings."""
    x = x.copy()
    active = np.arange(len(y))
    prev = np.full(len(y), np.inf)
    old = x.copy()
    nit = np.zeros(len(y), dtype=int)
    for _ in range(24):
        if len(active) == 0:
            break
        curr = x[active]
        f, j = init.batch(curr.reshape(-1, 7))
        obj, step, dec, _, _ = equations(curr, y[active], f[:, first:],
                                          j[:, first:], prior)
        nit[active] += 1
        accept = obj <= prev[active] + 1.e-12
        done = accept & (dec < 1.e-7)
        # Halve an unsuccessful step relative to its last accepted parent.
        reject = active[~accept]
        x[reject] = .5*(old[reject] + x[reject])
        take = accept & ~done
        ids = active[take]
        old[ids] = x[ids]
        prev[ids] = obj[take]
        x[ids] += step[take]
        active = active[~done]
    return x, nit


def exact_fit(init, y, first, prior, start):
    """Damped GN on full quadrature until every H-metric step norm <= TOL."""
    x, warm_n = warm_start(init, y, first, prior, start)
    active = np.arange(len(x))
    prev = np.full(len(x), np.inf)
    old = x.copy()
    nit = np.zeros(len(x), dtype=int)
    cov = np.empty((len(x), *prior.shape))
    norm = np.full(len(x), np.inf)
    rss = np.empty(y.shape[:2])
    for _ in range(20):
        curr = x[active]
        models_now = curr.reshape(-1, 7)
        require(np.all(models_now[:, :4] > -10) and
                np.all(DEPTH[2]+RISE*models_now[:, 4] >= DEPTH[1]+4) and
                np.all(models_now[:, 5]*BOX.gain > -1), "Nonphysical model")
        evaluated = evaluate(init.pool, physical_model, models_now)
        f, j = (np.stack(a)[:, first:] for a in zip(*evaluated))
        obj, step, dec, H, raw = equations(curr, y[active], f, j, prior)
        require(np.isfinite(obj+dec).all(), "Non-finite exact normal equations")
        nit[active] += 1
        accept = obj <= prev[active] + 2.e-10
        done = accept & (dec <= TOL)
        ids = active[done]
        norm[ids], rss[ids] = dec[done], raw[done]
        cov[ids] = np.linalg.inv(H[done])
        if done.all():
            break
        bad = active[~accept]
        x[bad] = .5*(old[bad]+x[bad])
        take = accept & ~done
        ids = active[take]
        old[ids] = curr[take]
        prev[ids] = obj[take]
        x[ids] += step[take]
        active = active[~done]
    require(np.all(norm <= TOL), "Full-quadrature fit failed stationarity check")
    # trace((I-S)^2), S=J H^-1 J', is the noise contribution to residual
    # sum of squares for a locally linear smoother, not a fit variance multiplier.
    m = cov @ prior
    rdf = y.shape[1]*y.shape[2] - prior.shape[0] + np.einsum("nij,nji->n", m, m)
    require(np.all(rdf > 0), "Non-positive effective residual degrees of freedom")
    return dict(x=x, cov=cov, rss=rss, rdf=rdf, gn_norm=norm, warm=warm_n, exact=nit)


def pair_result(fit, n_gates, independent):
    """Form the depth contrast with the correct cross-epoch covariance."""
    if independent:
        n = len(SCENARIOS)*N
        a = np.tile(np.arange(N), len(SCENARIOS))
        b = np.arange(N, N+n)
        z1 = DEPTH[2]+RISE*fit["x"][a, 4]
        z2 = DEPTH[2]+RISE*fit["x"][b, 4]
        v1 = RISE**2*fit["cov"][a, 4, 4]
        v2 = RISE**2*fit["cov"][b, 4, 4]
        cross = np.zeros(n)
        rss = fit["rss"][:, 0][np.c_[a, b]]
        df = fit["rdf"][a]+fit["rdf"][b]
        diag = {k: np.maximum(fit[k][a], fit[k][b]) for k in ("gn_norm", "warm", "exact")}
    else:
        z1, z2 = (DEPTH[2]+RISE*fit["x"][:, [4, 11]]).T
        v1, v2, cross = (RISE**2*fit["cov"][:, [4, 11, 4], [4, 11, 11]]).T
        rss, df = fit["rss"], fit["rdf"]
        diag = {k: fit[k] for k in ("gn_norm", "warm", "exact")}
    dz = z1-z2
    se = np.sqrt(v1+v2-2*cross)
    require(np.all(np.isfinite(se) & (se > 0)), "Invalid posterior SE")
    wald = dz/se
    out = dict(z1_m=z1, z2_m=z2, dz_m=dz, se_m=se, cov_z1_z2_m2=cross,
               wald=wald, reject=wald > WALD_CUT,
               wrms1=np.sqrt(rss[:, 0]/n_gates), wrms2=np.sqrt(rss[:, 1]/n_gates),
               wrms=np.sqrt(rss.sum(1)/(2*n_gates)), residual_df=df, **diag)
    if independent:
        out["naive_reject"] = dz > 1.
    return {k: a.reshape(len(SCENARIOS), N) for k, a in out.items()}


def inversions(init, first, y0, y1):
    # Reuse identical epoch-1 independent solutions, never coupled estimates.
    a = np.concatenate((y0[None], y1), axis=0).reshape(-1, 1, 20)[:, :, first:]
    ind = exact_fit(init, a, first, precision(None), np.zeros((len(a), 7)))
    fits = {"inv_indep": pair_result(ind, 20-first, True)}
    repeated = np.tile(y0, (len(SCENARIOS), 1))
    joint = np.stack((repeated, y1.reshape(-1, 20)), axis=1)[:, :, first:]
    x = np.c_[np.tile(ind["x"][:N], (len(SCENARIOS), 1)), ind["x"][N:]]
    for method, coupling in COUPLING.items():
        fit = exact_fit(init, joint, first, precision(coupling), x)
        fits[method] = pair_result(fit, 20-first, False)
    return fits


def check_jacobian(op, truth):
    # Five-point central differences of the unmodified Square.predict operator,
    # not of the analytic implementation. Test each column, not just one norm.
    xextra = np.array([-.7, .4, -.5, .6, .75, -.2, 1.35])
    h = .003
    checks = {}
    for name, x in zip((*SCENARIOS, "off_grid"), np.vstack((truth, xextra))):
        y, jac = op.exact(x)
        ref = op.reference(x)
        fd = np.stack([(op.reference(x-2*d) - 8*op.reference(x-d)
                        + 8*op.reference(x+d) - op.reference(x+2*d))/(12*h)
                       for d in h*np.eye(7)], axis=-1)
        dif = np.max(abs(y-ref))
        require(dif < 1.e-8, "Forward operator disagrees with original Square")
        rec = dict(scaled_parameters=x.tolist(), max_abs_error_sd=float(dif))
        for key, ids in GATE_SETS.items():
            idx = np.array(ids)-1
            err = np.linalg.norm(jac[idx]-fd[idx], axis=0)/np.linalg.norm(fd[idx], axis=0)
            require(np.all(err < 1.e-6), f"Jacobian check failed: {name}/{key}")
            rec[key] = err.tolist()
        checks[name] = rec
    worst = max(max(row[k]) for row in checks.values() for k in GATE_SETS)
    return dict(stencil="5-point centered against forward.Square.predict",
                step_in_scaled_units=h, max_relative_column_error=worst,
                checks=checks)


def orthogonal_rows(seeds):
    rows = []
    for u in np.array(seeds):
        for r in rows:
            u -= (r @ u)*r
        rows.append(u/np.linalg.norm(u))
    b = np.asarray(rows)
    np.testing.assert_allclose(b @ b.T, np.eye(len(b)), rtol=0, atol=1.e-12)
    return b


def load_rules(op, late):
    """Finite-quadrature thresholds, not the untransferred polynomial cuts."""
    full = models.load(ROOT / "results/implications.json")
    cert = models.load(OUT / "A-ind-late.json")
    require(full["model_sha256"] == statistic.DATA["model_sha256"] and
            full["read_finite_proof"] and tuple(cert["gates"]) == models.LATE
            and cert["profile"] == "A" and cert["noise"] == "ind",
            "Unexpected threshold certificate")
    contrasts = read_csv(ROOT / "quadratic/linear_inputs/contrasts.csv")
    require(tuple(int(r["gate"]) for r in contrasts) == models.ALL, "Bad linear rule")
    np.testing.assert_allclose(op.base, [float(r["base"]) for r in contrasts],
                               rtol=1.e-11, atol=0)
    a = np.array([float(r["contrast"]) for r in contrasts])
    b = np.array(late["linear"]["direction"])
    b /= np.linalg.norm(b)  # the subset proof normalizes this seed
    require(abs(np.linalg.norm(a)-1.) <= 1.e-12, "Unexpected full linear scaling")
    tq = float(full["quadratic_threshold"])
    require(abs(tq-statistic.threshold(float(full["assumed_radius_per_side"]))) < 1.e-14,
            "Inconsistent full quadratic threshold")
    return {
        "all_20": dict(linear=a, linear_cut=float(full["linear_threshold"]),
                       quadratic_cut=tq, rows=statistic.ROWS,
                       origin=statistic.ORIGIN, A=statistic.A),
        "late_7_20": dict(linear=b, linear_cut=cert["linear"]["finite"]["threshold"],
                          quadratic_cut=cert["quadratic"]["finite"]["threshold"],
                          rows=orthogonal_rows(late["seed_rows"]),
                          origin=np.array(late["origin"]), A=np.array(late["A"]))}


def quadratic_probability(mu, A, cut, order):
    """Pointwise cross-check: integrate out the independent axial variate."""
    nodes, w = np.polynomial.hermite_e.hermegauss(order)
    grid = np.stack(np.meshgrid(*([nodes]*len(A)), indexing="ij"), axis=-1)
    wts = np.prod(np.meshgrid(*([w/np.sqrt(2*np.pi)]*len(A)), indexing="ij"), axis=0)
    u = grid.reshape(-1, len(A))[None]+mu[:, None, 1:]
    quad = np.sum(u*(u @ A), axis=-1)
    return ndtr(mu[:, :1] - quad + np.trace(A) - cut) @ wts.ravel()


def detectors(key, rule, observed, means):
    idx = np.array(GATE_SETS[key])-1
    x, m = observed[..., idx], means[:, idx]
    u, A = rule["linear"], rule["A"]
    origin, B = rule["origin"], rule["rows"]
    p = (x-origin) @ B.T
    w = p[..., 1:]
    quadratic = p[..., 0] - np.sum(w*(w @ A), axis=-1) + np.trace(A)
    if key == "all_20":
        np.testing.assert_allclose(quadratic, statistic.score(x), rtol=0, atol=1.e-12)
    proj = (m-origin) @ B.T
    cut = rule["quadratic_cut"]
    probs = quadratic_probability(proj, A, cut, 16)
    np.testing.assert_allclose(probs, quadratic_probability(proj, A, cut, 10),
                               atol=1.e-12, rtol=0)
    exact = {"linear": ndtr((m @ u-rule["linear_cut"])/np.linalg.norm(u)),
             "quadratic": probs}
    scores = {"linear": x @ u, "quadratic": quadratic}
    results = {k: dict(score=score, reject=score > rule[k+"_cut"])
               for k, score in scores.items()}
    return results, exact


def synthetic(op, truth, v, main):
    mu = np.array([op.reference(x) for x in truth])
    diff_mean = mu/np.sqrt(2)
    d0, d1 = [np.linalg.norm(diff_mean[i+1]-diff_mean[i]) for i in (0, 2)]
    np.testing.assert_allclose([d0, d1],
                               [float(main["nominal_d"]), float(main["pair_d"])],
                               atol=1.e-9, rtol=0)
    rng = np.random.Generator(np.random.PCG64(SEED))
    noise = rng.standard_normal((N, 2, 20))
    # Paired common random numbers ACROSS truth states, masks, and methods;
    # all trials, gates, and the two epoch errors within a trial are independent.
    y0 = noise[:, 0]
    y1 = mu[:, None, :] + noise[None, :, 1, :]
    x = (y1-y0)*SD*v
    np.testing.assert_allclose(x, (y1-y0)/np.sqrt(2), atol=1.e-12, rtol=0)
    meta = dict(generator="numpy.random.PCG64", seed=SEED, shape=list(noise.shape),
                standard_noise_sha256=hashlib.sha256(noise.astype("<f8").tobytes()).hexdigest(),
                independent_axes=["trial", "epoch", "gate"],
                paired_across=["scenario", "gate set", "method"],
                log_noise_sd_epoch=SD.tolist(), difference_whitener_diagonal=v.tolist(),
                nominal_distance=float(d0), adverse_distance=float(d1))
    return y0, y1, x, diff_mean, meta


def quantiles(x):
    q = np.percentile(x, [5, 25, 50, 75, 95], method="linear")
    return dict(p05=float(q[0]), p25=float(q[1]), median=float(q[2]),
                p75=float(q[3]), p95=float(q[4]), iqr=float(q[3]-q[1]))


def empirical(flags, metric):
    k = int(np.count_nonzero(flags))
    p = k/N
    z = 1.959963984540054
    den = 1+z*z/N
    mid = (p+z*z/(2*N))/den
    rad = z*np.sqrt(p*(1-p)/N+z*z/(4*N*N))/den
    return {"reject_count": k, "n": N, metric: p,
            "wilson_95": [max(0., float(mid-rad)), min(1., float(mid+rad))]}


def summarize(fits, probs, n_gates):
    summary = {}
    for i, name in enumerate(SCENARIOS):
        metric = "power" if i % 2 else "false_alarm_rate"
        by_method = summary[name] = {}
        for method, results in fits.items():
            z = {k: a[i] for k, a in results.items()}
            entry = by_method[method] = empirical(z["reject"], metric)
            if method in probs:
                entry["pointwise_gaussian_check"] = float(probs[method][i])
                continue
            rss = np.sum(z["wrms"]**2)*2*n_gates
            entry.update(dz_m=quantiles(z["dz_m"]), posterior_se_m=quantiles(z["se_m"]),
                         wrms=quantiles(z["wrms"]),
                         pooled_wrms=float(np.sqrt(rss/(2*N*n_gates))),
                         pooled_wrms_residual_df=float(np.sqrt(rss/z["residual_df"].sum())),
                         converged=int(np.count_nonzero(z["gn_norm"] <= TOL)),
                         max_gn_step_norm=float(z["gn_norm"].max()),
                         max_exact_evaluations=int(z["exact"].max()),
                         median_initializer_iterations=float(np.median(z["warm"])))
            if method == "inv_indep":
                by_method["inv_indep_naive"] = empirical(z["naive_reject"], metric)
    return summary


def rows_for(key, fits):
    for i, scenario in enumerate(SCENARIOS):
        for j in range(N):
            row = dict(gate_set=key, scenario=scenario, realization=j+1,
                       true_dz_m=(i % 2)*RISE)
            for method, values in fits.items():
                for field, arr in values.items():
                    a = arr[i, j]
                    row[method+"_"+field] = int(a) if arr.dtype.kind in "biu" else float(a)
            yield row


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata(op, truth, means, noise, rules, jac):
    sources = ["sweep/models.py", "code/decision.py", "code/forward.py", "finite/green.py",
               "data/Gate_times.txt", "data/Waveform.txt", "data/output_uncertainty.csv",
               "quadratic/model.npz", "quadratic/witness.json", "quadratic/statistic.py",
               "quadratic/linear_inputs/contrasts.csv", "results/main.csv",
               "results/implications.json", "sweep/inputs/A-ind-late.json",
               "results/sweep/A-ind-late.json"]
    scenarios = {}
    for i, (name, p) in enumerate(zip(SCENARIOS, truth*SCALE)):
        scenarios[name] = dict(rise_m=float(-p[4]), conductivity_fraction=p[:4].tolist(),
                               gain_fraction=float(p[5]), timing_us=float(p[6]),
                               followup_depth_m=float(DEPTH[2]+p[4]),
                               whitened_difference_mean=means[i].tolist())
    methods = dict(
        inv_indep="Separate MAP fits; Var(dz) = V1 + V2.",
        inv_indep_naive="Same independent fits, not a size-calibrated rule.",
        inv_lci="Joint MAP; Var(dz) = V1 + V2 - 2 Cov(z1,z2). Temporal differences "
                "of four conductivity fractions and gain only. No depth or timing tie.",
        linear="Frozen single contrast on whitened follow-up minus baseline.",
        quadratic="For y=rows@(whitened_difference-origin), w=y[1:], "
                  "S=y[0]-w.T@A@w+trace(A). Finite-quadrature thresholds.",
        decision="Strict > for all rules. Positive dz = z1 - z2 is a rise.",
        wald_cut=WALD_CUT, naive_cut_m=1.,
        priors=dict(center="Nominal Model A, zero gain offset and delay, flat depth.",
                    independent_sd_per_epoch=dict(conductivity_fraction=BOX.change,
                                                  gain_fraction=BOX.gain, timing_us=BOX.time),
                    soft_not_box_constraints=True,
                    additional_difference_sd={
                        k: dict(conductivity_fraction=BOX.change*t, gain_fraction=BOX.gain*t)
                        for k, t in COUPLING.items()}),
        thresholds={k: dict(linear=float(r["linear_cut"]), quadratic=float(r["quadratic_cut"]))
                    for k, r in rules.items()})
    return dict(
        n_per_scenario=N, gate_sets={k: list(g) for k, g in GATE_SETS.items()},
        baseline=dict(profile="A", rho_ohm_m=list(RHO), depths_m=list(DEPTH),
                      gate_centres_us=(GATES[:20]*1.e6).tolist(),
                      minus_dBz_dt_per_unit_current=op.base.tolist(),
                      gain_fraction=0., timing_us=0.),
        scenarios=scenarios, noise=noise, methods=methods,
        solver=dict(
            name="Damped Gauss-Newton with total-degree Green-function initialization",
            parameter_order=["c1", "c2", "c3", "c4", "depth_offset_m", "gain", "timing_us"],
            parameter_scale=SCALE.tolist(),
            exact_objective="sum of squared epoch log residuals divided by gate variances "
                            "plus squared standardized prior and coupling residuals",
            stopping="sqrt(g.T @ inv(H) @ g) <= tolerance on full Square quadrature; "
                     "g is the gradient of half the objective. No unconverged trials retained.",
            tolerance=TOL, covariance="inv(H) where H = J.T @ J + prior_precision. "
                                      "Known log noise; no residual rescaling or LM term.",
            wrms="sqrt(total data-only squared standardized residuals / (2 * gate_count))",
            pooled_wrms_residual_df="Pooled RSS divided by pooled trace((I-J inv(H) J.T)^2), "
                                    "then square root. Local noise-only adjustment.",
            diagnostic_counts="For independent epochs iteration counts and step norms are "
                              "the larger of the two. Joint counts refer to both epochs."),
        interpretation=[
            "Adverse states use the same full-20 witness under both designs. "
            "These are pointwise rates, not optimized late-pair or uniform guarantees.",
            "The Wald cutoff is nominal. Fixed nuisance offsets can cause size distortion. "
            "The 1 m rule has no nominal size.",
            "Wilson intervals are marginal Monte Carlo intervals. Pointwise Gaussian checks "
            "use a normal tail (linear) or Gaussian quadrature (quadratic), not observations.",
            "dz quantiles use linear interpolation. IQR is p75-p25. The naive rule reuses "
            "inv_indep depth estimates. Detectors do not estimate depths."],
        jacobian=jac, input_sha256={p: sha(ROOT/p) for p in sources}, results={})


def write_results(rows, summary):
    require(len(rows) == N*len(SCENARIOS)*len(GATE_SETS), "Missing paired trials")
    with CSV_FILE.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary["paired_rows"] = len(rows)
    summary["csv_sha256"] = sha(CSV_FILE)
    models.save(JSON_FILE, summary)
    # Reopen both files and verify every value, including the index and decisions.
    require(models.load(JSON_FILE) == summary, "JSON round-trip failure")
    stored = read_csv(CSV_FILE)
    require(len(stored) == len(rows), "Truncated CSV")
    for before, after in zip(rows, stored):
        require(all(str(x) == after[k] for k, x in before.items()), "CSV mismatch")


def main(pool=None):
    t0 = perf_counter()
    truth, v, paper, late = inputs()
    op = operator()
    rules = load_rules(op, late)
    jac = check_jacobian(op, truth)
    y0, y1, observed, means, noise = synthetic(op, truth, v, paper)
    summary = metadata(op, truth, means, noise, rules, jac)
    print(f"N={N}; worst FD relative column error {jac['max_relative_column_error']:.3g}; "
          f"hard-pair distance {noise['adverse_distance']:.12f}", flush=True)
    init = Initializer(pool)
    print(f"Initialized {init.count} Green nodes in {perf_counter()-t0:.1f}s", flush=True)
    rows = []
    for key, gates in GATE_SETS.items():
        fits = inversions(init, gates[0]-1, y0, y1)
        detectors_out, probs = detectors(key, rules[key], observed, means)
        fits.update(detectors_out)
        summary["results"][key] = summarize(fits, probs, len(gates))
        rows.extend(rows_for(key, fits))
        print(f"{key} ({perf_counter()-t0:.1f}s), counts in scenario order:", flush=True)
        for method in summary["results"][key][SCENARIOS[0]]:
            counts = [summary["results"][key][s][method]["reject_count"] for s in SCENARIOS]
            print(f"  {method}: {counts}", flush=True)
    write_results(rows, summary)
    print(f"Verified {len(rows)} paired rows and summary in {perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, choices=(1, 2, 3, 4),
                        help="Single-threaded numerical processes (default: 1).")
    jobs = parser.parse_args().jobs
    with (ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext()) as pool:
        main(pool)
