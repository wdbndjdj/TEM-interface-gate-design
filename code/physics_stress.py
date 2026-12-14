"""Stress the *fixed* published quadratic test under direct TEM mean changes.

Dependencies are numpy, scipy, libdlf, forward.py, decision.py and statistic.py.
Read the accompanying notes before interpreting finite witnesses as bounds.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
for folder in (HERE.parent, HERE.parents[1] / "research"):
    if (folder / "quadratic" / "witness.json").is_file():
        sys.path[:0] = [str(folder / "code"), str(folder / "quadratic")]
        break

import numpy as np
from scipy.optimize import minimize, brentq, least_squares
from scipy.special import roots_hermitenorm, ndtr, ndtri
from decision import Design, Spec, field_spec, whitening, thickness, basis, transform, evaluate
from forward import DATA, GATES, Square, gate_matrix
import statistic as test

PLAN = Design()
INDEX, W, V = whitening(PLAN)
V4 = V @ test.ROWS.T
ZERO = field_spec()
S = Square()
CHECK = Square(nk=28, na=384, nr=7, grid_factor=2, filt="wer_201_2018")
MED = np.median(np.loadtxt(DATA / "output_data.csv", skiprows=1), axis=1)[INDEX]
LIMIT = test.threshold()
TARGET = 2.0
ORDER = 4
NODES, INV = basis(ORDER)
assert np.max(abs(test.ROWS @ test.ROWS.T - np.eye(4))) < 1.e-13
assert np.allclose(test.A, test.A.T) and np.array_equal(INDEX, np.arange(20))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(None)
def quadrature(n):
    x, w = roots_hermitenorm(n)
    w = w / np.sqrt(2*np.pi)
    g = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
    prob = np.einsum("i,j,k->ijk", w, w, w).ravel()
    assert abs(prob.sum() - 1) < 1e-13
    return g, prob


def reject(y, n=16, threshold=LIMIT, gradient=False):
    """Condition on the last three independent standard normal coordinates."""
    g, prob = quadrature(n)
    a = (g + y[1:]) @ test.A
    z = y[0] - np.sum(a * (g+y[1:]), axis=1) + np.trace(test.A) - threshold
    p = prob @ ndtr(z)
    if not gradient:
        return float(p)
    pdf = prob * np.exp(-.5*z*z) / np.sqrt(2*np.pi)
    return float(p), np.r_[pdf.sum(), -2*(pdf @ a)]


def cutoff(y, target):
    return brentq(lambda t: reject(y, threshold=t) - target, -30, 30, xtol=1e-12)


def moments(y):
    w = y[..., 1:]
    a = w @ test.A
    avg = y[..., 0] - np.sum(w*a, axis=-1)
    var = 2*np.sum(test.A**2) + 4*np.sum(a*a, axis=-1)
    return avg, var


def bound(y, target):
    """Analytical checks independent of quadrature, conditional on the mean.

    Retain the linear Gaussian term a.G exactly. Expand to first order only
    in Q=tr(A)-G'AG. Gaussian integration by parts twice gives the correction
    below. The Taylor error is bounded by phi(1) Var(Q)/2. See README.md.
    """
    loc, _ = moments(y)
    a = -2*test.A @ y[1:]
    sd = np.sqrt(1+a@a)
    c = (a @ test.A @ a)/sd**3
    remainder = .242*np.sum(test.A**2)
    z = (loc-LIMIT)/sd
    approx = ndtr(z) - c*(z*z-1)*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    # A threshold-independent bound uses sup |phi''| < 0.4.
    e = remainder + .4*abs(c)
    assert e < min(target, 1-target)
    return (loc-sd*ndtri(target+e), loc-sd*ndtri(target-e),
            max(0., approx-remainder), min(1., approx+remainder))


@lru_cache(maxsize=3000)
def green(solver, rho, depth, side, c):
    spec = Spec(rho=rho, depth=depth)
    return solver.green(np.array(rho) / (1 + PLAN.change*np.array(c)),
                        thickness(spec, TARGET * side))


@lru_cache(maxsize=320)
def matrix(solver, phase, frac, tau, fixed_width):
    delay = phase + PLAN.time*tau
    n = 16 if solver is CHECK else 10
    if fixed_width and frac:
        # Constant physical aperture across epochs. Centre alone moves with time.
        x, w = np.polynomial.legendre.leggauss(12 if solver is CHECK else 6)
        times = GATES[:, None] * (1 + .5*frac*x) + delay*1.e-6
        m = gate_matrix(times.ravel(), solver.knots, n=n)
        m = np.einsum("gbk,b->gk", m.reshape(len(GATES), len(x), -1), w/2)
    else:
        m = solver.matrix(delay, "full", frac, n)
    return m[INDEX]


def response(spec, side, x, fixed=False, solver=S):
    return matrix(solver, spec.phase_us, spec.fraction, x[4], fixed) @ green(
        solver, spec.rho, spec.depth, side, tuple(x[:4]))


def physical(spec, side, x, fixed=False, solver=S):
    assert np.all(np.abs(x) <= 1.+1.e-12)
    a = response(spec, 0, np.zeros(6), fixed, solver)
    b = response(spec, side, x, fixed, solver)
    assert np.all(a > 0) and np.all(b > 0)
    obs = W @ np.log(b/a) + np.log1p(x[5]*PLAN.gain)*V
    return obs, test.projected(obs)


@lru_cache(maxsize=8)
def grid(rho, depth, side):
    return np.stack([green(S, rho, depth, side, c)
                     for c in product(NODES, repeat=4)])


def surrogate(spec, side, fixed):
    timing = np.vstack([matrix(S, spec.phase_us, spec.fraction, t, fixed) for t in NODES])
    pred = (grid(spec.rho, spec.depth, side) @ timing.T).reshape(-1, 20)
    ref = response(spec, 0, np.zeros(6), fixed)
    assert np.all(pred > 0)
    projected = test.projected(np.log(pred/ref) @ W.T)
    coeff = transform(projected.reshape((ORDER+1,)*5 + (4,)), [INV]*5)

    def point(x):
        z, jac = evaluate(coeff, x[:5], True)
        z = z + np.log1p(x[5]*PLAN.gain)*V4
        return z, np.column_stack([jac, PLAN.gain / (1+x[5]*PLAN.gain)*V4])

    return projected, point


def starts(side, projected):
    coords = np.asarray(list(product(NODES, repeat=5)))
    gains = np.array([-1., 1.])
    y = projected[:, None, :] + np.log1p(gains*PLAN.gain)[None, :, None]*V4
    avg, nu = moments(y)
    # Only used to choose starts. All optimizations use conditional quadrature.
    approx = (avg-LIMIT)/np.sqrt(1+nu)
    sign = 2*side-1
    active = [np.r_[test.DATA["pair_normalized"][side], -sign], np.zeros(6)]
    for k in np.argsort(sign*approx.ravel()):
        i, j = divmod(k, 2)
        z = np.r_[coords[i], gains[j]]
        if min(np.linalg.norm(a-z) for a in active) > .92:
            active.append(z)
        if len(active) >= 12:
            break
    return active


def find(spec, side, fixed):
    """Optimize over physical nuisance parameters only. Keep the score fixed."""
    projected, point = surrogate(spec, side, fixed)
    sign = 2*side-1
    def objective(x):
        y, jac = point(x)
        p, dp = reject(y, 6, gradient=True)
        return sign*p, sign*(dp @ jac)
    def direct(x):
        return sign*reject(physical(spec, side, x, fixed)[1], 8)
    bounds = [(-1., 1.)]*6
    pool = []
    for x in starts(side, projected):
        sol = minimize(objective, x, jac=True, method="SLSQP", bounds=bounds,
                       options=dict(ftol=1e-13, maxiter=130))
        pool += [(objective(x)[0], x), (sol.fun, np.clip(sol.x, -1., 1.))]
    distinct = []
    for _, x in sorted(pool, key=lambda e: e[0]):
        if not distinct or min(np.linalg.norm(x-a) for a in distinct) > .01:
            distinct.append(x)
        if len(distinct) == 3:
            break
    candidates = [(direct(x), x) for x in distinct]
    val, x = min(candidates, key=lambda e: e[0])
    sol = minimize(direct, x, method="SLSQP", bounds=bounds,
                   options=dict(ftol=1e-12, maxiter=40, eps=1e-5))
    candidates.append((sol.fun, np.clip(sol.x, -1., 1.)))
    _, winner = min(candidates, key=lambda e: e[0])
    return winner


def scenarios():
    yield "A", ZERO, False
    for f in (.025, .05, .10, .20):
        yield f"width_{100*f:g}pct", replace(ZERO, fraction=f), False
    for f in (.10, .20):
        yield f"width_{100*f:g}pct_fixed", replace(ZERO, fraction=f), True
    for t in (.01, -.01, .05, -.05, .1, -.1, 4.):
        yield f"phase_{t:+g}us", replace(ZERO, phase_us=t), False
    yield "B", Spec((12.95, 82.83, 19.82, 7.26), (5., 25., 60.)), False
    path = DATA.parent / "results" / "fit" / "models.csv"
    with path.open(encoding="utf-8") as stream:
        rows = {r["model"]: r for r in csv.DictReader(stream)}
    for key in ("fixed4_C", "fixed4_A", "fixed4_A_weighted", "fixed4_A_free_delay",
                "variable4_200", "variable4_100"):
        row = rows[key]
        rho = tuple(map(float, row["rho_ohm_m"].split()))
        depth = tuple(map(float, row["z_m"].split()))
        yield key, Spec(rho, depth, phase_us=float(row["delay_us"])), False

    # Fit absolute-amplitude medians once under a finite aperture. Only the
    # hypothetical true background changes. No statistic or threshold is fitted.
    for f in (.10, .20):
        spec = replace(ZERO, fraction=f)
        def residual(logrho):
            pred = response(replace(spec, rho=tuple(np.exp(logrho))), 0, np.zeros(6))
            return np.log(pred/MED)
        result = least_squares(residual, np.log(spec.rho), diff_step=2e-5,
                               bounds=np.log([[3, 30, 8, 1], [70, 300, 50, 15]]),
                               ftol=1e-11, xtol=1e-11, gtol=1e-11)
        assert result.success
        yield f"width_{100*f:g}pct_fit", replace(spec, rho=tuple(np.exp(result.x))), True


def numbers(a):
    return " ".join(str(float(x)) for x in a)


def simple_points(label, side):
    """Controlled examples with zero relative timing and gain changes."""
    if label in ("A", "B", "fixed4_C", "variable4_100"):
        for pct in (2, 3, 5, 10):
            v = (1-2*side)*(pct/100)/PLAN.change
            yield f"two_blocks_{pct}pct", np.r_[v*np.array([-1, -1, 1, 1]), 0., 0.]
            yield f"layer3_{pct}pct", np.r_[0., 0., v, 0., 0., 0.]


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    summary, points = [], []
    for label, spec, fixed in scenarios():
        rms = np.mean((response(spec, 0, np.zeros(6), fixed)/MED-1)**2)**.5*100
        meta = dict(case=label, rho_ohm_m=numbers(spec.rho), depths_m=numbers(spec.depth),
                    phase_us=spec.phase_us, width_fraction=spec.fraction,
                    width_mode=("fixed" if fixed else "scaled") if spec.fraction else "point",
                    baseline_rms_pct=rms)
        results = []
        for side in (0, 1):
            xbest = find(spec, side, fixed)
            pair = np.r_[test.DATA["pair_normalized"][side], 1-2*side]
            for kind, x in [("adverse", xbest), ("published_pair", pair), ("zero", np.zeros(6)),
                            *simple_points(label, side)]:
                obs, y = physical(spec, side, x, fixed)
                obs2, y2 = physical(spec, side, x, fixed, CHECK)
                p = reject(y)
                avg, nu = moments(y)
                cut = .8 if side else .05
                lo, hi, p_lo, p_hi = bound(y, cut)
                row = dict(case=label, side=side, rise_m=TARGET*side, point=kind,
                           **{f"c{j+1}": x[j]*PLAN.change for j in range(4)},
                           tau_us=x[4]*PLAN.time, relative_gain=x[5]*PLAN.gain,
                           threshold=LIMIT, false_alarm=p if side == 0 else "",
                           power=p if side else "", miss=1-p if side else "",
                           p_reject=p, p_reject_guard005=reject(y, threshold=LIMIT+.005),
                           p_reject_gh8=reject(y, 8), p_reject_check=reject(y2),
                           check_white_l2=np.linalg.norm(obs2-obs),
                           score_mean=avg, score_var=1+nu,
                           p_lower=p_lo, p_upper=p_hi,
                           cutoff=cutoff(y, cut), cutoff_lower=lo, cutoff_upper=hi,
                           **{f"y{j}": y[j] for j in range(4)})
                assert abs(reject(y, 8)-p) < 1.e-9
                assert row["p_lower"] <= p <= row["p_upper"]
                assert lo < row["cutoff"] < hi
                assert abs(test.score(obs) - np.trace(test.A) - avg) < 1.e-11
                points.append(row)
                if kind == "adverse":
                    results.append(row)
        a, b = results
        summary.append(dict(**meta, false_alarm=a["false_alarm"], power=b["power"], miss=b["miss"],
                            false_alarm_guard005=a["p_reject_guard005"], power_guard005=b["p_reject_guard005"],
                            false_alarm_check=a["p_reject_check"], power_check=b["p_reject_check"],
                            min_cutoff_H0=a["cutoff"], max_cutoff_H1=b["cutoff"],
                            cutoff_gap=a["cutoff"]-b["cutoff"],
                            conservative_gap=a["cutoff_lower"]-b["cutoff_upper"]))
        print(f"{label:25s} RMS {rms:7.3f}%   H0 {a['false_alarm']:.8f}   H1 {b['power']:.8f}   gap {summary[-1]['cutoff_gap']:+.6f}", flush=True)
        save(dest / "physics_stress.csv", summary)
        save(dest / "physics_witnesses.csv", points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=(
        DATA.parent / "results" / "physics_stress" if HERE.name == "code" else HERE))
    run(parser.parse_args().output)
