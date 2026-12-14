"""Model A: early noise, final turn-off duration and reference-depth sensitivity.

Run: python -B data_work/sweep/early_robustness.py   (or --check to audit output).
Q <= optimal worst-case power <= U; L is an upper bound for linear rules.
All bounds refer to the finite quadrature experiment, not the interpolation
polynomial. Search only proposes rules and feasible witnesses. The verification
uses the continuous nuisance boxes, including gain and timing, on both sides.
"""
import os
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"
sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("Verification requires assertions; do not use -O.")

import argparse
import csv
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sweep.models import ALL, INPUT, LATE, OUT, PROFILES, ROOT, digest, load, save
from sweep import correlation, design, enclose as enc, report, verify
from sweep.enclose import I, cc, cdf, dot, down, fp, interval, norm, quantile, up
import arithmetic as ar
import arithmetic_bounds
import decision
import finite_check as fc
import forward
import implications

NOISE = "early_noise_inflation.csv"
SENS = "ramp_and_z0_sensitivity.csv"
SUMMARY = "early_robustness_summary.json"
MULT = (1., 1.25, 1.5, 1.75, 2., 2.5, 3., 4., 5.)
RAMPS = (.70, .85, 1., 1.15, 1.30)
DEPTHS = (55., 57.5, 60., 62.5, 65.)
RHO, DEPTH, RISE = PROFILES["A"]
TAGS = {"full": ALL, "late": LATE}
R = correlation.matrices()
A0, C0, V = fc.read_inputs()
ENGINE = forward.Square()
WAVE = ROOT / "data" / "Waveform.txt"
TARGET = .80


def instrument_hash(a):
    h = sha256()
    for k, v in sorted(a.items()):
        h.update(str((k, v.dtype.str, v.shape)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def instrument(ramp):
    """Keep t=0 (start), gate centres, prehistory and current knots fixed."""
    pulse = forward.PULSE.copy()
    idx = pulse[:, 0] >= 0
    assert pulse[idx][0, 0] == 0 and pulse[-1, 1] == 4e-6 and pulse[-1, 3] == 0
    pulse[idx, :2] *= ramp  # same physical waveform at the two epochs
    assert np.array_equal(pulse[:-1, 1], pulse[1:, 0])
    # As in finite/make_inputs.py; the stored spatial and spline data do not change.
    x, w = forward.gauss(10, 0., 1.)
    t0, t1, i0, i1 = pulse[pulse[:, 2] != pulse[:, 3]].T
    tau = t0[:, None] + (t1-t0)[:, None]*x
    ages = forward.GATES[:20, None] - tau.ravel()
    weights = ((i0-i1)[:, None]*w).ravel()
    assert np.min(ages) - 1e-7 > ENGINE.knots[0]
    a = dict(A0, W=weights[None, :]*ages**(-2.5), log_age=np.log(ages), e=1e-7/ages)
    if ramp == 1.:
        for k in ("W", "log_age", "e"):
            np.testing.assert_allclose(a[k], A0[k], rtol=5e-14, atol=0)
        a = A0
    return a, pulse


def clock(a):
    """Use the paper's Taylor disks, with full crossing bounds for e up to 1/40.

    Longer ramps can exceed timing.py's 0.02 cutoff. Its degree-j coefficient
    is homogeneous in e of order j. Compute at e/2, expand the enclosed disks
    by exactly 2**j, and recompute ALL potential branch crossings at full e.
    The Cauchy tail 6*(2e)^13/(1-2e) grows by at most 2**13 * 39/38.
    The jump multiplier (1-e)^(-5/2) is bounded by 1.07, not 1.06.
    """
    e = a["e"]
    if e.max() < .02:
        return fc.timing(a)
    assert np.all((0 < e) & (e < .025))
    assert F(107, 100)**2 > F(40, 39)**5 and F(104, 100) > F(39, 38)
    half, tail, (jumps, _, _, _) = fc.timing(dict(a, e=e/2))
    factors = (2.**np.arange(13))[:, None, None]
    full = ar.Ball(half.c*factors, half.r*factors)
    lam, knots = a["log_age"], a["knots"][5:-5]
    radius = ar.up(e/(1.-e))
    assert np.all(lam-radius > knots[0]+1e-10) and np.all(lam+radius < knots[-1]-1e-10)
    d = np.abs(lam[..., None]-knots[1:-1])*(1.-1e-12)-1e-14
    row, col, idx = np.where(d <= radius[..., None])
    span = ar.up(radius[row, col]-d[row, col, idx]+1e-14)
    weight = ar.up(np.abs(a["W"][row, col])*1.07*ar.power(span, 5))
    return full, ar.up(tail*2**13*1.04), (jumps, row, idx, weight)


def thickness(z0):
    return (DEPTH[0], DEPTH[1]-DEPTH[0], z0-DEPTH[1])


@lru_cache(2)
def green_grid(z0, side):
    """Same Lobatto controls as decision.controls; reused across pulse changes."""
    h = np.array(thickness(z0))
    h[-1] -= RISE*side
    nodes, _ = decision.basis(4)
    return np.stack([ENGINE.green(np.asarray(RHO)/(1+.1*np.asarray(c)), h)
                     for c in product(nodes, repeat=4)])


def controls(z0, pulse):
    x, B = decision.basis(4)
    mats = np.stack([forward.gate_matrix(forward.GATES + .1*t*1e-6, ENGINE.knots, pulse)
                     for t in x])
    data = []
    for i in (0, 1):
        y = green_grid(z0, i) @ mats.reshape(-1, len(ENGINE.knots)).T
        assert np.min(y) > 0
        data.append(y.reshape((5,)*5+(-1,))[..., :20])
    nominal = [y[(2,)*5] for y in data]
    base = np.log(nominal[0])
    C = np.stack([(decision.transform(np.log(y), [B]*5)-base)*V for y in data])
    return C, np.log(nominal[1]/nominal[0])*V


@lru_cache(1)
def setup():
    return fc.inputs(A0, DEPTH[0])


@lru_cache(2)
def uniform_nodes(z0, side):
    # Only the third finite layer changes. Twice every thickness is an
    # exactly representable integer, including half-metre offsets.
    top, middle, bottom = thickness(z0)
    assert all((2*x).is_integer() for x in (top, middle, bottom, RISE))
    return fc.nodes(A0, setup(), side, middle, bottom, RISE)


class Experiment:
    """A fresh forward comparison for each distinct (pulse, true z0)."""

    def __init__(self, ramp=1., z0=60., verified=None):
        self.ramp, self.z0 = ramp, z0
        self.nominal = (ramp, z0) == (1., 60.)
        self.a, pulse = instrument(ramp)
        C, self.contrast = controls(z0, pulse)
        if self.nominal:
            assert np.max(np.abs(C-C0)) < 2e-6
            C = C0  # published binary64 controls define the nominal experiment
        self.C = C
        self.states = {}
        ext = not self.nominal
        with np.errstate(all="raise"):
            self.clock = clock(self.a)
            M, end, extra = self.clock
            test = fc.check_transform(C, V, F(1, 4) if ext else F(22, 100))
            if self.nominal:
                # The archived S6 comparison is valid ONLY for the original
                # tensor and instrument. Recheck both hashes before using it.
                ref = load(ROOT/"results"/"finite_check.json")
                assert instrument_hash(self.a) == ref["quadrature_sha256"] == fc.QUAD
                assert digest(C, V) == ref["model_sha256"] == fc.MODEL
                self.cases = ref["cases"]
            elif verified is not None:
                # Reorienting a score does not change its forward experiment.
                assert (ramp, z0) == (verified["ramp_factor"], verified["z0_m"])
                assert instrument_hash(self.a) == verified["quadrature_sha256"]
                assert digest(C, V) == verified["model_sha256"]
                assert test == verified["transform"]
                self.cases = verified["cases"]
            else:
                self.cases = []
                for i in (0, 1):
                    table, err = uniform_nodes(z0, i)
                    if i == 0:
                        ref, dh = fc.reference(M, table, err)
                    self.cases.append(fc.assess(self.a, C, V, i, M, end, extra,
                                                table, err, ref, dh, ext))
        self.audit = dict(ramp_factor=ramp, z0_m=z0, model_sha256=digest(C, V),
                          quadrature_sha256=instrument_hash(self.a), transform=test,
                          max_relative_delay=float(self.a["e"].max()),
                          knot_crossings=len(extra[1]), cases=self.cases)

    def state(self, side, point):
        k = (side, tuple(point))
        if k not in self.states:
            self.states[k] = fp.state(self.a, self.clock, point, side,
                                      thickness(self.z0), RISE)
        return self.states[k]

    def difference(self, pair, sign=1):
        assert sign in (-1, 0, 1)
        g = (cc.log_gain_endpoint(-1)-cc.log_gain_endpoint(1))*sign
        f = fp.logratio(self.state(1, pair[1]), self.state(0, pair[0]))
        return (f+g)*I(V)

    def direct_share(self):
        f = self.difference([[0.]*5]*2, 0)
        lo, hi = map(float, fp.bracket(dot(f[:6], f[:6])*100/dot(f, f), 14))
        y = self.contrast
        share = float(100*(y[:6]@y[:6])/(y@y))
        assert lo-1e-8 <= share <= hi+1e-8
        return dict(early_direct_share_percent=share, early_share_lower_percent=lo,
                    early_share_upper_percent=hi)


def original_full(exp):
    """Replay the special full-20 certificate underlying Table 4, not a refit."""
    assert exp.nominal
    proof = cc.certify()
    assert proof["matches_frozen_model"] and proof["model_sha256"] == fc.MODEL
    transferred = implications.transfer(exp.audit)
    direct = fp.main()  # includes the original five-term linear centroid
    return dict(Q=float(transferred["full_power_interval"][0]),
                U=float(direct["all_20"]["power_upper"]),
                L=float(direct["linear_centroid"]["power_upper"]),
                threshold=transferred["quadratic_threshold"],
                delta=[float(transferred["assumed_radius_per_side"])]*2), baseline_rules()["full"]


def radii(exp, noise, ids, scales):
    """Componentwise transfer before exact marginal whitening (S6)."""
    out = []
    for case in exp.cases:
        e = case["upper_by_gate"]
        sq = sum((F(e[i])/scales[i])**2 for i in ids)/enc.FLOOR[noise]
        b = up(float(sq)**.5 + 1e-13)
        assert b*b >= sq
        out.append(b)
    return out


class Fit:
    def __init__(self, exp, noise, tag, m=1.):
        self.exp, self.noise, self.tag, self.m = exp, noise, tag, m
        self.gates = TAGS[tag]
        self.ids = np.array(self.gates)-1
        scale = [F(str(m))]*6 + [F(1)]*14
        D = np.array(scale, float)
        # chol(D R D)^{-1} = chol(R)^{-1} D^{-1} on any retained subset.
        # Divide BOTH the means and gain vector; never change the empirical R.
        self.X, self.b = design.whiten(exp.C/D, V/D, R[noise], self.gates)
        self.W = enc.whitener(noise, self.gates)
        if m != 1.:
            self.W = self.W * cc.stack(interval(1/scale[i]) for i in self.ids)
        self.delta = radii(exp, noise, self.ids, scale)
        cov = (R[noise]*np.outer(D, D))[np.ix_(self.ids, self.ids)]
        W = np.linalg.inv(np.linalg.cholesky(cov))
        np.testing.assert_allclose(W@V[self.ids], self.b, rtol=1e-12, atol=2e-12)
        np.testing.assert_allclose(W, (self.W.lo+self.W.hi)/2, atol=2e-14, rtol=2e-13)

    def pair(self):
        return design.nearest(self.X, self.b, starts=16)[0]

    def upper(self, pair):
        return enc.power_up(self.W, self.exp.difference(pair), self.ids)["power_upper"]

    def linear_upper(self, rec):
        mix = rec["mixture"]
        total = sum(F(t["weight"]) for t in mix)
        assert total > 0 and all(t["weight"] >= 0 and t["sign"] in (-1, 1) for t in mix)
        centroid = I(0.)
        for t in mix:
            y = self.exp.difference(t["x"], t["sign"])
            centroid = centroid + y*(F(t["weight"])/total)
        return enc.power_up(self.W, centroid, self.ids)["power_upper"]

    def solve(self, need_linear=True, rotate=0.):
        if self.exp.nominal and self.m == 1.:
            if self.noise == "ind" and self.tag == "full":
                return original_full(self.exp)
            rec = load(INPUT/f"A-{self.noise}-{self.tag}.json")
            assert rec["tensor_sha256"] == fc.MODEL and tuple(rec["gates"]) == self.gates
        else:
            z = self.pair()
            rec = design.training(self.X, self.b, z, rotate=rotate)
            rec["gates"] = self.gates
            if need_linear:
                rec["linear"] = design.linear(self.X, self.b)
        C, v = np.ascontiguousarray(self.exp.C[..., self.ids]), V[self.ids]
        D, ks, cover, _ = verify.quadratic_cover(C, v, self.W, rec)
        op = verify.operating_point(D, ks, cover, self.delta)
        out = dict(Q=op["power_lower"], U=self.upper(rec["pair"]),
                   threshold=op["threshold_decimal"], delta=list(map(float, self.delta)))
        assert op["size_upper"] == .05 and 0 < out["Q"] <= out["U"] < 1
        if need_linear:
            lin = verify.bound_linear(C, v, self.W, rec["linear"], self.delta)
            out["L"] = self.linear_upper(rec["linear"])
            assert lin["finite"]["power_lower"] <= out["L"] <= out["U"]
        return out, rec


def comparison(full, late):
    """Gain/deletion is an interval difference, NOT the difference of ceilings."""
    def bounds(x):
        return dict(lower=x["Q"], upper=x["U"])
    lo, hi = report.drop(bounds(full), bounds(late))
    assert 0 <= lo <= hi
    return dict(full_Q=full["Q"], full_U=full["U"], full_L=full["L"],
                late_Q=late["Q"], late_U=late["U"], late_L=late["L"],
                gain_lower_pp=lo, gain_upper_pp=hi)


def reference(noise):
    ref = {t: report.bounds("A", noise, t, "finite") for t in TAGS}
    return comparison(*[dict(Q=r["lower"], U=r["upper"], L=r["linear_upper"])
                        for r in ref.values()])


def check_base(row, noise):
    expected = reference(noise)
    diff = {k: abs(float(row[k])-y)*(1 if k.endswith("_pp") else 100)
            for k, y in expected.items()}
    assert max(diff.values()) < .02, diff
    return dict(reference=expected, absolute_errors_pp=diff, max_error_pp=max(diff.values()))


def crossing(exp, rows):
    """Locate two independently evaluated crossings, not a line through a grid.

    Q ceasing to certify is not proof of impossibility. U below the target
    *is* proof. Independent-noise minimax power is non-increasing by Gaussian
    degradation. No monotonicity assumption on the empirical proxy is needed.
    """
    ind = {r["m_early"]: r for r in rows if r["noise"] == "ind"}
    emp = [r for r in rows if r["noise"] == "emp"]
    assert min(x["late_Q"] for x in emp) > TARGET
    result = {}
    for key, tolerance in (("Q", 1e-6), ("U", 1e-8)):
        left, right = 1., 1.25
        fl, fr = (ind[x]["full_"+key]-TARGET for x in (left, right))
        assert fl >= 0 > fr
        trace = []
        for _ in range(40):
            if right-left <= tolerance:
                break
            # A secant based only on opposite endpoints can converge from
            # one side. Also consider the two latest trials, but retain the
            # certified signs at both ends. Reserve >=32 bisections.
            guess = left+(right-left)*fl/(fl-fr)
            if len(trace) >= 2:
                a, b = trace[-2:]
                if a[key] != b[key]:
                    t = b["m"]-(b[key]-TARGET)*(b["m"]-a["m"])/(b[key]-a[key])
                    if left < t < right:
                        guess = t
            edge = .75*tolerance
            if len(trace) >= 8 or right-left < 2*edge:
                guess = (left+right)/2
            else:
                guess = min(right-edge, max(left+edge, guess))
            x = round(guess, 12)
            assert left < x < right
            fit = Fit(exp, "ind", "full", x)
            if key == "Q":
                val, _ = fit.solve(need_linear=False)
                trace.append(dict(m=x, **val))
            else:
                val = dict(U=fit.upper(fit.pair()))
                trace.append(dict(m=x, **val))
            if val[key] >= TARGET:
                left, fl = x, val[key]-TARGET
            else:
                right, fr = x, val[key]-TARGET
        assert right-left <= tolerance and fl >= 0 > fr, (key, left, right, fl, fr)
        result[key] = dict(m_at_or_above=left, m_below=right,
                           power_at_or_above=fl+TARGET, power_below=fr+TARGET,
                           tolerance_m=tolerance, evaluations=trace)
    lo, hi = result["Q"]["m_at_or_above"], result["U"]["m_below"]
    assert lo < hi
    result["minimax_crossover_bracket"] = [lo, hi]
    return dict(ind=result, emp=dict(crossover=None, late_Q=emp[0]["late_Q"],
                reason="Gates 7-20 alone guarantee >80% for every positive early SD factor."))


def adverse_witness(exp, old, new, threshold, side):
    """A feasible point for the *other* side of a frozen-rule performance bound.

    Optimise a proposal on the polynomial; evaluate it only with finite TE
    recursion. The centred-quadratic remainder is the one in ROBUSTNESS.md.
    No global optimality of this five-variable search is assumed.
    """
    ids = np.asarray(old["gates"])-1
    A = np.asarray(old["A"])
    rows = cc.orthogonal_rows(old["seed_rows"])
    U = np.stack([(u.lo+u.hi)/2 for u in rows])
    origin = np.asarray(old["origin"])
    C = np.ascontiguousarray(exp.C[side][..., ids])
    s = 1-2*side

    def loss(x, g):
        y, J = decision.evaluate(C, x, True)
        p = U @ (y+np.log1p(.005*g)*V[ids]-origin)
        w = p[1:]
        aw = A@w
        scale = np.sqrt(1.+4*aw@aw)
        z = (p[0]-w@aw-float(threshold))/scale
        dw = -2*aw/scale - 4*z*(A@aw)/scale**2
        return -s*z, -s*(J.T@(U[0]/scale + U[1:].T@dw))

    starts = [old["pair"][side], new["pair"][side], np.zeros(5),
              *np.random.default_rng(312011).uniform(-1, 1, (5, 5))]
    best = None
    for g in (s, -s):
        for x in starts:
            r = minimize(loss, x, args=(g,), method="L-BFGS-B", jac=True,
                         bounds=[(-1., 1.)]*5, options=dict(gtol=1e-11, ftol=1e-14))
            if best is None or r.fun < best[0]:
                best = r.fun, np.clip(r.x, -1., 1.).tolist(), g
    _, x, g = best
    ref = exp.state(0, [0.]*5)
    y = fp.logratio(exp.state(side, x), ref) + cc.log_gain_endpoint(g)
    projected = cc.stack(dot(y[ids]*I(V[ids])-I(origin), u) for u in rows)
    w = projected[1:]
    aw = dot(I(A), w)
    a2 = dot(aw, aw)*4
    z = (projected[0]-dot(w, aw)-interval(threshold))/(I(1.)+a2).sqrt()
    f = up(float(norm(I(A.ravel())).hi), 14)
    rem = F(".4")*f*up(float(a2.hi)) + F(".242")*f*f
    lo = down(cdf(F(float(z.lo)), False)-rem)
    hi = up(cdf(F(float(z.hi)), True)+rem)
    return dict(point_normalized=x, gain_sign=g, rejection=[float(lo), float(hi)])


def transfer(exp, original, frozen, new):
    """Fixed coefficients, origin AND threshold; true reference in the log ratio.

    Bound sup H0 rejection and inf H1 rejection separately. Merely observing
    a size upper bound > .05 does not demonstrate a violation.
    """
    t = F(original["threshold"])
    if exp.nominal:
        size_hi, power_lo = .05, original["Q"]
        recal = dict(power_lower=power_lo, threshold_decimal=original["threshold"])
    else:
        fit = Fit(exp, "ind", "full" if len(frozen["gates"]) == 20 else "late")
        ids = fit.ids
        # K multiplies a variance bound; it is not a score coefficient. Keep
        # enough range for both signs of the margins after changing z0.
        fixed = dict(frozen, K=[1.75, 1.5])
        D, ks, cover, _ = verify.quadratic_cover(
            np.ascontiguousarray(exp.C[..., ids]), V[ids], fit.W, fixed)
        # For a margin b and x=||2Aw||^2, (b+k*x)/sqrt(1+x) >= b
        # whenever b <= 2*k. For b < 0 this is immediate, and a negative
        # null margin is essential when the false alarm rate exceeds 50%.
        q = min(t-cover[0]["epsilon"], 2*ks[0])
        y = min(D-cover[1]["epsilon"]-t, 2*ks[1])
        p0 = cdf(-q, True)+cover[0]["remainder"]
        p1 = cdf(y, False)-cover[1]["remainder"]
        d0, d1 = fit.delta
        size_hi = float(up(cdf(quantile(p0, True)+d0, True)))
        power_lo = float(down(cdf(quantile(p1, False)-d1, False)))
        # A distinct, labelled experiment: only the threshold is retuned.
        recal = verify.operating_point(D, ks, cover, fit.delta)
    witnesses = [adverse_witness(exp, frozen, new, t, i) for i in (0, 1)]
    size_lo = witnesses[0]["rejection"][0]
    power_hi = witnesses[1]["rejection"][1]
    assert 0 <= size_lo <= size_hi < 1 and 0 < power_lo <= power_hi <= 1
    status = "certified" if size_hi <= .05 else "violated" if size_lo > .05 else "unresolved"
    return dict(fixed_threshold=str(original["threshold"]), fixed_size_lower=size_lo,
                fixed_size_upper=size_hi, fixed_size_status=status,
                fixed_power_lower=power_lo, fixed_power_upper=power_hi,
                recalibrated_threshold=recal["threshold_decimal"],
                recalibrated_Q=recal["power_lower"]), witnesses


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def noise_study(exp):
    rows = []
    for noise in ("ind", "emp"):
        late, _ = Fit(exp, noise, "late").solve()
        for m in MULT:
            full, _ = Fit(exp, noise, "full", m).solve()
            row = dict(noise=noise, m_early=m, **comparison(full, late),
                       full_threshold=full["threshold"], late_threshold=late["threshold"],
                       full_delta0=full["delta"][0], full_delta1=full["delta"][1])
            rows.append(row)
            if m == 1.:
                test = check_base(row, noise)
                print(noise, "baseline Q/U:", row["full_Q"], row["full_U"],
                      "max error (pp):", test["max_error_pp"], flush=True)
        print(noise, "m=5 Q/U:", row["full_Q"], row["full_U"], flush=True)
    correlation.table(NOISE, rows)
    return grid_summary(exp)


def grid_summary(exp):
    """A completed 18-row grid is a checkpoint even before root refinement."""
    proxy = correlation.prepare(write=False)
    assert np.allclose(np.asarray(proxy["design_sd"])*V, 1., rtol=1e-14, atol=0)
    base, tests = {}, {}
    for row in report.read(NOISE):
        if float(row["m_early"]) != 1.:
            continue
        noise = row["noise"]
        tests[noise] = check_base(row, noise)
        base[noise] = {}
        for tag in TAGS:
            delta = ([float(row["full_delta"+i]) for i in ("0", "1")] if tag == "full"
                     else list(map(float, radii(exp, noise, np.arange(6, 20), [F(1)]*20))))
            values = {k: float(row[tag+"_"+k]) for k in "QUL"}
            base[noise][tag] = dict(**values, threshold=row[tag+"_threshold"], delta=delta)
    out = dict(complete=False, model="A", resistivities_ohm_m=RHO, rise_m=RISE,
               size_ceiling=.05, power_target=TARGET, reference_depth_m=DEPTH[-1],
               baseline=base, baseline_check_pp=tests,
               noise_csv_sha256=file_hash(OUT/NOISE),
               proxy=dict(name="Falster", pairs=proxy["pairs"], retained=proxy["retained"],
                          ridge=proxy["ridge"], matrix_sha256=file_hash(INPUT/"correlation.json")),
               waveform_sha256=file_hash(WAVE), forward_checks=[exp.audit])
    check_noise(out)
    save(OUT/SUMMARY, out)
    return out


def baseline_rules():
    w = load(ROOT/"quadratic"/"witness.json")
    full = dict(w, pair=w["pair_normalized"], K=w["k"], gates=ALL,
                training=dict(distance=w["reference_separation"]))
    return dict(full=full, late=load(INPUT/"A-ind-late.json"))


def tighten_noise(exp, out):
    """At high inflation the third SVD row can miss a confounding direction.

    For loose brackets try the paper's optional third-axis rotation. Reprove
    the new score independently, changing neither the feasible pair nor the
    linear centroid. Rule choice uses the design model, not observed data.
    """
    if "rotation_trials" in out:
        return
    rows = report.read(NOISE)
    trials = []
    for row in rows:
        m, noise = float(row["m_early"]), row["noise"]
        old, ceiling = float(row["full_Q"]), float(row["full_U"])
        if m == 1. or ceiling-old <= .0008:
            continue
        # Deterministic choices from a one-round loss screen. The screen
        # is never used as evidence of power, only to choose the proposal.
        rotation = {("ind", 1.5): .25, ("ind", 1.75): 1.,
                    ("ind", 5.): 3.}.get((noise, m), 2.)
        candidate, _ = Fit(exp, noise, "full", m).solve(False, rotate=rotation)
        assert abs(candidate["U"]-ceiling) < 1e-10
        use = candidate["Q"] > old
        trials.append(dict(noise=noise, m_early=m, default_Q=old,
                           rotate=rotation, candidate_Q=candidate["Q"], selected=use))
        if use:
            row["full_Q"] = candidate["Q"]
            row["full_threshold"] = candidate["threshold"]
            late = dict(lower=float(row["late_Q"]), upper=float(row["late_U"]))
            full = dict(lower=candidate["Q"], upper=ceiling)
            row["gain_lower_pp"], row["gain_upper_pp"] = report.drop(full, late)
    correlation.table(NOISE, rows)
    out["rotation_trials"] = trials
    out["noise_csv_sha256"] = file_hash(OUT/NOISE)
    check_noise(out)
    save(OUT/SUMMARY, out)


def sensitivity(exp, study, base, frozen):
    fits, rules = {}, {}
    if exp.nominal:
        fits, rules = base, frozen
    else:
        for tag in TAGS:
            fits[tag], rules[tag] = Fit(exp, "ind", tag).solve()
    row = dict(study=study, noise="ind", ramp_factor=exp.ramp, ramp_duration_us=4*exp.ramp,
               z0_m=exp.z0, **comparison(fits["full"], fits["late"]), **exp.direct_share())
    row["deletion_lower_pp"] = row.pop("gain_lower_pp")
    row["deletion_upper_pp"] = row.pop("gain_upper_pp")
    witnesses = {}
    for tag in TAGS:
        row[tag+"_threshold"] = fits[tag]["threshold"]
        if study == "z0":
            extra, witnesses[tag] = transfer(exp, base[tag], frozen[tag], rules[tag])
            row.update({tag+"_"+k: v for k, v in extra.items()})
    return row, witnesses


def sensitivity_study(base_exp, out):
    frozen = baseline_rules()
    done = out.setdefault("sensitivity_rows", [])
    points = out.setdefault("fixed_rule_witnesses", {})
    for study, grid in (("ramp", RAMPS), ("z0", DEPTHS)):
        for x in grid:
            r, z = (x, 60.) if study == "ramp" else (1., x)
            if any((a["study"], a["ramp_factor"], a["z0_m"]) == (study, r, z) for a in done):
                continue
            exp = base_exp if (r, z) == (1., 60.) else Experiment(r, z)
            row, w = sensitivity(exp, study, out["baseline"]["ind"], frozen)
            done.append(row)
            if w:
                points[str(z)] = w
            if not exp.nominal:
                out["forward_checks"].append(exp.audit)
            print(study, x, "Q/U:", row["full_Q"], row["full_U"],
                  "deletion pp:", row["deletion_lower_pp"], row["deletion_upper_pp"],
                  row.get("full_fixed_size_status", ""), flush=True)
            save(OUT/SUMMARY, out)  # resumable between expensive S6 comparisons
    fields = list(dict.fromkeys(k for row in done for k in row))
    correlation.table(SENS, [{k: a.get(k, "") for k in fields} for a in done])
    out["sensitivity_csv_sha256"] = file_hash(OUT/SENS)
    ramp = [a for a in done if a["study"] == "ramp"]
    keys = ("full_Q", "full_U", "late_Q", "late_U", "deletion_lower_pp",
            "deletion_upper_pp", "early_direct_share_percent")
    out["ramp_range"] = {k: [min(a[k] for a in ramp), max(a[k] for a in ramp)] for k in keys}
    out["depth_transfer"] = [
        {k: v for k, v in a.items() if k == "z0_m" or k in keys or "_fixed_" in k or "_recalibrated_" in k}
        for a in done if a["study"] == "z0"]
    out.pop("sensitivity_rows")


def tighten_depth(out):
    """Recheck the two loose shallow full-gate certificates with rotated rows."""
    if "depth_rotation_trials" in out:
        return
    assert out["sensitivity_csv_sha256"] == file_hash(OUT/SENS)
    rows, trials = report.read(SENS), []
    for r in rows:
        z = float(r["z0_m"])
        rotation = {55.: .50, 57.5: .15}.get(z)
        if r["study"] != "z0" or rotation is None:
            continue
        old, ceiling = float(r["full_Q"]), float(r["full_U"])
        audit, = [a for a in out["forward_checks"] if a["z0_m"] == z]
        exp = Experiment(z0=z, verified=audit)
        alt, _ = Fit(exp, "ind", "full").solve(False, rotate=rotation)
        assert abs(alt["U"]-ceiling) < 1e-10
        trials.append(dict(z0_m=z, default_Q=old, rotate=rotation, candidate_Q=alt["Q"],
                           selected=alt["Q"] > old))
        if alt["Q"] > old:
            r["full_Q"], r["full_threshold"] = alt["Q"], alt["threshold"]
            r["deletion_lower_pp"], r["deletion_upper_pp"] = report.drop(
                dict(lower=alt["Q"], upper=ceiling),
                dict(lower=float(r["late_Q"]), upper=float(r["late_U"])))
            entry, = [a for a in out["depth_transfer"] if a["z0_m"] == z]
            for key in ("full_Q", "deletion_lower_pp", "deletion_upper_pp"):
                entry[key] = r[key]
        check_powers(r, "deletion")
        print("Verified depth", z, "Q/U:", r["full_Q"], r["full_U"], flush=True)
    assert len(trials) == 2
    correlation.table(SENS, rows)
    out["sensitivity_csv_sha256"] = file_hash(OUT/SENS)
    out["depth_rotation_trials"] = trials
    out["conventions"]["rotation"] = (
        "Optional third-axis rotations in design.training; retain the better verified Q. "
        "U, L and the original 60 m transfer rules do not depend on this selection.")
    save(OUT/SUMMARY, out)


def check_noise(out):
    assert out["waveform_sha256"] == file_hash(WAVE)
    assert out["proxy"]["matrix_sha256"] == file_hash(INPUT/"correlation.json")
    assert out["noise_csv_sha256"] == file_hash(OUT/NOISE)
    rows = report.read(NOISE)
    assert [(r["noise"], float(r["m_early"])) for r in rows] == list(product(("ind", "emp"), MULT))
    for noise in ("ind", "emp"):
        group = [r for r in rows if r["noise"] == noise]
        check_base(group[0], noise)
        for k in ("late_Q", "late_U", "late_L"):
            assert len({r[k] for r in group}) == 1
        for row in group:
            check_powers(row, "gain")
    if "crossover_80" not in out:
        assert not out["complete"]
        return
    roots = out["crossover_80"]
    for key in ("Q", "U"):
        p = roots["ind"][key]
        assert p["power_at_or_above"] >= TARGET > p["power_below"]
        assert 0 < p["m_below"]-p["m_at_or_above"] <= p["tolerance_m"]
    assert roots["emp"]["crossover"] is None and roots["emp"]["late_Q"] > TARGET
    assert all(float(r["full_Q"]) > TARGET for r in rows if r["noise"] == "emp")


def check_powers(row, key):
    for tag in TAGS:
        q, u, l = (float(row[tag+"_"+x]) for x in "QUL")
        assert .05 < q <= u <= 1 and .05 < l <= u
    for end, full, late in (("lower", "Q", "U"), ("upper", "U", "Q")):
        diff = 100*(float(row["full_"+full])-float(row["late_"+late]))
        assert abs(diff-float(row[key+"_"+end+"_pp"])) < 1.1e-10


def check():
    out = load(OUT/SUMMARY)
    assert out["complete"] and out["sensitivity_csv_sha256"] == file_hash(OUT/SENS)
    check_noise(out)
    rows = report.read(SENS)
    assert len(out["forward_checks"]) == 9
    assert [(r["study"], float(r["ramp_factor"]), float(r["z0_m"])) for r in rows] == (
        [("ramp", r, 60.) for r in RAMPS] + [("z0", 1., z) for z in DEPTHS])
    direct = float(report.read("direct_summary.csv")[0]["early_share_percent"])
    for row in rows:
        check_powers(row, "deletion")
        share = float(row["early_direct_share_percent"])
        assert float(row["early_share_lower_percent"])-1e-8 <= share <= float(
            row["early_share_upper_percent"])+1e-8
        if float(row["ramp_factor"]) == 1. and float(row["z0_m"]) == 60.:
            c = {k.replace("deletion_", "gain_"): v for k, v in row.items()}
            check_base(c, "ind")
            assert abs(share-direct) < 1e-8
        for tag in TAGS:
            if row["study"] == "ramp":
                assert not row[tag+"_fixed_threshold"]
                continue
            assert row[tag+"_fixed_threshold"] == out["baseline"]["ind"][tag]["threshold"]
            for what in ("size", "power"):
                lo, hi = (float(row[tag+"_fixed_"+what+"_"+k]) for k in ("lower", "upper"))
                assert 0 <= lo <= hi <= 1
            assert float(row[tag+"_recalibrated_Q"]) <= float(row[tag+"_U"])
    print("Checked 18 noise rows, 10 sensitivity rows, 9 forward comparisons and all baselines.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Reopen and check tables without fitting.")
    mode.add_argument("--resume", action="store_true", help="Continue from the last completed study row.")
    args = parser.parse_args()
    if args.check:
        check()
        return
    fc.check_lebesgue()
    arithmetic_bounds.budget(False)
    arithmetic_bounds.budget(True)
    exp = Experiment()
    if args.resume:
        out = load(OUT/SUMMARY) if (OUT/SUMMARY).exists() else grid_summary(exp)
        check_noise(out)
        if out["complete"]:
            tighten_depth(out)
            check()
            return
    else:
        out = noise_study(exp)
    if "crossover_80" not in out:
        grid = [{k: (v if k == "noise" else float(v)) for k, v in row.items()}
                for row in report.read(NOISE)]
        roots = crossing(exp, grid)
        out["crossover_80"] = roots
        save(OUT/SUMMARY, out)
        print("80% independent bracket:", roots["ind"]["minimax_crossover_bracket"],
              "emp: no crossing", flush=True)
    tighten_noise(exp, out)
    sensitivity_study(exp, out)
    out["conventions"] = dict(
        units="Powers and sizes are probabilities. Gain/deletion: percentage points. Share: percent.",
        bounds="Q: quadratic lower, U: all-test upper, L: linear ceiling; not point estimates.",
        gain="100 [Q_full - U_late, U_full - Q_late]; full=1-20, late=7-20.",
        noise="D R D on standardised data, D=diag(m x 6, 1 x 14); R=I or frozen Falster.",
        crossing="Q and U cross separately. Only Q-pass through U-fail brackets the minimax crossing.",
        forward="Direct finite pair/centroid ceilings; S6 gatewise errors, outward quadratic covers.",
        ramp="Scale only final t>=0 segment times, about onset. Fixed gates. Both epochs identical.",
        direct="100 times nominal squared Mahalanobis separation on 1-6 divided by that on 1-20.",
        depth="True z0 at reference, true z0-2 at alternative. Log ratios use that true reference.",
        transfer="Frozen 60 m coefficients, origin and threshold. Size=sup H0, power=inf H1; "
                 "if size exceeds 5%, the power is not valid at the stated level. Recalibrated_Q "
                 "changes only the threshold and restores the 5% guarantee.",
        scope="Single-parameter sensitivity, not a simultaneous minimax design over depths or ramps.")
    for r in report.read(SENS):
        if (float(r["ramp_factor"]), float(r["z0_m"])) == (1., 60.):
            c = {k.replace("deletion_", "gain_"): v for k, v in r.items()}
            out["baseline_check_pp"][r["study"]] = check_base(c, "ind")
    out["complete"] = True
    save(OUT/SUMMARY, out)
    tighten_depth(out)
    check()


if __name__ == "__main__":
    main()
