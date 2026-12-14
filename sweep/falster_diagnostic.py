"""Date-free field-transfer diagnostic for the two full-gate Model A rules.

Run: python -B data_work/sweep/falster_diagnostic.py
All column numbers are one-based numerical indices. A positive lag specifies a
subtraction order, not elapsed time. No epoch labels or absolute fits are used.
The residual screen is a scale comparison, not a test with a known size.
"""
import csv
from hashlib import sha256
import io
import json
from math import comb
import os
from pathlib import Path
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"
sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sweep import correlation
from sweep.models import INPUT, OUT, digest, load, model
from quadratic import statistic
from decision import evaluate, hull_gap  # code/ is registered by sweep.models

CSV_PATH = OUT / "falster_diagnostic.csv"
JSON_PATH = OUT / "falster_diagnostic_summary.json"
LAGS = (1, 5, 20, 100)
RMS = np.sqrt(20.)
GUARD = 1.e-8  # numerical buffer; not an interval-arithmetic certificate
GAIN = .005
MID = .5 * np.log1p(-GAIN**2)
HALF = np.arctanh(GAIN)  # log(1+g) = MID + HALF*z, -1 <= z <= 1
LEFT = np.array([[comb(i, j)*2.**(-i) for j in range(5)] for i in range(5)])
RIGHT = LEFT[::-1, ::-1]


def read_archive():
    """Read marginal errors by gate, never by response/uncertainty column match."""
    log_d, scale = correlation.archive()
    R = correlation.matrices()["emp"]
    ref, _, _, starts, dlog, norm, quiet, cutoff = correlation.estimate(log_d, scale)
    np.testing.assert_allclose(R, ref, atol=5e-12, rtol=0.)
    with (OUT / "repeat_pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 387 or quiet.sum() != 290:
        raise ValueError("Unexpected reference pairing or screening count")
    np.testing.assert_array_equal(
        [[int(r[k]) for k in ("column_1", "column_2", "retained")] for r in rows],
        np.column_stack((starts+1, starts+2, quiet)))
    np.testing.assert_allclose([float(r["norm"]) for r in rows], norm, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(
        [[float(r[f"dlog_{k:02d}"]) for k in range(1, 21)] for r in rows],
        dlog, atol=1e-13, rtol=0.)
    return log_d, scale, R, starts, quiet, cutoff


def rules(C, v, R):
    """Use the two stored score geometries, not a rotated independent score."""
    ind = load(ROOT / "results" / "implications.json")
    emp = load(OUT / "A-emp-full.json")
    new = load(INPUT / "A-emp-full.json")
    for record in (emp, new):
        if (record["profile"], record["noise"], record["design"], record["gates"]) != (
                "A", "emp", "full", list(range(1, 21))):
            raise ValueError("Expected the full-gate Model A Falster design")
    if not (statistic.DATA["model_sha256"] == ind["model_sha256"]
            == new["tensor_sha256"] == digest(C, v)):
        raise ValueError("Rules and Bernstein tensor refer to different models")
    radius = float(ind["assumed_radius_per_side"])
    h = float(ind["quadratic_threshold"])
    np.testing.assert_allclose(statistic.threshold(radius), h, rtol=0., atol=2e-15)
    return {
        "ind": (statistic.DATA, np.eye(20), h, statistic.threshold(), [radius]*2),
        "emp": (new, np.linalg.inv(np.linalg.cholesky(R)),
                emp["quadratic"]["finite"]["threshold"],
                emp["quadratic"]["polynomial"]["threshold"], emp["radii"]),
    }


def score(X, rule, ctl, gain):
    """X, ctl and gain are already in the whitener of this specific rule."""
    rows = []
    for a in np.array(rule["seed_rows"], dtype=float):
        for b in rows:
            a -= (a @ b)*b
        rows.append(a / np.linalg.norm(a))
    Q, A, origin = np.array(rows), np.array(rule["A"]), np.array(rule["origin"])
    np.testing.assert_allclose(Q @ Q.T, np.eye(4), rtol=0., atol=1e-12)
    np.testing.assert_array_equal(A, A.T)
    # The stored null origin and the direction of its close pair independently
    # check gain convention, side ordering and the factorization of R.
    z = np.asarray(rule.get("pair", rule.get("pair_normalized")))
    m = [evaluate(ctl[i], z[i]) + np.log1p((1-2*i)*GAIN)*gain for i in (0, 1)]
    np.testing.assert_allclose(m[0], origin, rtol=0., atol=5e-11)
    np.testing.assert_allclose((m[1]-m[0])/np.linalg.norm(m[1]-m[0]),
                               Q[0], rtol=0., atol=5e-10)
    p = (X-origin) @ Q.T
    w = p[:, 1:]
    return p[:, 0] - np.sum(w*(w @ A), axis=1) + np.trace(A)


def support(c, y, v, u):
    """Lower bound on distance: project onto one unit vector; maximize over
    all Bernstein controls and the two log-gain endpoints. y excludes MID*v.
    """
    u = u / np.linalg.norm(u)
    return float(y @ u - np.max(c @ u) - HALF*abs(v @ u))


def refine(ctl, y, v, u, target, budget=1023):
    """Cover the continuous box, not a grid. No optimizer success is proof.

    When a single supporting plane fails, seek a better normal from the
    control hull. If necessary bisect an active interior coordinate
    by de Casteljau. Only the freshly evaluated support on *every* leaf
    counts. Return no lower bound from an incomplete cover.
    """
    pending = [(ctl, np.zeros(5, dtype=int))]
    lower = np.inf
    for visit in range(1, budget+1):
        box, depth = pending.pop()
        c = box.reshape(-1, 20)
        lo = support(c, y, v, u)
        if lo <= target:
            normal, _, _, _, _, _, keys, w = hull_gap(
                c, y[None, :], v, HALF, tol=1e-7, maxiter=100)
            lo = max(lo, support(c, y, v, normal))
        if lo > target:
            lower = min(lower, lo)
            if not pending:
                return lower, visit
            continue
        idx = np.array(np.unravel_index([k[0] for k in keys], (5,)*5))
        # A single *interior* control is not a feasible point. Its index
        # variance is zero, but its Bernstein weights still need refinement.
        centre = np.clip(idx @ w, 0., 4.)
        spread = centre*(4.-centre)*np.exp2(-2*depth)
        k = int(np.argmax(spread) if spread.max() > 1e-14 else np.argmin(depth))
        depth = depth.copy()
        depth[k] += 1
        for mat in (LEFT, RIGHT):
            child = np.moveaxis(np.tensordot(mat, box, axes=(1, k)), 0, k)
            pending.append((np.ascontiguousarray(child), depth))
    return 0., budget


def residual(ctl, gain, x, radius):
    """Bracket min ||x - m(z)|| over the full Model A box for one side."""
    y = x - MID*gain
    span = HALF*gain

    def fun(z):
        return evaluate(ctl, z[:5]) + z[5]*span - y

    def jac(z):
        return np.column_stack((evaluate(ctl, z[:5], True)[1], span))

    fit = least_squares(fun, np.zeros(6), jac=jac, bounds=(-1., 1.),
                        ftol=1.e-10, gtol=1.e-9, xtol=1.e-10, max_nfev=300)
    if not fit.success or not np.all(np.abs(fit.x) <= 1.):
        raise ArithmeticError(f"Bounded fit failed: {fit.message}")
    hi = float(np.linalg.norm(fit.fun))
    if not np.isfinite(hi):
        raise ArithmeticError("Invalid feasible residual")
    if hi == 0.:
        return 0., hi, 0
    u = -fit.fun / hi
    lo = max(0., support(ctl.reshape(-1, 20), y, gain, u))
    visits = 0
    if hi > RMS:
        # Seek enough clearance to transfer to finite quadrature too. Near
        # its boundary the polynomial screen can still be resolved separately.
        target = RMS + GUARD + (radius if hi > RMS + radius + GUARD else 0.)
        if lo <= target:
            bound, visits = refine(ctl, y, gain, u, target)
            lo = max(lo, bound)
        if lo <= RMS + GUARD and target > RMS + GUARD:
            bound, n = refine(ctl, y, gain, u, RMS + GUARD)
            lo, visits = max(lo, bound), visits+n
    if lo > hi + GUARD:
        raise ArithmeticError("Inconsistent distance bracket")
    return lo, hi, visits


def classify(lo, hi, radius=0.):
    """Return above, within or unresolved; allow for uniform mean error."""
    return np.where(lo > RMS + radius + GUARD, "above",
                    np.where(hi <= RMS - radius - GUARD, "within", "unresolved"))


def status_both(a, b):
    return np.where((a == "above") & (b == "above"), "above",
                    np.where((a == "within") | (b == "within"), "within", "unresolved"))


def measure(d, C, v, R):
    def norm(a):
        return np.linalg.norm(a, axis=1)

    cols = {"norm_early": norm(d[:, :6]), "norm_late": norm(d[:, 6:]),
            "norm_full": norm(d)}
    for label, s in (("early", slice(0, 6)), ("late", slice(6, 20))):
        # Marginal experiments: select gates *before* decorrelation.
        block = np.linalg.cholesky(R[s, s])
        cols[f"norm_{label}_emp"] = norm(np.linalg.solve(block, d[:, s].T).T)
    metadata = {}
    for name, (rule, W, threshold, poly, radii) in rules(C, v, R).items():
        X, gain, ctl = d @ W.T, W @ v, np.ascontiguousarray(C @ W.T)
        if name == "emp":
            cols["norm_full_emp"] = norm(X)
        S = score(X, rule, ctl, gain)
        if name == "ind":
            np.testing.assert_allclose(S, statistic.score(d), rtol=0., atol=1e-12)
        cols[f"score_{name}"] = S
        cols[f"over_{name}"] = (S > threshold).astype(int)
        n_boxes = []
        for side, h in enumerate((0, 2)):
            lo, hi, visits = np.array([residual(ctl[side], gain, x, radii[side])
                                       for x in X]).T
            n_boxes.append(dict(refined_pairs=int(np.sum(visits > 0)),
                                max_boxes=int(visits.max())))
            cols[f"resid{h}_lo_{name}"] = lo
            cols[f"resid{h}_hi_{name}"] = hi
            cols[f"resid{h}_{name}"] = classify(lo, hi)
            cols[f"finite{h}_{name}"] = classify(lo, hi, radii[side])
        for key in ("resid", "finite"):
            cols[f"{key}_both_{name}"] = status_both(
                cols[f"{key}0_{name}"], cols[f"{key}2_{name}"])
        metadata[name] = dict(threshold_finite=threshold, threshold_polynomial=poly,
                              uniform_radii_h0_h2=radii, refinement_h0_h2=n_boxes)
    for k, a in cols.items():
        if a.dtype.kind in "if" and not np.isfinite(a).all():
            raise ArithmeticError(f"Non-finite output: {k}")
    return cols, metadata


def rate(mask):
    return dict(count=int(mask.sum()), fraction=float(mask.mean()))


def describe(a):
    q = np.quantile(a, [.05, .5, .95, 1.], method="linear")
    return dict(zip(("p05", "median", "p95", "max"), map(float, q)))


def summary(cols, metadata, ids):
    c = {key: a[ids] for key, a in cols.items()}
    E, L = c["norm_early"], c["norm_late"]
    out = dict(n=len(ids), norms={k: describe(a) for k, a in c.items()
                                  if k.startswith("norm_")},
               early_gt_late=rate(E > L), early_gt_sqrt6=rate(E > np.sqrt(6.)),
               late_gt_sqrt14=rate(L > np.sqrt(14.)),
               early_rms_gt_late_rms=rate(E/np.sqrt(6.) > L/np.sqrt(14.)),
               score_decisions_differ=rate(c["over_ind"] != c["over_emp"]))
    for name in metadata:
        S, over = c[f"score_{name}"], c[f"over_{name}"] == 1
        item = dict(score=describe(S), score_over=rate(over),
                    over_polynomial_threshold=rate(S > metadata[name]["threshold_polynomial"]))
        for h in ("0", "2", "_both"):
            for family in ("resid", "finite"):
                key = family + h
                status = c[f"{key}_{name}"]
                item[key+"_above"] = rate(status == "above")
                item[key+"_unresolved"] = int(np.sum(status == "unresolved"))
        item["score_over_and_resid0_above"] = rate(over & (c[f"resid0_{name}"] == "above"))
        item["score_over_and_resid_both_above"] = rate(
            over & (c[f"resid_both_{name}"] == "above"))
        out[name] = item
    return out


def run():
    x, scale, R, starts, quiet, cutoff = read_archive()
    C, v = model("A")
    np.testing.assert_allclose(1./scale, v, rtol=1e-14, atol=0.)
    first = np.concatenate([np.arange(len(x)-lag) for lag in LAGS])
    lag = np.concatenate([np.full(len(x)-lag, lag, dtype=int) for lag in LAGS])
    delta = (x[first+lag] - x[first])/scale
    cols, metadata = measure(delta, C, v, R)
    # Disjoint pairs are an exact subset of all lag-one starts. Never pool
    # these five cohorts or count their overlapping rows as new observations.
    groups = {"disjoint_adjacent": starts}
    groups.update({f"lag_{k}": np.flatnonzero(lag == k) for k in LAGS})
    retained = dict(zip(starts, quiet.astype(int)))
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["pair_set", "lag_columns", "column_1", "column_2",
                     "proxy_retained", *cols])
    for label, ids in groups.items():
        for i in ids:
            writer.writerow([label, lag[i], first[i]+1, first[i]+lag[i]+1,
                             retained.get(i, ""), *(a[i] for a in cols.values())])
    raw = buffer.getvalue().encode("utf-8")
    inputs = ["data/output_data.csv", "data/output_uncertainty.csv",
              "results/sweep/repeat_pairs.csv", "sweep/inputs/correlation.json",
              "quadratic/model.npz", "quadratic/witness.json", "results/implications.json",
              "sweep/inputs/A-emp-full.json", "results/sweep/A-emp-full.json"]
    result = dict(
        columns=len(x), nonempty_labels=762, unique_pairs=len(first),
        csv_rows=sum(map(len, groups.values())), csv_sha256=sha256(raw).hexdigest(),
        input_sha256={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in inputs},
        pairing=("One-based numerical columns only. log(D[column_2])-log(D[column_1]); "
                 "lag counts columns, not time. Disjoint (1,2),...,(773,774) omits 775. "
                 "Each lag uses all possible starts. Do not pool overlapping cohorts."),
        marginal_scale_sqrt2_times_median=scale.tolist(),
        proxy=dict(retained=int(quiet.sum()), cutoff=float(cutoff), shrinkage=.1,
                   note="proxy_retained is blank outside the 387 disjoint pairs; "
                        "all pairs are scored, including the 97 not used to estimate R."),
        norms=("First 20 gates only: delta = dlog / marginal_scale, early 1:6, late 7:20. "
               "Suffix emp uses the inverse Cholesky of each principal R block separately; "
               "its squared block norms need not sum to the full squared norm."),
        model_A=dict(rise_m=[0, 2], max_abs_fractional_conductivity=.10,
                     max_abs_timing_us=.10, max_abs_gain=GAIN, rules=metadata),
        score=("S denotes T of the paper: axial minus transverse quadratic plus trace. "
               "over = strict exceedance of each full rule's own finite threshold. "
               "ind uses independent errors; emp uses the frozen Falster correlation."),
        residual=dict(cutoff=float(RMS), numerical_guard=GUARD,
                      definition="resid0 and resid2 bracket the minimum 20-gate distance "
                      "to each polynomial mean family over its own bounded nuisance box. "
                      "hi is a feasible least-squares residual; lo uses supporting planes "
                      "of Bernstein controls, subdividing if needed. Binary64 diagnostic, "
                      "not an interval proof. above: lo > sqrt(20); within: hi <= sqrt(20), "
                      "with a guard; otherwise unresolved. both means above for BOTH "
                      "families (distance to their union). finite widens each bracket by "
                      "the stored uniform mean radius, separately from score exceedance. "
                      "If unresolved is nonzero the above fraction is a lower bound; "
                      "add unresolved/n for the corresponding upper bound."),
        interpretation=("Fractions use the entire indicated cohort as denominator. "
                        "sqrt(k) is a noise-length scale, not a fitted chi-square cutoff. "
                        "Pairs share columns; the proxy reuses this archive. These are not "
                        "calibrated false alarms, independent repeats or evidence of "
                        "groundwater interface motion."),
        groups={k: summary(cols, metadata, ids) for k, ids in groups.items()})
    return raw, result


def main():
    raw, result = run()
    data = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    for path, content in [(CSV_PATH, raw), (JSON_PATH, data)]:
        if not path.exists() or path.read_bytes() != content:
            path.write_bytes(content)
        if path.read_bytes() != content:
            raise OSError(f"Read-back mismatch: {path}")
    print("set n median_E median_L | score over ind/emp | residual above H0, both ind/emp")
    for k, g in result["groups"].items():
        med = [g["norms"][f"norm_{s}"]["median"] for s in ("early", "late")]
        counts = ["/".join(str(g[m][key]["count"]) for m in ("ind", "emp"))
                  for key in ("score_over", "resid0_above", "resid_both_above")]
        print(k, g["n"], *(f"{z:.4f}" for z in med), *counts)


if __name__ == "__main__":
    main()
