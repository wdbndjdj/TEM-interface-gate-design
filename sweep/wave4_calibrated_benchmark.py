"""Independent, two-stage Model A size calibration; run with python -B from root.

Both splits include all eight states. Only the five calibration nulls can select
cuts; the two masks and five scores share each simulated two-epoch observation.
The original benchmark is read solely to reproduce the reviewer's in-sample check.
"""
import os
import sys

sys.dont_write_bytecode = True
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.special import betaincinv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inversion_compare as ic

N_CAL = N_TEST = 300
ALPHA, SEED = 0.05, 2026121404
NULLS = ("S0_nominal", "S1_adverse_main", "S2_cond_opposite",
         "S3_gain_timing", "S4_late_adverse")
RISES = ("R0_nominal", "R1_adverse_main", "R2_adverse_opposite")
STATES = NULLS + RISES
METHODS = ("inv_indep", "inv_lci_moderate", "inv_lci_tight", "linear", "quadratic")
PROTOCOLS = ("fixed", "single_s1", "minimax")
CSV = ic.OUT / "wave4_oos_calibrated.csv"
JSON = ic.OUT / "wave4_oos_summary.json"
SOURCES = ("sweep/wave4_calibrated_benchmark.py", "sweep/inversion_compare.py",
           "sweep/models.py", "code/decision.py", "code/forward.py", "finite/green.py",
           "data/Gate_times.txt", "data/Waveform.txt", "data/output_uncertainty.csv",
           "quadratic/model.npz", "quadratic/witness.json", "quadratic/statistic.py",
           "quadratic/linear_inputs/contrasts.csv", "results/main.csv",
           "results/implications.json", "sweep/inputs/A-ind-late.json",
           "results/sweep/A-ind-late.json", "results/sweep/inversion_benchmark.csv")


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def empirical_cut(scores):
    """Midpoint of the adjacent order statistics bracketing the top 5%."""
    ordered = np.sort(scores, axis=-1)
    n = ordered.shape[-1]
    ic.require(n % 20 == 0 and np.isfinite(ordered).all(), "Invalid calibration sample")
    j = n - n // 20
    return (ordered[..., j-1] + ordered[..., j]) / 2


def legacy_audit():
    """Isolated historical check. Its cuts and observations never enter new fits."""
    rows = ic.read_csv(ic.CSV_FILE)
    audit = {}
    for gate in ic.GATE_SETS:
        audit[gate] = {}
        for method in METHODS:
            field = method + ("_wald" if method.startswith("inv_") else "_score")
            a, b = [np.array([float(row[field]) for row in rows
                              if row["gate_set"] == gate and row["scenario"] == state])
                    for state in ("adverse_stationary", "adverse_rise_2m")]
            ic.require(a.size == b.size == 200, "Unexpected historical sample")
            cut = float(empirical_cut(a))
            fa, power = int((a > cut).sum()), int((b > cut).sum())
            ic.require(fa == 10, "Historical size mismatch")
            audit[gate][method] = dict(n=200, threshold=cut, S1_count=fa, R1_count=power)
    ic.require([audit["all_20"][m]["R1_count"] for m in METHODS] ==
               [177, 164, 157, 163, 167], "Historical midpoint check failed")
    return audit


def design(op):
    base, v, main, late = ic.inputs()  # cross-check main.csv against witness.json
    # Last two coordinates are fractional gain and delay, in units of box widths.
    # The late pair uses both gain endpoints, not a refit to either random sample.
    pair = np.array([[*p[:4], -i, 1-2*i, p[4]] for i, p in enumerate(late["pair"])])
    truth = np.array([base[0], base[2], [-1, -1, 1, 1, 0, 0, 0],
                      [0, 0, 0, 0, 0, 1, 1], pair[0], base[1], base[3],
                      [1, 1, -1, -1, -1, -1, 0]], dtype=float)
    ic.require(np.max(abs(truth)) <= 1 and ic.RISE == 2., "Truth outside Model A")
    np.testing.assert_array_equal(truth[:, 4], [0]*len(NULLS) + [-1]*len(RISES))
    mu = np.stack([op.reference(x) for x in truth])  # exact one-epoch log SD units
    means = mu / np.sqrt(2.)
    np.testing.assert_allclose([np.linalg.norm(means[5]-means[0]),
                                np.linalg.norm(means[6]-means[1])],
                               [float(main["nominal_d"]), float(main["pair_d"])],
                               rtol=0, atol=1.e-9)
    d = float(np.linalg.norm((op.reference(pair[1])-mu[4])[6:])/np.sqrt(2.))
    bounds = ic.models.load(ic.OUT / "A-ind-late.json")["finite"]["all_test"]["distance"]
    ic.require(bounds[0] <= d <= bounds[1], "Late witness does not match certificate")
    # Direction checks use only physical means, never fitted scores or random draws.
    projections = {}
    for gate, gates in ic.GATE_SETS.items():
        a = means[:, np.array(gates)-1]
        u = a[5]-a[0]
        drift = np.stack((a[2]-a[0], a[7]-a[5])) @ u / (u @ u)
        ic.require(drift[0] > 0 > drift[1], "Conductivity stress direction reversed")
        projections[gate] = dict(S2_vs_S0=float(drift[0]), R2_vs_R0=float(drift[1]))
    states = {}
    for name, x, m in zip(STATES, truth*ic.SCALE, means):
        states[name] = dict(rise_m=abs(float(x[4])), conductivity_fraction=x[:4].tolist(),
                            gain_fraction=float(x[5]), timing_us=float(x[6]),
                            whitened_difference_mean=m.tolist())
    info = dict(profile="A", baseline_depths_m=list(ic.DEPTH), rho_ohm_m=list(ic.RHO),
                epoch_log_sd=ic.SD.tolist(), difference_whitener=v.tolist(),
                nuisance_box_abs=dict(each_conductivity_fraction=ic.BOX.change,
                                      gain_fraction=ic.BOX.gain, timing_us=ic.BOX.time),
                states=states, late_pair_distance=d, late_distance_enclosure=bounds,
                nuisance_projection_in_nominal_rise_units=projections,
                construction=[
                    "Epoch 1 nominal. S1/R1: full-20 paper witness for both masks.",
                    "S2: opposite shallow/deep conductivity changes. R2: reverse S2 "
                    "and apply minimum gain. S3: maximum positive gain and delay.",
                    "S4: stationary endpoint of the frozen gates 7-20 hard pair, "
                    "not a claim of maximal false alarms for every method."])
    return truth, mu, v, ic.load_rules(op, late), info


def check_jacobians(op, truth, mu):
    """Check all 7 columns in both masks at all 8 truths against original Square."""
    h, checks = .003, {}
    for name, x, reference in zip(STATES, truth, mu):
        y, jac = op.exact(x)
        fd = np.stack([(op.reference(x-2*b) - 8*op.reference(x-b)
                        + 8*op.reference(x+b) - op.reference(x+2*b))/(12*h)
                       for b in h*np.eye(7)], axis=-1)
        error = float(np.max(abs(y-reference)))
        ic.require(error < 1.e-8, "Exact synthesis mismatch: " + name)
        checks[name] = dict(max_forward_error_sd=error)
        for gate, gates in ic.GATE_SETS.items():
            ix = np.array(gates)-1
            rel = np.linalg.norm(jac[ix]-fd[ix], axis=0)/np.linalg.norm(fd[ix], axis=0)
            ic.require(np.all(rel < 1.e-6), "Jacobian mismatch: " + name + "/" + gate)
            checks[name][gate] = rel.tolist()
    return dict(stencil="5-point central vs Square.predict", scaled_step=h,
                relative_column_errors=checks)


def inversions(init, y, first):
    """Batch independent and joint MAP fits without changing ic.N or ic.SCENARIOS."""
    joint = y.reshape(-1, 2, 20)[:, :, first:]
    separate = joint.reshape(-1, 1, 20-first)
    ind = ic.exact_fit(init, separate, first, ic.precision(None),
                       np.zeros((len(separate), 7)))
    start = ind["x"].reshape(-1, 14)
    results, diagnostics = {}, {}
    for method in METHODS[:3]:
        if method == "inv_indep":
            fit = ind
            # Adjacent rows are epochs 1 and 2 of the same trial, not different states.
            variance = fit["cov"][:, 4, 4].reshape(-1, 2).sum(1)
        else:
            fit = ic.exact_fit(init, joint, first, ic.precision(ic.COUPLING[method]), start)
            c = fit["cov"]
            variance = c[:, 4, 4]+c[:, 11, 11]-2*c[:, 4, 11]
        z = ic.DEPTH[2] + ic.RISE*fit["x"].reshape(-1, 14)[:, [4, 11]]
        se = ic.RISE*np.sqrt(variance)
        ic.require(np.all(np.isfinite(se) & (se > 0)), "Invalid contrast SE")
        results[method] = ((z[:, 0]-z[:, 1])/se).reshape(y.shape[:2])
        diagnostics[method] = dict(fits=len(fit["x"]), max_gn_norm=float(fit["gn_norm"].max()),
                                   max_exact_evaluations=int(fit["exact"].max()),
                                   min_se_m=float(se.min()), max_se_m=float(se.max()))
    return results, diagnostics


def simulate(split_id, n, init, mu, v, rules, t0):
    split = ("calibration", "test")[split_id]
    y = np.empty((len(STATES), n, 2, 20))
    hashes, info, scores = {}, {}, {}
    for i, name in enumerate(STATES):
        seed = np.random.SeedSequence(SEED, spawn_key=(split_id, i))
        y[i] = np.random.Generator(np.random.PCG64(seed)).standard_normal((n, 2, 20))
        hashes[name] = digest(y[i])
    y[:, :, 1] += mu[:, None, :]
    diff = (y[:, :, 1]-y[:, :, 0])*ic.SD*v
    for gate, gates in ic.GATE_SETS.items():
        fits, diag = inversions(init, y, gates[0]-1)
        det, probs = ic.detectors(gate, rules[gate], diff, mu/np.sqrt(2.))
        fits.update({m: z["score"] for m, z in det.items()})
        a = np.stack([fits[m] for m in METHODS])
        ic.require(a.shape == (5, 8, n) and np.isfinite(a).all(), "Invalid score block")
        a.setflags(write=False)
        scores[gate] = a
        info[gate] = dict(solver=diag, fixed_cut_gaussian_probability_check={
            m: dict(zip(STATES, p.tolist())) for m, p in probs.items()})
        print(f"{split} {gate}: {len(STATES)*n} pairs, {perf_counter()-t0:.1f}s", flush=True)
    return scores, dict(standard_noise_sha256=hashes, checks=info)


def freeze(null_scores, rule):
    """The only input data here are the 5 x 300 calibration nulls per method."""
    ic.require(null_scores.shape == (len(METHODS), len(NULLS), N_CAL), "Wrong calibration data")
    per_state = empirical_cut(null_scores)
    fixed = [ic.WALD_CUT]*3 + [rule["linear_cut"], rule["quadratic_cut"]]
    cuts = np.column_stack((fixed, per_state[:, 1], per_state.max(axis=1)))
    counts = (null_scores[..., None] > cuts[:, None, None, :]).sum(axis=2)
    ic.require(np.all(counts[:, 1, 1] == N_CAL//20) and
               np.all(counts[:, :, 2].max(axis=1) <= N_CAL//20), "Calibration failed")
    cuts.setflags(write=False)
    return cuts, {name: dict(zip(NULLS, row.tolist())) for name, row in zip(METHODS, per_state)}


def binomial_interval(k, tail):
    """Equal-tailed Clopper-Pearson interval with the stated per-tail error."""
    lo = 0. if k == 0 else float(betaincinv(k, N_TEST-k+1, tail))
    hi = 1. if k == N_TEST else float(betaincinv(k+1, N_TEST-k, 1-tail))
    return [lo, hi]


def summarize(cal, test, cuts):
    results = {}
    for g in ic.GATE_SETS:
        results[g] = {}
        for i, method in enumerate(METHODS):
            by_protocol = results[g][method] = {}
            for protocol, cut in zip(PROTOCOLS, cuts[g][i]):
                kc = (cal[g][i] > cut).sum(1).tolist()
                kt = (test[g][i] > cut).sum(1).tolist()
                states = {s: dict(count=k, rate=k/N_TEST, cp95=binomial_interval(k, .025))
                          for s, k in zip(STATES, kt)}

                def extreme(names, fn):
                    counts = [states[s]["count"] for s in names]
                    k = fn(counts)
                    bounds = [binomial_interval(c, .025/len(STATES)) for c in counts]
                    return dict(states=[s for s in names if states[s]["count"] == k],
                                count=k, rate=k/N_TEST,
                                simultaneous95=[fn(col) for col in zip(*bounds)])

                by_protocol[protocol] = dict(
                    threshold=float(cut), calibration_counts=dict(zip(STATES, kc)),
                    max_cal_false_alarm=max(kc[:len(NULLS)])/N_CAL, test=states,
                    worst_false_alarm=extreme(NULLS, max), worst_power=extreme(RISES, min))
    return results


def records(cal, test, cuts):
    for split, scores in (("calibration", cal), ("test", test)):
        for g in ic.GATE_SETS:
            for i, method in enumerate(METHODS):
                thresholds = cuts[g][i]
                for j, state in enumerate(STATES):
                    for k, score in enumerate(scores[g][i, j], 1):
                        row = dict(gate_set=g, split=split, state=state, realization=k,
                                   true_dz_m=0 if state in NULLS else 2, method=method,
                                   score=float(score))
                        for protocol, cut in zip(PROTOCOLS, thresholds):
                            row[protocol+"_threshold"] = float(cut)
                            row[protocol+"_reject"] = int(score > cut)
                        yield row


def save(cal, test, cuts, summary):
    n = len(ic.GATE_SETS)*len(METHODS)*len(STATES)*(N_CAL+N_TEST)
    with CSV.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(next(records(cal, test, cuts))),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(records(cal, test, cuts))
    summary.update(csv_rows=n, csv_sha256=ic.sha(CSV))
    JSON.write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n",
                    encoding="utf-8", newline="\n")
    ic.require(ic.models.load(JSON) == summary, "JSON round trip failed")
    with CSV.open(encoding="utf-8", newline="") as src:
        checked = 0
        for read, expected in zip(csv.DictReader(src), records(cal, test, cuts), strict=True):
            ic.require(read == {k: str(v) for k, v in expected.items()}, "CSV mismatch")
            checked += 1
    ic.require(checked == n, "Unexpected row count")


def main():
    t0 = perf_counter()
    sources = {p: ic.sha(ic.ROOT/p) for p in SOURCES}
    historical = legacy_audit()
    op = ic.operator()
    truth, mu, v, rules, model = design(op)
    jac = check_jacobians(op, truth, mu)
    # Numerical workers only evaluate independent Green functions/Jacobians.
    # RNG, fitting decisions, sample ordering and all thresholds stay in the parent.
    jobs = min(9, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        init = ic.Initializer(pool)
        cal, cal_info = simulate(0, N_CAL, init, mu, v, rules, t0)
        cuts, state_cuts = {}, {}
        for g in ic.GATE_SETS:
            cuts[g], state_cuts[g] = freeze(cal[g][:, :len(NULLS)], rules[g])
        locked = {g: digest(a) for g, a in cuts.items()}
        print("Calibration locked; generating independent test streams.", flush=True)
        test, test_info = simulate(1, N_TEST, init, mu, v, rules, t0)
    ic.require(locked == {g: digest(a) for g, a in cuts.items()}, "Threshold changed")
    ic.require(len({h for d in (cal_info, test_info) for h in d["standard_noise_sha256"].values()})
               == 2*len(STATES), "Reused random stream")
    ic.require(sources == {p: ic.sha(ic.ROOT/p) for p in SOURCES}, "Input changed during run")
    results = summarize(cal, test, cuts)
    summary = dict(
        n_cal=N_CAL, n_test=N_TEST, alpha=ALPHA, model=model,
        gate_sets={g: list(gates) for g, gates in ic.GATE_SETS.items()},
        method_order=list(METHODS), state_order=list(STATES), protocol_order=list(PROTOCOLS),
        decision="Strict score > threshold. Positive z1-z2 is a rise. No test refitting of cuts.",
        protocols=dict(fixed="Wald 1.6449 or frozen finite-quadrature detector threshold.",
                       single_s1="Midpoint of ordered calibration S1 scores 285 and 286 (1-based).",
                       minimax="Maximum of the five separate null midpoints; no pooling."),
        rng=dict(generator="NumPy PCG64", seed=SEED,
                 spawn_key="[split index (calibration=0,test=1), zero-based state index]",
                 independent=["split", "state", "trial", "epoch", "gate"],
                 paired_across=["gate set", "method", "protocol"]),
        solver=dict(source="inversion_compare.exact_fit; polynomial initialization only, "
                           "full Square analytic Jacobians and exact stationarity check.",
                    coupling_sd_scaled=ic.COUPLING, tolerance=ic.TOL, numerical_processes=jobs,
                    wald="(z1-z2)/sqrt(V1+V2-2*Cov12); inverse penalized GN, known log SD. "
                         "Independent Cov12=0. No depth or timing tie in LCI.",
                    detector="inversion_compare.load_rules and detectors, unchanged scores.",
                    jacobian=jac),
        interpretation=[
            "Only test counts estimate performance. Rising calibration scores are audit-only.",
            "Max and min range over five stationary and three rising states, not the full box. "
            "The 5% calibration cap is empirical; it is not a guarantee on held-out size.",
            "cp95: marginal exact binomial intervals conditional on the frozen threshold. "
            "simultaneous95: extrema of Bonferroni Clopper-Pearson bounds over 8 states "
            "within each gate/method/protocol, not across comparisons or calibration draws.",
            "Historical in-sample midpoint calculation is separate and never used for fitting."],
        historical_in_sample=historical, calibration_state_thresholds=state_cuts,
        frozen_threshold_sha256=locked, calibration=cal_info, test=test_info,
        input_sha256=sources, versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                                           scipy=scipy.__version__), results=results)
    save(cal, test, cuts, summary)
    print("Counts /300: fixed maxFA/minP | single S1/R1 maxFA/minP | minimax maxFA/minP")
    for gate in ic.GATE_SETS:
        for method in METHODS:
            a, b, c = [results[gate][method][p] for p in PROTOCOLS]
            def worst(r):
                return f"{r['worst_false_alarm']['count']}/{r['worst_power']['count']}"
            print(gate, method, worst(a), "|", str(b["test"][NULLS[1]]["count"])+"/"+
                  str(b["test"][RISES[1]]["count"]), worst(b), "|", worst(c))
    print(f"Verified {summary['csv_rows']} scores and JSON in {perf_counter()-t0:.2f}s.")


if __name__ == "__main__":
    main()
