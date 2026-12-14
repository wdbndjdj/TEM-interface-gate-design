"""Date-free, absolute-amplitude checks of illustrative Falster mTEM models.

Run with Python, NumPy, SciPy and libdlf. Only output files under results/fit
are written. See README.md for units, assumptions, exclusions and limitations.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from hashlib import sha256
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEST = PROJECT / "results" / "fit"
DEST.mkdir(exist_ok=True,parents=True)
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"


import numpy as np
import scipy
from scipy.optimize import least_squares
import forward as fw

N = 20


def write_csv(name, rows):
    with (DEST / name).open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_inputs():
    """Check value rows independently of header labels. Use no dates."""
    provenance = []
    matrices = []
    for stem in ("output_data.csv", "output_uncertainty.csv"):
        file = fw.DATA / stem
        with file.open(encoding="utf-8-sig") as src:
            header = next(src).strip().split("\t")
            assert len(header) == 762
            rows = [line.strip().split("\t") for line in src]
        assert len(rows) == 21 and all(len(row) == 775 for row in rows)
        matrix = np.asarray(rows, float)
        assert np.all(np.isfinite(matrix) & (matrix > 0))
        matrices.append(matrix[:N])
    assert np.all(np.diff(matrices[0], axis=0) < 0)
    assert fw.GATES.shape == (21,) and np.all(np.diff(fw.GATES) > 0)
    assert np.allclose(fw.GATES[[0, 19, 20]] * 1e6, [9.254, 747.7, 982.2])
    assert fw.PULSE.shape == (43, 4)
    assert np.array_equal(fw.PULSE[:-1, [1, 3]], fw.PULSE[1:, [0, 2]])
    assert np.allclose(fw.PULSE[fw.PULSE[:, 0] == 0, 2], [.998])
    assert np.allclose(fw.PULSE[-1, [1, 3]], [4e-6, 0], rtol=1e-10, atol=1e-14)
    for file in [fw.DATA / n for n in ("output_data.csv", "output_uncertainty.csv",
                                       "Waveform.txt", "Gate_times.txt")] + [Path(fw.__file__)]:
        provenance.append(dict(file=file.name, sha256=sha256(file.read_bytes()).hexdigest()))
    write_csv("inputs.csv", provenance)
    return matrices


def rms(v, axis=None):
    return np.sqrt(np.mean(np.square(v), axis=axis))


def vector(v):
    return " ".join(f"{x:.12g}" for x in v)


@dataclass(frozen=True)
class Case:
    label: str
    rho: tuple
    h: tuple
    vary_h: bool = False
    free_gain: bool = False
    free_delay: bool = False
    delay: float = 0.
    weighted: bool = False
    cap2: float = 300.
    fixed: bool = False
    gain: float = 1.

    def ranges(self):
        # Bounds define exploratory model families, not geological priors.
        n = len(self.rho)
        lo = {3: [3, 10, 1], 4: [3, 30, 8, 1], 5: [3, 30, 8, 2, .5]}[n]
        hi = {3: [70, self.cap2, 30], 4: [70, self.cap2, 50, 15],
              5: [70, self.cap2, 50, 20, 15]}[n]
        if self.vary_h:
            lo += {3: [4, 20], 4: [4, 6, 10]}[n]
            hi += {3: [10, 90], 4: [10, 30, 75]}[n]
        if self.free_gain:
            lo.append(.5)
            hi.append(2.)
        lo, hi = list(np.log(lo)), list(np.log(hi))
        if self.free_delay:
            lo.append(-2.)
            hi.append(2.)
        return np.asarray(lo), np.asarray(hi)

    def encode(self):
        a = list(self.rho) + (list(self.h) if self.vary_h else [])
        if self.free_gain:
            a.append(1.)
        return np.array(list(np.log(a)) + ([0.] if self.free_delay else []))

    def decode(self, x):
        n = len(self.rho)
        rho = np.exp(x[:n])
        h = np.exp(x[n:2*n-1]) if self.vary_h else np.asarray(self.h, float)
        gain = np.exp(x[-1-int(self.free_delay)]) if self.free_gain else self.gain
        delay = float(x[-1]) if self.free_delay else self.delay
        return rho, h, gain, delay


def optimize(case, engine, obs, u, mask, starts):
    lo, hi = case.ranges()
    initial = [case.encode()]
    if starts > 1:
        initial.append((lo + hi) / 2)
    if starts > 2:
        initial.extend(np.random.default_rng(155).uniform(lo, hi, (starts-2, len(lo))))

    def residual(x):
        rho, h, gain, delay = case.decode(x)
        pred = gain * engine.predict(rho, h, delay_us=delay)
        # A floor only guards trials that leave the positive-response domain.
        logdiff = np.log(np.maximum(pred / obs, 1e-12))
        return (logdiff / (u if case.weighted else 1.))[mask]

    attempts = []
    for x in initial:
        sol = least_squares(residual, x, bounds=(lo, hi), method="trf",
                            diff_step=2e-5, max_nfev=150, ftol=1e-10,
                            xtol=1e-9, gtol=1e-9)
        attempts.append(sol)
    best = min(attempts, key=lambda sol: sol.cost)
    if not best.success:
        raise RuntimeError(f"{case.label} failed to converge: {best.message}")
    names = ["rho" + str(i+1) for i in range(len(case.rho))]
    if case.vary_h:
        names += ["h" + str(i+1) for i in range(len(case.h))]
    if case.free_gain:
        names.append("gain")
    if case.free_delay:
        names.append("delay")
    active = [names[i] + ("_lower" if x-lo[i] < 1e-5 else "_upper")
              for i, x in enumerate(best.x) if min(x-lo[i], hi[i]-x) < 1e-5]
    return (*case.decode(best.x), " ".join(active), len(best.x),
            vector([rms(sol.fun) for sol in attempts]))


def run(starts):
    data, unc = read_inputs()
    obs, u = np.median(data, axis=1), np.median(unc, axis=1)
    ordered = np.sort(data, axis=1)
    # Order statistics 381/382 and 394/395 bound all 762-record medians.
    low, high = ordered[:, 380:382].mean(1), ordered[:, 393:395].mean(1)
    assert np.all((low <= obs) & (obs <= high))
    engine = fw.Square(times=fw.GATES[:N])
    check = fw.Square(times=fw.GATES[:N], nk=28, na=384, nr=7, grid_factor=2,
                      filt="wer_201_2018")
    nominal = Case("nominal3", (25, 100, 5), (5, 55), fixed=True)
    ratio = engine.predict(nominal.rho, nominal.h) / obs
    four = Case("fixed4_A", (12, 100, 20, 6), (4, 16, 40))
    cases = [
        nominal,
        replace(nominal, label="nominal3_log_gain", gain=np.exp(-np.mean(np.log(ratio)))),
        replace(nominal, label="nominal3_rel_gain", gain=np.sum(ratio)/np.sum(ratio**2)),
        replace(nominal, label="fixed3", fixed=False),
        replace(nominal, label="variable3", fixed=False, vary_h=True),
        four,
        replace(four, label="rounded4_A", rho=(10.23, 176.45, 21.62, 6.91), fixed=True),
        replace(four, label="fixed4_B", h=(5, 20, 35)),
        replace(four, label="fixed4_C", h=(5, 20, 40)),
        replace(four, label="variable4_100", vary_h=True, cap2=100),
        replace(four, label="variable4_200", vary_h=True, cap2=200),
        replace(four, label="fixed4_A_weighted", weighted=True),
        replace(four, label="fixed4_A_free_gain", free_gain=True),
        replace(four, label="fixed4_A_free_delay", free_delay=True),
        replace(four, label="fixed4_A_end_origin", delay=4.),
        Case("fixed5", (12, 100, 22, 7, 3), (4, 16, 35, 25)),
    ]
    summary, gates, omitted = [], [], []
    four_rho = None
    all_gates = np.ones(N, dtype=bool)
    for case in cases:
        if case.fixed:
            rho, h, gain, delay = case.rho, case.h, case.gain, case.delay
            active, count, trial = "", int(gain != 1.), ""
            if case.label == "rounded4_A":
                # The rounded case inherits the four fitted resistivities.
                assert np.array_equal(np.round(four_rho, 2), rho)
                count = 4
        else:
            rho, h, gain, delay, active, count, trial = optimize(
                case, engine, obs, u, all_gates, starts)
        y = gain * engine.predict(rho, h, delay_us=delay)
        if case.label == "fixed4_A":
            four_rho = rho
        if case.label == "rounded4_A":
            write_csv("benchmark.csv", [dict(
                gate=i+1, center_us=fw.GATES[i]*1e6, median_V_m2_A=obs[i],
                nominal3_V_m2_A=ratio[i]*obs[i], nominal3_rel_pct=100*(ratio[i]-1),
                rounded4_A_V_m2_A=y[i], rounded4_A_rel_pct=100*(y[i]/obs[i]-1),
                median_uncertainty_fraction=u[i]) for i in range(N)])
        y_check = gain * check.predict(rho, h, delay_us=delay, n=16)
        assert np.all(y > 0) and np.all(y_check > 0)
        e, logdiff = y / obs - 1, np.log(y / obs)
        sq = 100 * rms(y[:, None] / data - 1., axis=0)
        # Absolute error at the closest and farthest admissible median per gate.
        e_near = np.abs(y / np.clip(y, low, high) - 1)
        e_far = np.maximum(abs(y/low-1), abs(y/high-1))
        summary.append(dict(
            model=case.label, fitted_parameters=count, rho_ohm_m=vector(rho),
            h_m=vector(h), z_m=vector(np.cumsum(h)), gain=gain, delay_us=delay,
            bound_hits=active, rms_rel_pct=100*rms(e), peak_abs_rel_pct=100*max(abs(e)),
            peak_gate=int(np.argmax(abs(e))+1), rms_ln=rms(logdiff),
            rms_ln_over_u=rms(logdiff/u), min_pred_over_median=min(y/obs),
            max_pred_over_median=max(y/obs), gates_below_all=int(np.sum(y<ordered[:, 0])),
            gates_above_all=int(np.sum(y>ordered[:, -1])),
            record_rms_p10_pct=np.quantile(sq, .10), record_rms_p50_pct=np.median(sq),
            record_rms_p90_pct=np.quantile(sq, .90),
            deletion_lower_pct=100*rms(e_near), deletion_upper_pct=100*rms(e_far),
            max_alt_forward_rel=max(abs(y_check/y-1)), trial_rms_objectives=trial))
        print(case.label, f"RMS {100*rms(e):.5f}%, peak {100*max(abs(e)):.5f}%", active,
              flush=True)
        for i in range(N):
            gates.append(dict(model=case.label, gate=i+1, center_us=fw.GATES[i]*1e6,
                modeled_post_zero_us=fw.GATES[i]*1e6+delay-4, median_V_m2_A=obs[i],
                min_V_m2_A=ordered[i, 0], max_V_m2_A=ordered[i, -1],
                median_lower_V_m2_A=low[i], median_upper_V_m2_A=high[i],
                u_median_fraction=u[i], pred_V_m2_A=y[i],
                pred_over_median=y[i]/obs[i], rel_pct=100*e[i], ln_over_u=logdiff[i]/u[i]))

    # An interpolation stress test with two complementary sets of gate indices.
    for case in [cases[3], four, cases[7], cases[8], cases[-1]]:
        for parity in (0, 1):
            train = (np.arange(1, N+1) % 2 == parity)
            rho, h, gain, delay, active, _, _ = optimize(case, engine, obs, u, train, starts)
            e = gain * engine.predict(rho, h, delay_us=delay) / obs - 1.
            omitted.append(dict(model=case.label, train="odd" if parity else "even",
                                rho_ohm_m=vector(rho), h_m=vector(h), bound_hits=active,
                                train_rms_rel_pct=100*rms(e[train]),
                                withheld_rms_rel_pct=100*rms(e[~train]),
                                withheld_max_abs_rel_pct=100*max(abs(e[~train]))))
    write_csv("models.csv", summary)
    write_csv("gate_residuals.csv", gates)
    write_csv("alternating_gates.csv", omitted)
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, default=2,
                        help="Initial models per fit (default 2).")
    args = parser.parse_args()
    if args.starts < 1:
        parser.error("--starts must be positive")
    run(args.starts)
