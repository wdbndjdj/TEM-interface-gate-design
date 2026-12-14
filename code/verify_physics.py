"""Independently replay published nuisance points and simulate their decisions.

No interpolation, numerical quadrature over noise, or adversarial optimization
enters this check. The same 20 independent Gaussian observations are reused
across cases. Monte Carlo errors across cases are therefore correlated.
"""
import argparse
import csv
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
for folder in (HERE.parent, HERE.parents[1] / "research"):
    if (folder / "quadratic" / "witness.json").is_file():
        sys.path[:0] = [str(folder / "code"), str(folder / "quadratic")]
        break

import numpy as np
from scipy.special import roots_legendre
from decision import Design, Spec, predict, whitening
from forward import DATA, GATES, Square
import statistic


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def replay(meta, row):
    rho = tuple(map(float, meta["rho_ohm_m"].split()))
    depth = tuple(map(float, meta["depths_m"].split()))
    phase = float(meta["phase_us"])
    f = float(meta["width_fraction"])
    ix, W, v = whitening(Design())
    c = np.array([float(row[f"c{i}"]) for i in range(1, 5)])
    tau = float(row["tau_us"])
    gain = float(row["relative_gain"])
    up = float(row["rise_m"])
    assert max(abs(c)) <= .1 and abs(tau) <= .1 and abs(gain) <= .005
    assert up == 2*int(row["side"])
    if meta["width_mode"] == "fixed":
        # Twelve separate subgate evaluations give a second route to the
        # fixed-aperture average. The delay is independent of the aperture.
        x, weights = roots_legendre(12)
        engine = Square(times=(GATES[:, None]*(1+.5*f*x)).ravel())
        spec = Spec(rho, depth, phase_us=phase)
        def curve(h, change, dt):
            a = predict(spec, h, change, dt, engine).reshape(-1, len(x))
            return a @ (weights/2)
    else:
        spec = Spec(rho, depth, phase_us=phase, fraction=f)
        def curve(h, change, dt):
            return predict(spec, h, change, dt)
    repeat = curve(up, c, tau)
    reference = curve(0., np.zeros(4), 0.)
    mu = W @ (np.log(repeat[ix]) - np.log(reference[ix])) + np.log1p(gain)*v
    y = np.array([float(row[f"y{i}"]) for i in range(4)])
    err = np.max(abs(statistic.projected(mu)-y))
    assert err < 1e-7
    return mu, err


def run(dest):
    models = {m["case"]: m for m in rows(dest / "physics_stress.csv")}
    selected = {"A", "width_20pct", "width_10pct_fit", "phase_+4us", "B",
                "fixed4_C", "fixed4_A_free_delay"}
    records, means, errors = [], [], []
    total = 0
    for row in rows(dest / "physics_witnesses.csv"):
        mu, err = replay(models[row["case"]], row)
        total += 1
        errors.append(err)
        if ((row["case"] in selected and row["point"] == "adverse")
            or (row["case"] == "B" and row["point"] in ("two_blocks_3pct", "layer3_10pct"))):
            records.append(row)
            means.append(mu)
    seed = 20261213
    rng = np.random.default_rng(seed)
    n = 1_000_000
    counts = np.zeros(len(means), dtype=int)
    for j in range(0, n, 10000):
        noise = rng.normal(size=(10000, 20))
        for i, mean in enumerate(means):
            counts[i] += np.sum(statistic.reject(noise + mean))
    samples = []
    for row, count in zip(records, counts):
        p, mc = float(row["p_reject"]), count/n
        se = np.sqrt(p*(1-p)/n)
        z = (mc-p)/se
        assert abs(z) < 6.
        samples.append(dict(case=row["case"], side=row["side"], point=row["point"],
                            seed=seed, draws=n, rejections=count, gh16=p, simulated=mc,
                            standard_error=se, standardized_difference=z))
    with (dest / "physics_mc.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)
    print("Rows replayed", total, "max absolute projected difference", max(errors))
    print("Rows simulated", len(samples), "max absolute z",
          max(abs(r["standardized_difference"]) for r in samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=(
        DATA.parent / "results" / "physics_stress" if HERE.name == "code" else HERE))
    run(parser.parse_args().output)
