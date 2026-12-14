"""Summaries, sanity checks and case discovery. All internal powers are fractions."""
import csv
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from .models import ALL, DESIGN_I, INPUT, LATE, OUT, PROFILES, ROOT, load, model, digest
from .correlation import prepare, table
from .enclose import up, down

TOKENS = (["A-ind-late"] + [f"{key}-ind-{tag}" for key in "BCD" for tag in ("full", "late")]
          + [f"A-{tag}-{which}" for tag in ("ar", "emp")
             for which in ("full", "late", "best", "design_I")] + ["A-emp-n5"])


def read(name):
    with (OUT/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def baseline(which, tag):
    """Use the original, independently checked polynomial and quadrature proofs."""
    def record(name):
        return load(ROOT/"results"/(name+".json"))
    finite = tag == "finite"
    fc, fp = record("implications"), record("finite_pairs")
    if which in ("best", "design_I"):
        r = next(a for a in record("gate_subset")["minimal_designs"] if a["name"] == "keep_1_5")
        lo = fc["minimal_power_intervals"]["keep_1_5"][0] if finite else r["power_lower"]
        hi = fp["minimal"]["keep_1_5"]["power_upper"] if finite else r["all_test_power_upper"]
        return dict(lower=float(lo), upper=float(hi), gates=DESIGN_I)
    assert which == "full"
    cert = record("certificate")
    lin = record("linear_bounds")
    return dict(lower=float(fc["full_power_interval"][0] if finite else
                            cert["probabilities"]["polynomial"]["power_lower"]),
                upper=float(fp["all_20"]["power_upper"] if finite else cert["pair"]["power_upper"]),
                linear_lower=float(fc["linear_power_interval"][0] if finite else lin["linear_power_lower"]),
                linear_upper=float(fp["linear_centroid"]["power_upper"] if finite else lin["linear_power_upper"]),
                gates=ALL)


def bounds(key, noise, which, tag):
    if noise == "ind" and key == "A" and which != "late":
        return baseline(which, tag)
    name = f"{key}-{noise}-{which}"
    r = load(OUT/(name+".json"))
    w = load(INPUT/(name+".json"))
    assert w["tensor_sha256"] == digest(*model(key))
    assert w["gates"] == r["gates"] and r["quadratic"][tag]["size_upper"] == .05
    assert (r["profile"], r["noise"], r["design"]) == (key, noise, which)
    if which in ("full", "late", "design_I"):
        assert tuple(r["gates"]) == dict(full=ALL, late=LATE, design_I=DESIGN_I)[which]
    return dict(lower=r["quadratic"][tag]["power_lower"], upper=r[tag]["all_test"]["power_upper"],
                linear_lower=r["linear"][tag]["power_lower"], linear_upper=r[tag]["linear"]["power_upper"],
                gates=tuple(r["gates"]))


def drop(a, b):
    # Difference of two brackets, not a subtraction of their respective ceilings.
    def pts(x, y):
        return 100*(F(str(x))-F(str(y)))
    return (float(down(pts(a["lower"], b["upper"]), 10)),
            float(up(pts(a["upper"], b["lower"]), 10)))


def summarize(write=True):
    direct = {x["regime"]: x for x in read("direct_summary.csv")}
    profiles, noise_rows = [], []
    for tag in ("finite", "polynomial"):
        for key, (rho, dep, h) in PROFILES.items():
            a, b = [bounds(key, "ind", which, tag) for which in ("full", "late")]
            dl, du = drop(a, b)
            assert 0 < dl <= du and a["lower"] > a["linear_upper"]
            profiles.append(dict(regime=key, experiment=tag, depths_m=" ".join(map(str, dep)),
                   resistivities_ohm_m=" ".join(map(str, rho)), rise_m=h,
                   direct_share_percent=float(direct[key]["early_share_percent"]),
                   linear_lower=a["linear_lower"], linear_upper=a["linear_upper"],
                   full_lower=a["lower"], full_upper=a["upper"],
                   late_linear_lower=b["linear_lower"], late_linear_upper=b["linear_upper"],
                   late_lower=b["lower"], late_upper=b["upper"],
                   drop_lower_pp=dl, drop_upper_pp=du))
        for noise in ("ind", "ar", "emp"):
            a, b, c, d = [bounds("A", noise, k, tag) for k in ("full", "late", "best", "design_I")]
            dl, du = drop(a, b)
            assert len(c["gates"]) == 15 and c["lower"] <= a["upper"]
            if noise != "ind":
                rank = load(OUT/f"ranking_{noise}.json")
                assert rank["count"] == 15504 and rank[tag]["unique"]
                assert rank[tag]["winner_lower"] == c["lower"] > rank[tag]["rival_power_upper"]
                assert tuple(rank["selected"]) == c["gates"]
            minimum = "none" if noise == "ar" else 15
            if noise == "emp":
                small = bounds("A", "emp", "n5", tag)
                four = load(OUT/"ranking_four.json")
                assert four["count"] == 4845 and four[tag]["rival_power_upper"] < .8
                assert four[tag]["winner_lower"] == small["lower"] > .8
                assert tuple(four["selected"]) == small["gates"]
                minimum = 5
            if noise == "ar":
                assert a["upper"] < .8
            noise_rows.append(dict(noise=noise, experiment=tag, full_lower=a["lower"],
                full_upper=a["upper"], late_lower=b["lower"], late_upper=b["upper"],
                drop_lower_pp=dl, drop_upper_pp=du, design_I_lower=d["lower"], design_I_upper=d["upper"],
                best_15_lower=c["lower"], best_15_upper=c["upper"],
                best_15_omitted=" ".join(str(g) for g in ALL if g not in c["gates"]),
                min_count_80=minimum))
    if write:
        table("regimes.csv", profiles)
        table("noise_comparison.csv", noise_rows)
    return profiles, noise_rows


def check():
    assert __debug__, "Do not use -O"
    info = prepare(write=False)
    for filename, key in [("sample_correlation", "raw_R"), ("design_correlation", "used_R")]:
        a = np.loadtxt(OUT/(filename+".csv"), delimiter=",", skiprows=1)[:, 1:]
        assert np.allclose(a, a.T) and np.all(np.diag(a) == 1)
        assert abs(np.linalg.cond(a) - info[key]["condition_2"]) < 1e-7
    pairs = read("repeat_pairs.csv")
    assert [int(x["column_1"]) for x in pairs] == list(range(1, 775, 2))
    assert sum(int(x["retained"]) for x in pairs) == 290
    for name in TOKENS:
        a = load(OUT/(name+".json"))
        for tag in ("polynomial", "finite"):
            assert 0 < a["quadratic"][tag]["power_lower"] <= a[tag]["all_test"]["power_upper"] <= 1.
            assert 0 < a["linear"][tag]["power_lower"] <= a[tag]["linear"]["power_upper"] <= 1.
        assert len(a["quadratic"]["sides"]) == 2 and a["quadratic"]["rank"] == 3
    for key in "BCD":
        uniform = load(OUT/f"uniform_{key}.json")
        assert uniform["model_sha256"] == digest(*model(key))
        assert max(x["delta"] for x in uniform["cases"]) < .00025
    for name, new in zip(("regimes.csv", "noise_comparison.csv"), summarize(write=False)):
        old = read(name)
        assert len(old) == len(new)
        for a, b in zip(old, new):
            for k, val in b.items():
                if isinstance(val, float):
                    assert abs(float(a[k])-val) < 1e-11
                else:
                    assert a[k] == str(val)
    assert len(read("gate_contrasts.csv")) == 80
    assert len(read("wire_crosscheck.csv")) == 16
    assert len(read("correlation_sensitivity.csv")) == 9
    assert len(read("block_check.csv")) == 6
    assert (ROOT/"figures"/"fig6.pdf").read_bytes().startswith(b"%PDF")
    print("Sweep checks passed: 4 profiles, 16 new rules, 3 covariances, 15-gate rankings and minimum count.")
