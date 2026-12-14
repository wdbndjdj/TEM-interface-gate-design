"""Date-free repeat-difference correlation and its sensitivity checks."""
import csv
import numpy as np
from .models import ROOT, OUT, INPUT, load, save

RIDGE = .10
QUANTILE = .75
GATES = np.arange(20)


def table(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_matrix(name, R):
    assert R.shape == (20, 20)
    table(name, [dict(gate=int(i)+1, **{f"g{j+1:02d}": float(R[i, j]) for j in GATES})
                 for i in GATES])


def archive():
    """No interpretation of the order as elapsed time, no cross-file matching."""
    data, headers = [], []
    for name in ("output_data.csv", "output_uncertainty.csv"):
        p = ROOT / "data" / name
        with p.open(encoding="utf-8-sig") as f:
            headers.append(sum(bool(x.strip()) for x in f.readline().split("\t")))
        a = np.loadtxt(p, skiprows=1)
        assert a.shape == (21, 775) and np.isfinite(a).all() and np.all(a > 0)
        data.append(a[:20])
    assert headers == [762, 762]
    return np.log(data[0].T), np.sqrt(2)*np.median(data[1], axis=1)


def estimate(log_y, scales, start=0, q=QUANTILE, ridge=RIDGE, stride=2):
    """The quiet proxy is a pooled gate norm, not a field event label."""
    idx = np.arange(start, len(log_y)-1, stride)
    dif = log_y[idx+1] - log_y[idx]
    norm = np.linalg.norm(dif / scales, axis=1)
    cutoff = np.quantile(norm, q, method="linear")
    select = norm <= cutoff
    # Ordinary centred sample covariance of log differences. Standardise
    # *after* the screen. All 20 components use exactly the same rows.
    x = dif[select] - dif[select].mean(axis=0)
    cov = x.T @ x / (len(x)-1)
    sd = np.sqrt(np.diag(cov))
    raw = cov / np.outer(sd, sd)
    raw = (raw + raw.T)/2
    np.fill_diagonal(raw, 1.)
    R = (1-ridge)*raw + ridge*np.eye(20)
    assert np.array_equal(R, R.T) and np.all(np.diag(R) == 1.)
    np.linalg.cholesky(R)
    return R, raw, cov, idx, dif, norm, select, float(cutoff)


def diagnostics(r):
    e = np.linalg.eigvalsh(r)
    return dict(min_eigenvalue=float(e[0]), max_eigenvalue=float(e[-1]),
                condition_2=float(e[-1]/e[0]), mean_neighbour=float(np.diag(r, 1).mean()),
                median_off_diagonal=float(np.median(r[np.triu_indices(20, 1)])))


def matrices():
    r = np.asarray(load(INPUT / "correlation.json")["R"])
    return {"ind": np.eye(20), "ar": .5**np.abs(GATES[:, None]-GATES),
            "emp": r}


def variants():
    # Each changes just one convention, never the profile or marginal variances.
    return {"main": {}, "no_shrinkage": {"ridge": 0.}, "ridge_05": {"ridge": .05},
            "ridge_20": {"ridge": .20}, "other_pairing": {"start": 1},
            "all_overlapping": {"stride": 1}, "quiet_half": {"q": .5},
            "quiet_90": {"q": .9}, "untrimmed": {"q": 1.}}


def prepare(freeze=False, write=True):
    x, s = archive()
    R, raw, cov, idx, dif, length, sel, cutoff = estimate(x, s)
    if freeze:
        save(INPUT / "correlation.json", dict(quantile=QUANTILE, ridge=RIDGE, R=R.tolist()))
    known = matrices()["emp"]
    np.testing.assert_allclose(R, known, rtol=0., atol=5e-12)
    np.testing.assert_allclose(np.corrcoef(dif[sel].T), raw, rtol=0., atol=3e-14)
    assert len(idx) == 387 and sel.sum() == 290
    design = known*np.outer(s, s)
    info = dict(numerical_columns=len(x), nonempty_labels=762,
                pairs=len(idx), retained=int(sel.sum()), unused_column=775,
                cutoff_quantile=QUANTILE, cutoff_norm=cutoff, ridge=RIDGE,
                raw_R=diagnostics(raw), used_R=diagnostics(known),
                log_difference_sd=np.sqrt(np.diag(cov)).tolist(),
                design_sd=s.tolist(), sample_cov_condition=float(np.linalg.cond(cov)),
                design_cov_condition=float(np.linalg.cond(design)))
    if write:
        table("repeat_pairs.csv", [dict(column_1=int(j+1), column_2=int(j+2),
              norm=float(length[i]), retained=int(sel[i]),
              **{f"dlog_{k+1:02d}": t for k, t in enumerate(dif[i])})
              for i, j in enumerate(idx)])
        for filename, a in [("sample_covariance", cov), ("sample_correlation", raw),
                            ("design_correlation", known), ("design_covariance", design)]:
            write_matrix(filename+".csv", a)
        save(OUT / "correlation_summary.json", info)
    return info


def fixed_endpoints(R):
    """Pointwise check of the old independent score, not a minimax bound."""
    from noise_stress import probability
    from holdout import constants
    from decision import evaluate
    C, v, U, w = constants()
    coords = np.array([U @ (evaluate(C[i], np.array(w["pair_normalized"][i])) +
                       np.log1p((1-2*i)*.005)*v - w["origin"]) for i in (0, 1)])
    p = [probability(coords, np.asarray(w["A"]), U @ R @ U.T, n=n) for n in (16, 24)]
    return dict(fixed_null=float(p[1][0]), fixed_alt=float(p[1][1]),
                GH_max_difference=float(np.max(abs(p[1]-p[0]))))
