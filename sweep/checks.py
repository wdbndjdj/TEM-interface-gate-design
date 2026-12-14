"""Independent forward comparisons and covariance-mismatch diagnostics."""
import numpy as np
from .models import (ALL, DESIGN_I, INPUT, OUT, PROFILES, ROOT,
                     load, model, save, thickness)
from .correlation import (archive, diagnostics, estimate, fixed_endpoints, matrices,
                          table, variants, RIDGE)
from .enclose import differences, dot, fp, norm
from decision import Spec, evaluate, predict, Z
from forward import GATES
from offset_validation import WireTalbot
from noise_stress import probability
from scipy.special import ndtr


def direct(key, z, sign, wire=None):
    rho, depths, rise = PROFILES[key]
    spec = Spec(rho=rho, depth=depths)
    curves = []
    for i, point in enumerate(z):
        if wire is None:
            y = predict(spec, rise*i, .1*point[:4], .1*point[4])[:20]
        else:
            h = np.array(thickness(key))
            h[-1] -= rise*i
            y = wire.predict(np.asarray(rho)/(1.+.1*point[:4]), h, .1*point[4])
        assert len(y) == 20 and np.min(y) > 0
        curves.append(y)
    v = model(key)[1]
    g = sign*(np.log1p(-.005)-np.log1p(.005))
    return v*(np.log(curves[1]/curves[0])+g)


def forward_checks(wire=True):
    """Contrast depth alone against the nuisance pair chosen on gates 7-20."""
    engine = WireTalbot() if wire else None
    rows, summary, witnesses = [], [], []
    for key, (rho, depths, rise) in PROFILES.items():
        late = np.array(load(INPUT/f"{key}-ind-late.json")["pair"])
        if key == "A":
            full = np.array(load(ROOT/"quadratic"/"witness.json")["pair_normalized"])
        else:
            full = np.array(load(INPUT/f"{key}-ind-full.json")["pair"])
        # Equalise c1 and timing across the two models, holding every other
        # parameter of the late-fit pair fixed, without re-fitting.
        same = late.copy()
        same[:, [0, 4]] = late[:, [0, 4]].mean(axis=0)
        values = {}
        for name, z, sign in [("nominal", np.zeros((2, 5)), 0), ("full", full, 1),
                              ("late", late, 1), ("matched", same, 1)]:
            y = direct(key, z, sign)
            vals = dict(regime=key, contrast=name, area_all=np.linalg.norm(y),
                        area_first6=np.linalg.norm(y[:6]), area_late=np.linalg.norm(y[6:]))
            if wire:
                w = direct(key, z, sign, engine)
                vals.update(wire_all=np.linalg.norm(w), wire_late=np.linalg.norm(w[6:]),
                            wire_first6=np.linalg.norm(w[:6]), difference=np.linalg.norm(y-w))
                assert vals["difference"] < .001
            values[name] = y
            witnesses.append(vals)
        y = values["nominal"]
        p, f = differences(key, [[0.]*5]*2, 0)
        share = fp.bracket(dot(f[:6], f[:6])*100/dot(f, f), 14)
        area_share = 100*(y[:6]@y[:6])/(y@y)
        assert float(share[0])-1e-8 <= area_share <= float(share[1])+1e-8
        for j, time in enumerate(GATES[:20]):
            rows.append(dict(regime=key, gate=j+1, centre_us=1e6*time,
                             **{tag: a[j] for tag, a in values.items()}))
        summary.append(dict(regime=key, depth_m=depths[-1], rise_m=rise,
            nominal_distance=np.linalg.norm(y), nominal_late=np.linalg.norm(y[6:]),
            early_share_percent=area_share, share_lower_percent=float(share[0]),
            share_upper_percent=float(share[1]),
            late_pair_early=np.linalg.norm(values["late"][:6]),
            late_pair_late=np.linalg.norm(values["late"][6:]),
            late_pair_restored=np.linalg.norm(values["late"]),
            matched_early=np.linalg.norm(values["matched"][:6]),
            delta_c1_percent=10*(late[1, 0]-late[0, 0]),
            delta_tau_us=.1*(late[1, 4]-late[0, 4])))
    table("gate_contrasts.csv", rows)
    table("direct_summary.csv", summary)
    if wire:
        table("wire_crosscheck.csv", witnesses)
    return summary


def mismatched(R, name):
    """At two feasible polynomial means, use the old fitted score/threshold."""
    token = "A-emp-"+name
    w = load(INPUT/(token+".json"))
    h = load(OUT/(token+".json"))["quadratic"]["polynomial"]["threshold"]
    ids = np.array(w["gates"])-1
    C, v = model("A")
    T = np.linalg.inv(np.linalg.cholesky(matrices()["emp"][np.ix_(ids, ids)]))
    U = np.asarray(w["seed_rows"])
    for j in range(len(U)):
        for k in range(j):
            U[j] -= (U[k]@U[j])*U[k]
        U[j] /= np.linalg.norm(U[j])
    assert np.max(abs(U@U.T-np.eye(4))) < 1e-10
    projected = U @ T
    means = [evaluate(C[i], np.asarray(w["pair"][i]))+v*np.log1p((1-2*i)*.005)
             for i in (0, 1)]
    obs = np.array([projected@x[ids]-U@w["origin"] for x in means])
    cov = projected @ R[np.ix_(ids, ids)] @ projected.T
    p = [probability(obs, np.asarray(w["A"]), cov, n, h) for n in (16, 24)]
    assert np.max(abs(p[0]-p[1])) < 1e-10
    diff = (means[1]-means[0])[ids]
    d = np.sqrt(diff @ np.linalg.solve(R[np.ix_(ids, ids)], diff))
    return {name+"_null": p[1][0], name+"_alternative": p[1][1],
            name+"_same_pair_ceiling": ndtr(d-Z),
            name+"_GH_difference": np.max(abs(p[0]-p[1]))}


def split_scores(x, s):
    """Two held-out blocks by file index. Diagnose shape only, not noise scale."""
    _, _, _, idx, dif, mag, _, _ = estimate(x, s)
    blocks = np.array_split(np.arange(len(dif)), 2)
    rows = []
    for j, train in enumerate(blocks):
        test = blocks[1-j]
        cutoff = np.quantile(mag[train], .75, method="linear")
        tr = train[mag[train] <= cutoff]
        te = test[mag[test] <= cutoff]
        fit = (1-RIDGE)*np.corrcoef(dif[tr].T)+RIDGE*np.eye(20)
        held = np.corrcoef(dif[te].T)
        assert min(len(tr), len(te)) > 20
        # Log-determinant discrepancy, normalised by dimension. No claim
        # that conditional differences are independent Gaussian samples.
        for label, r in dict(matrices(), emp=fit).items():
            logdet = np.linalg.slogdet(r)[1]
            score = (logdet+np.trace(np.linalg.solve(r, held)))/20
            rows.append(dict(train_block=j+1, candidate=label, n_train=len(tr),
                             n_test=len(te), training_cutoff=cutoff,
                             held_neighbour=np.diag(held, 1).mean(), score=score))
    table("block_check.csv", rows)
    return rows


def noise_checks():
    x, s = archive()
    rows = []
    for label, args in variants().items():
        R, _, _, ix, _, _, sel, cutoff = estimate(x, s, **args)
        rows.append(dict(variant=label, n_pairs=len(ix), n_selected=int(sel.sum()),
                         cutoff=cutoff, **diagnostics(R), **mismatched(R, "n5"),
                         **mismatched(R, "full"), **fixed_endpoints(R)))
    table("correlation_sensitivity.csv", rows)
    r = [dict(model=tag, **diagnostics(a), **fixed_endpoints(a))
         for tag, a in matrices().items()]
    table("independent_score.csv", r)
    return rows, split_scores(x, s)
