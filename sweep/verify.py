"""Verify fixed subset-specific tests on continuous boxes, independently of fitting."""
from fractions import Fraction as F
import numpy as np
from .models import INPUT, ROOT, OUT, digest, load, model, save
from .enclose import (I, cc, cdf, down, up, differences, dot, error_radii, interval,
                      norm, power_up, quantile, stack, support, whitener, ZHI, ZLO)


def projected_rows(seeds, W):
    # W has data coordinates in columns. Interval Gram--Schmidt in the
    # independent-noise coordinates keeps the axial Gaussian independent.
    for row in cc.orthogonal_rows(seeds):
        yield row, dot(I(W.lo.T, W.hi.T), row)


def bound_linear(C, v, W, rec, delta):
    (_, p), = list(projected_rows([rec["direction"]], W))
    signed = []
    cells = []
    gain = [cc.log_gain_endpoint(t) for t in (-1, 1)]
    for i in (0, 1):
        ctr = dot(I(C[i]), p)*(1-2*i)
        g = dot(I(v), p)*(1-2*i)
        hi = np.maximum(*[(ctr+g*b).hi for b in gain])
        scale = 1 << 38
        assert np.isfinite(hi).all() and abs(hi).max() < 1e4
        num = np.ceil(hi*scale).astype(np.int64)
        m, stats = support(num, 1e-7, scale)
        signed.append(m)
        cells.append(stats)
    out = {"cover": cells}
    for experiment, (d0, d1) in (("polynomial", (F(0), F(0))), ("finite", delta)):
        threshold = up(ZHI + signed[0] + d0, 13)
        lower = cdf(-signed[1]-d1-threshold, False)
        out[experiment] = dict(threshold=float(threshold), power_lower=float(down(lower)))
    return out


def quadratic_cover(C, v, W, rec):
    """Maximise sign*(r-i*d-w'Aw)+k*||2Aw||^2 with directed rounding."""
    A = np.asarray(rec["A"])
    seed = np.asarray(rec["seed_rows"])
    origin = np.asarray(rec["origin"])
    n = len(A)
    assert A.shape == (n, n) and np.array_equal(A, A.T)
    assert seed.shape == (n+1, len(v)) and origin.shape == v.shape
    rows = list(projected_rows(seed, W))
    ref = F(str(rec["training"]["distance"]))
    ks = list(map(lambda x: F(str(x)), rec["K"]))
    assert len(ks) == 2 and min(ks) > 0
    frob = norm(I(A.ravel()))
    aa = [I(r) for r in A]
    budgets = []
    for i in (0, 1):
        sign, k = 1-2*i, ks[i]
        H = [a*(-sign)+dot(I(A), a)*(4*k) for a in aa]
        end = []
        a2 = 0.
        for s in (-1, 1):
            m = I(C[i].reshape(-1, len(v))) + cc.log_gain_endpoint(s)*I(v)
            p = stack(dot(m, u)-dot(I(origin), row) for row, u in rows)
            w = p[:, 1:]
            aw = stack(dot(w, a) for a in aa)
            a2 = max(a2, float((dot(aw, aw)*4).hi.max()))
            hw = stack(dot(w, h) for h in H)
            end.append((p[:, 0]*(sign*.5), w, hw))
        constant = interval(-sign*i*ref)
        # Exact integer sums of upper bilinear controls, rounded up
        # after their weighted averages. The original overflow guards apply.
        tensor = np.stack([cc.product_controls(end[l], end[r], constant)
                           for l, r in ((0, 0), (0, 1), (1, 1))], axis=-1)
        eps, info = support(tensor)
        # Conditional Gaussian expansion in the centred pure quadratic
        # noise; S7 derives both terms including the 1/2 Taylor factor.
        f = up(float(frob.hi), 14)
        rem = up(F(".4")*f*up(a2)+F(".242")*f*f, 14)
        budgets.append(dict(**info, epsilon=eps, a2=up(a2), remainder=rem))
    return ref, ks, budgets, up(float(frob.hi), 14)


def operating_point(ref, ks, budgets, delta):
    d0, d1 = delta
    # To obtain size .05 after transfer, require Phi(-z-d0) before transfer.
    base = cdf(-ZHI-d0, False)
    q = quantile(1-base+budgets[0]["remainder"], True)
    t = up(q + budgets[0]["epsilon"], 13)
    y = ref - budgets[1]["epsilon"] - t
    assert q > 0 and 2*ks[0] >= q and 2*ks[1] >= y
    # sqrt(1+x) <= 1+x/2 for x>=0. Negative y only helps.
    p = cdf(y, False)-budgets[1]["remainder"]
    if d1:
        p = cdf(quantile(p, False)-d1, False)
    return dict(threshold=float(t), threshold_decimal=f"{float(t):.13f}",
                power_lower=float(down(p)), size_upper=.05)


def bound_quadratic(C, v, W, rec, delta):
    D, ks, cover, frob = quadratic_cover(C, v, W, rec)
    result = dict(frobenius_upper=float(frob), rank=len(rec["A"]), sides=[])
    for tag, ds in (("polynomial", (F(0), F(0))), ("finite", delta)):
        result[tag] = operating_point(D, ks, cover, ds)
    for s in cover:
        result["sides"].append({k: float(x) if isinstance(x, F) else x for k, x in s.items()})
    return result


def centroid(key, mix):
    total = sum(F(x["weight"]) for x in mix)
    assert total > 0 and all(x["weight"] >= 0 and x["sign"] in (-1, 1) for x in mix)
    combined = [I(0.), I(0.)]
    for x in mix:
        points = differences(key, x["x"], x["sign"])
        for i, y in enumerate(points):
            combined[i] = combined[i] + y*(F(x["weight"])/total)
    return combined


def projected_radii(rec, W, delta):
    """For 15 channels, check all opposite sign pairs in the error box.

    The event depends only on the four Gaussian coordinates of the score.
    Maximum norm of the projected error is attained at a box vertex.
    """
    if len(rec["gates"]) != 15:
        return delta
    assert rec["profile"] == "A"
    rows = [p for row, p in projected_rows(rec["seed_rows"], W)]
    cases = load(ROOT/"results"/"finite_check.json")["cases"]
    idx = np.array(rec["gates"])-1
    k = np.arange(1 << 14)[:, None]
    signs = 1-2*((k >> np.arange(15)) & 1)
    ds = []
    for side, a in enumerate(cases):
        error = signs*np.asarray(a["upper_by_gate"])[idx]
        p = stack(dot(I(error), row) for row in rows)
        max_sq = float(dot(p, p).hi.max())
        b = up(max_sq**.5+1e-13)
        assert b*b >= F(max_sq)
        ds.append(min(delta[side], b))
    return ds


def verify_case(rec):
    key, noise = rec["profile"], rec["noise"]
    gates = tuple(rec["gates"])
    ids = np.array(gates)-1
    C, v = model(key)
    assert digest(C, v) == rec["tensor_sha256"]
    W = whitener(noise, gates)
    delta = error_radii(key, noise, gates)
    CX = np.ascontiguousarray(C[..., ids])
    lin = bound_linear(CX, v[ids], W, rec["linear"], delta)
    ds = projected_radii(rec, W, delta)
    quad = bound_quadratic(CX, v[ids], W, rec, ds)
    quad["radii"] = list(map(float, ds))
    pairs = differences(key, rec["pair"])
    mixed = centroid(key, rec["linear"]["mixture"])
    out = dict(profile=key, noise=noise, design=rec["design"], gates=gates,
               radii=list(map(float, delta)), linear=lin, quadratic=quad)
    for j, tag in enumerate(("polynomial", "finite")):
        a = power_up(W, pairs[j], ids)
        b = power_up(W, mixed[j], ids)
        out[tag] = dict(all_test=a, linear=b)
        assert lin[tag]["power_lower"] <= b["power_upper"] <= a["power_upper"]+1e-6
        assert quad[tag]["power_lower"] <= a["power_upper"]
    return out


def proof(token, write=True):
    rec = load(INPUT/(token+".json"))
    assert token == "-".join(rec[k] for k in ("profile", "noise", "design"))
    r = verify_case(rec)
    if write:
        save(OUT/(token+".json"), r)
    return r
