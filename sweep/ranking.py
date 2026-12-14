"""Exhaustive ceilings for gate budgets under known non-diagonal noise."""
from itertools import combinations
import numpy as np
from .models import INPUT, OUT, load, save
from .enclose import (I, FLOOR, F, ZLO, cdf, checked_R, differences, dot, interval, up)


def rankings(noise, write=True, four=False):
    """Every rival gets a feasible pair, not a claim of global pair minimisation."""
    assert not four or noise == "emp"
    label, size, token = ("four", 4, "n5") if four else (noise, 15, "best")
    pool = load(INPUT/f"rank_{label}.json")
    proposal = load(INPUT/f"A-{noise}-{token}.json")
    proof = load(OUT/f"A-{noise}-{token}.json")
    assert proof["gates"] == proposal["gates"]
    R = checked_R(noise)
    sub = np.array(list(combinations(range(20), size)), dtype=int)
    if four:
        assert sub.shape == (4845, 4) and len(proof["gates"]) == 5
        chosen = np.zeros(len(sub), dtype=bool)
    else:
        assert proof["gates"] == pool["top"][0]["gates"]
        chosen = np.all(sub+1 == np.array(proof["gates"]), axis=1)
        assert sub.shape == (15504, 15) and chosen.sum() == 1
    pairs = [differences("A", r["pair"]) for r in pool["proposals"]]
    inv = np.linalg.inv(R[sub[:, :, None], sub[:, None, :]])
    info = dict(noise=noise, count=len(sub), selected=proof["gates"], pairs=len(pairs))
    for j, tag in enumerate(("polynomial", "finite")):
        lo = np.stack([p[j].lo for p in pairs])
        hi = np.stack([p[j].hi for p in pairs])
        mid = .5*(lo+hi)
        # Approximate distances only decide *which* pair to certify per subset.
        def approx(x):
            y = x[sub]
            return np.einsum("bi,bij,bj->b", y, inv, y)
        which = np.argmin([approx(x) for x in mid], axis=0)
        upper = np.zeros(len(sub))
        for start in range(0, len(sub), 512):
            s = slice(start, start+512)
            k, b = sub[s], which[s, None]
            y = I(lo[b, k], hi[b, k])
            A = I(R[k[:, :, None], k[:, None, :]])
            t = np.einsum("bij,bj->bi", inv[s], mid[b, k])
            At = dot(A, I(t[:, None, :]))
            r = y - At
            # y'R^-1 y = t'(2y-Rt)+r'R^-1 r for *any* dyadic t.
            # Principal submatrices inherit the certified eigenvalue floor.
            ss = dot(I(t), y*2-At) + dot(r, r)/interval(FLOOR[noise])
            upper[s] = ss.sqrt().hi
        assert np.isfinite(upper).all() and min(upper) > 0
        which_rival = int(np.argmax(np.where(chosen, -1., upper)))
        cap = up(float(upper[which_rival]))
        other = up(cdf(cap-ZLO, True))
        floor = F(str(proof["quadratic"][tag]["power_lower"]))
        info[tag] = dict(winner_lower=float(floor), rival_distance_upper=float(cap),
                         rival_power_upper=float(other), unique=bool(floor > other),
                         limiting_rival=(sub[which_rival]+1).tolist(),
                         assignments=np.bincount(which, minlength=len(pairs)).tolist())
        assert sum(info[tag]["assignments"]) == len(sub)
        if four:
            del info[tag]["unique"]
            assert other < F(4, 5) < floor
            info[tag]["minimum_count"] = 5
        else:
            assert info[tag]["unique"]
    if write:
        save(OUT/f"ranking_{label}.json", info)
    return info
