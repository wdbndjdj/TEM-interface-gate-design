"""Deterministic proposal searches. None of the optimisation outputs is a proof."""
from itertools import combinations
from types import SimpleNamespace
import numpy as np
from scipy.optimize import least_squares
from .models import (ALL, DESIGN_I, INPUT, LATE, ROOT, digest, load, model, save)
from .correlation import matrices
from decision import evaluate, width, Z
from envelope import separation

SPAN = width(.005)
START = np.array(load(ROOT/"quadratic"/"witness.json")["pair_normalized"], float)
SETS = {"full": ALL, "late": LATE, "design_I": DESIGN_I}


def whiten(C, v, R, gates):
    ids = np.array(gates)-1
    # Select the marginal covariance *before* whitening, not a submatrix
    # of a full precision or whitening matrix.
    W = np.linalg.inv(np.linalg.cholesky(R[np.ix_(ids, ids)]))
    return np.ascontiguousarray(C[..., ids] @ W.T), W @ v[ids]


def pair_means(C, v, z):
    return np.array([evaluate(C[i], np.asarray(z[i]))+(1-2*i)*SPAN*v/2 for i in (0, 1)])


def nearest(C, v, initial=START, starts=8):
    """Pair proposal; both gain endpoints are verified independently later.

    First allow the gain difference to vary, then refine with both endpoints
    when active. For subset screening a fixed endpoint pair is sufficient.
    """
    def residual(t):
        return evaluate(C[1], t[5:10])-evaluate(C[0], t[:5])-SPAN*t[-1]*v

    def jac(t):
        return np.column_stack((-evaluate(C[0], t[:5], True)[1],
                                evaluate(C[1], t[5:10], True)[1], -SPAN*v))

    gen = np.random.default_rng(312011)
    seeds = [np.r_[np.asarray(initial).ravel(), 1.], np.zeros(11),
             *gen.uniform(-.9, .9, size=(max(starts-2, 0), 11))]
    cand = []
    for x in seeds[:starts]:
        r = least_squares(residual, x, jac=jac, bounds=(-1, 1), max_nfev=150,
                          gtol=2e-11, ftol=2e-12, xtol=2e-12)
        cand.append(r)
    r = min(cand, key=lambda result: result.cost)
    # A pair is always a valid upper witness even if the search stops early.
    # The gain endpoints fix the parametrisation of the training grid.
    t = least_squares(lambda y: residual(np.r_[y, 1.]), r.x[:10],
                      jac=lambda y: jac(np.r_[y, 1.])[:, :10], bounds=(-1, 1),
                      gtol=1e-12, ftol=1e-13, xtol=1e-13, max_nfev=150)
    z = np.clip(t.x.reshape(2, 5), -1., 1.)
    return z, float(np.linalg.norm(t.fun)), float(r.x[-1])


def linear(C, v):
    """Return a direction and a finite convex combination in the same model."""
    pr = SimpleNamespace(C=C, v=v, q=SPAN, dim=5,
                         plan=SimpleNamespace(order=4, gain=.005),
                         no_gain=lambda side, x: evaluate(C[side], x))
    info, u, mix = separation(pr, tol=2e-7, steps=45)
    return dict(direction=u.tolist(), search_margin=info["margin"],
                mixture=[dict(weight=float(w), x=np.clip([a, b], -1., 1.).tolist(),
                              sign=int(s)) for w, a, b, s in mix])


def screen(noise, maxiter=120, size=15):
    """Cutting-plane pair screen at a specified fixed gate budget."""
    R = matrices()[noise]
    C, v = model("A")
    sub = np.array(list(combinations(range(20), size)), dtype=int)
    prec = np.linalg.inv(R[sub[:, :, None], sub[:, None, :]])
    caps = np.full(len(sub), np.inf)
    done = np.zeros(len(sub), bool)
    bounds = []
    start, d, _ = nearest(*whiten(C, v, R, ALL), starts=16)

    def add(z, ids):
        m = pair_means(C, v, z)
        y = (m[1]-m[0])[sub]
        d = np.sqrt(np.einsum("bi,bij,bj->b", y, prec, y))
        np.minimum(caps, d, out=caps)
        bounds.append(dict(pair=z.tolist(), gates=list(map(int, ids))))

    add(start, ALL)
    # Each time, tighten the still largest unchecked upper bound.
    best = -np.inf
    for _ in range(maxiter):
        j = int(np.argmax(np.where(done, -np.inf, caps)))
        if caps[j] < best - .003:
            break
        ids = sub[j]+1
        z, d, g = nearest(*whiten(C, v, R, ids), initial=start, starts=2)
        add(z, ids)
        done[j] = True
        best = caps[done].max()
    ranking = np.argsort(-caps)
    assert done[ranking[0]]
    summary = [dict(gates=(sub[j]+1).tolist(), ceiling_d=float(caps[j]),
                    optimised=bool(done[j])) for j in ranking[:8]]
    return dict(noise=noise, top=summary, proposals=bounds,
                checked=len(sub), searched=int(done.sum()))


def training(C, v, z, rank=3, weight=65., iterations=9, K=None, rotate=0.):
    """Find a quadratic rule for the subset, reorienting all rows.

    K enters the training objective as a multiple of the original variance
    (constant 2||A||^2 included); the proof uses the linear-noise component
    alone, with a separate bound for the centred pure quadratic noise.
    """
    import search as sc
    M = pair_means(C, v, z)
    u = M[1]-M[0]
    distance = float(np.linalg.norm(u))
    u /= distance
    P = np.eye(len(v))-np.outer(u, u)
    D = np.array([C[i].reshape(-1, len(v)) + (1-2*i)*SPAN*v/2-M[i] for i in (0, 1)])
    a = np.vstack((D[0]@P, D[1]@P, weight*SPAN*v@P))
    rows = np.linalg.svd(a, full_matrices=False)[2]
    rows *= np.where(rows[:, :1] >= 0, 1., -1.)
    V = rows[:rank].copy()
    if rotate:
        V[-1] = (V[-1] + rotate*rows[rank])/np.hypot(1., rotate)
    axes = [np.unique(np.r_[-np.cos(np.arange(5)*np.pi/4), z[i, j]])
            for i in range(2) for j in range(5)]
    grid = []
    for i in range(2):
        a = sc.transform(C[i], [sc.bern(x, 4) for x in axes[5*i:5*i+5]])
        a = a.reshape(-1, len(v)) + (1-2*i)*SPAN*v/2-M[i]
        grid.append(np.r_[a, a-(1-2*i)*SPAN*v])
    if K is None:
        K = (1., max(.5, np.ceil((distance-Z)*10)/20+.05))
    old = sc.K
    sc.K = tuple(map(float, K))
    best = None
    try:
        for it in range(iterations):
            A, count, slacks = sc.optimize(grid, u, V)
            bounds = []
            for i in range(2):
                H = sc.loss_controls(A, i, D, u, V, SPAN, v)
                bound, x0 = sc.suggest_violation(H, tol=2e-6)
                bounds.append(float(bound))
                if bound > slacks[i]+1.5e-6:
                    x, val = sc.local_search(x0, A, i, C, M, v, SPAN, u, V)
                    m = evaluate(C[i], x[:5]*2-1)+(1-2*i)*SPAN*v*(.5-x[5])-M[i]
                    grid[i] = np.vstack((grid[i], m))
            if best is None or sum(bounds) < sum(best[0]):
                best = (bounds, A, it)
            if np.max(np.array(bounds)-slacks) <= 2.1e-6:
                break
    finally:
        sc.K = old
    bounds, A, turn = best
    return dict(pair=z.tolist(), origin=(M[0]+.5*np.log1p(-.005**2)*v).tolist(),
                seed_rows=np.vstack([u, V]).tolist(), A=A.tolist(), K=list(map(float, K)),
                training=dict(distance=distance, rank=rank, weight=weight,
                              rotate=rotate, best_round=turn, estimated_loss=bounds))


def train_case(key, noise, name, gates, starts=16, **options):
    C, v = model(key)
    X, b = whiten(C, v, matrices()[noise], gates)
    z, d, g = nearest(X, b, starts=starts)
    lin = linear(X, b)
    if key == "C":
        from .tilt import propose
        rec = propose(X, b, z, **options)
    else:
        rec = training(X, b, z, **options)
    rec.update(profile=key, noise=noise, design=name, gates=list(map(int, gates)),
               tensor_sha256=digest(C, v), linear=lin, free_gain_fraction=g)
    return rec
