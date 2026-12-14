"""A tilted axial proposal for the deep profile, still three transverse rows.

During training allow a free linear term in six transverse directions. Complete
the square in the first three and absorb the other three into the axial row.
Only the final ordinary four-row score is passed to the independent verifier.
"""
import numpy as np
from scipy.optimize import linprog, minimize
from .design import SPAN, pair_means, evaluate
import search as sc


def fit(grid, u, axes, K, cap=.005):
    n, h = 3, len(axes)
    ii, jj = np.triu_indices(n)
    k = len(ii)
    B = np.zeros((k, n, n))
    B[np.arange(k), ii, jj] = B[np.arange(k), jj, ii] = .001
    W, y = [x@axes.T for x in grid], [x@u for x in grid]
    objective = np.r_[np.zeros(k+h), 1., 1.]
    A, ell, coef, cuts = np.zeros((n, n)), np.zeros(h), np.zeros(k+h+2), []
    for _ in range(400):
        worst = 0.
        for i in (0, 1):
            w, sign = W[i][:, :n], 1-2*i
            m = W[i]@ell - np.sum((w@A)*w, 1)
            a = ell[:n]-2*w@A
            pen = (a**2).sum(1)+ell[n:]@ell[n:]+2*(A**2).sum()
            losses = sign*(y[i]+m)+K[i]*pen
            j = int(np.argmax(losses))
            val = losses[j]
            actual = val-coef[k+h+i]
            worst = max(worst, actual)
            if actual > 1e-9 or not cuts:
                r, g = w[j], W[i][j]
                H = -sign*np.outer(r, r)+K[i]*(4*A-4*np.outer(r, a[j]))
                grad = np.r_[np.einsum("kij,ij->k", B, H),
                             .05*(sign*g+2*K[i]*np.r_[a[j], ell[n:]])]
                cuts.append(np.r_[grad, -np.eye(2)[i], val-grad@coef[:-2]])
        if worst < 2e-7:
            break
        c = np.asarray(cuts)
        result = linprog(objective, A_ub=c[:, :-1], b_ub=-c[:, -1],
                         bounds=[(-cap*1e3, cap*1e3)]*k+[(-5, 5)]*h+[(0, None)]*2,
                         method="highs", options={"primal_feasibility_tolerance": 1.e-9,
                                                  "dual_feasibility_tolerance": 1.e-9})
        if not result.success:
            raise ArithmeticError(result.message)
        coef = result.x
        A = np.einsum("k,kij->ij", coef[:k], B)
        ell = coef[k:-2]*.05
    return A, ell, coef[-2:]


def propose(C, v, z, weight=65., iterations=12, cap=.005, K=(1., .75)):
    M = pair_means(C, v, z)
    u = M[1]-M[0]
    distance = float(np.linalg.norm(u))
    u /= distance
    P = np.eye(len(v))-np.outer(u, u)
    D = np.array([C[i].reshape(-1, len(v))+(1-2*i)*SPAN*v/2-M[i] for i in (0, 1)])
    Y = np.vstack((D[0]@P, D[1]@P, weight*SPAN*v@P))
    axes = np.linalg.svd(Y, full_matrices=False)[2][:6].copy()
    axes *= np.where(axes[:, :1] >= 0, 1., -1.)
    grid = []
    for i in (0, 1):
        b = [sc.bern(np.unique(np.r_[-np.cos(np.arange(5)*np.pi/4), z[i, j]]), 4)
             for j in range(5)]
        a = sc.transform(C[i], b).reshape(-1, len(v))+(1-2*i)*SPAN*v/2-M[i]
        grid.append(np.r_[a, a-(1-2*i)*SPAN*v])
    best = None
    for it in range(iterations):
        A, ell, slacks = fit(grid, u, axes, K, cap)
        Q = np.zeros((6, 6))
        Q[:3, :3] = A
        bounds = []
        for i in (0, 1):
            sign = 1-2*i
            H = np.zeros((8, 8))
            H[:6, :6] = -sign*Q+4*K[i]*(Q@Q)
            H[6, 7] = H[7, 6] = sign*.5
            H[:6, 7] = H[7, :6] = .5*sign*ell-2*K[i]*Q@ell
            H[7, 7] = K[i]*(ell@ell+2*np.sum(A**2))
            X = np.c_[D[i]@axes.T, D[i]@u, np.ones(len(D[i]))]
            g = np.r_[-sign*SPAN*(v@axes.T), -sign*SPAN*(v@u), 0.]
            low = sc.product(X, H)
            increment = sc.product(X, np.outer(H@g, np.eye(8)[-1]))
            tensor = np.stack([low, low+increment, low+2*increment+g@H@g], axis=-1)
            bound, x0 = sc.suggest_violation(tensor, tol=3e-6)
            bounds.append(float(bound))

            def mean(x):
                return evaluate(C[i], x[:5]*2-1)+sign*SPAN*v*(.5-x[5])-M[i]

            if bound > slacks[i]+3e-6:
                def violation(x):
                    a = mean(x)
                    r = np.r_[a@axes.T, a@u, 1.]
                    return -r@H@r
                sol = minimize(violation, x0, method="L-BFGS-B", bounds=[(0., 1.)]*6,
                               options={"ftol": 1.e-12, "gtol": 1.e-10})
                grid[i] = np.vstack((grid[i], mean(sol.x)))
        if best is None or sum(bounds) < sum(best[0]):
            best = bounds, A, ell, it
        if max(np.array(bounds)-slacks) <= 4e-6:
            break
    bounds, A, ell, turn = best
    axial = u+ell[3:]@axes[3:]
    scale = np.linalg.norm(axial)
    axial /= scale
    shift = np.linalg.solve(2*A, ell[:3])
    origin = M[0]+.5*np.log1p(-.005**2)*v+shift@axes[:3]-(shift@A@shift)*axial/scale
    return dict(pair=z.tolist(), origin=origin.tolist(), A=(A/scale).tolist(),
                seed_rows=np.vstack([axial, axes[:3]]).tolist(), K=list(K),
                training=dict(distance=float(distance/scale), rank=3, weight=weight,
                              cap=cap, tilt=ell.tolist(), best_round=turn,
                              estimated_loss=bounds))
