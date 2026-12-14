"""Reconstruct the rank-three quadratic witness by deterministic search.

This exploratory search uses ordinary floating point. The independent
certificate.py checks a fixed result without relying on any optimization.
Set BLAS and OpenMP thread counts to one for the closest numerical replay.
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import comb

ROOT = Path(__file__).resolve().parent
if (ROOT.parent / "code" / "decision.py").is_file():
    sys.path.insert(0, str(ROOT.parent / "code"))
from decision import Problem, field_spec, Design, bern, transform, evaluate, width

K = (1.5, 0.6)
RANK = 3
INPUT_SHAPE = (5,)*5
OUTPUT_SHAPE = (9,)*5


def make_model(frozen):
    if frozen:
        with np.load(ROOT / "model.npz") as arrays:
            C, v = arrays["C"], arrays["v"]
        witness = json.loads((ROOT / "witness.json").read_text(encoding="ascii"))
        return C, v, width(0.005), np.asarray(witness["pair_normalized"])
    problem = Problem(field_spec(), 2.0, Design())
    result = problem.solve(starts=50)[0]
    z = np.array([[result[f"c{i}_{j+1}"] for j in range(4)] +
                  [result[f"tau{i}_us"]] for i in range(2)]) * 10
    return np.array(problem.C), problem.v, problem.q, z


def initialize(C, v, q, z):
    # Center the two log-gain endpoints around zero during the search.
    # The output origin restores their common shift relative to the raw data.
    M = np.array([evaluate(C[i], z[i]) + (1-2*i)*q*v/2 for i in range(2)])
    u = M[1] - M[0]
    u /= np.linalg.norm(u)
    P = np.eye(20) - np.outer(u, u)
    D = np.array([C[i].reshape(-1, 20) + (1-2*i)*q*v/2 - M[i]
                  for i in range(2)])
    # Weight the log-gain span to represent another varying direction.
    design = np.vstack((D[0]@P, D[1]@P, q*v@P*65))
    _, singular, rows = np.linalg.svd(design, full_matrices=False)
    V = rows[:RANK].copy()
    V *= (np.sign(V[:, 0])*np.array([1., 1., -1.]))[:, None]
    return M, D, u, V, singular


def initial_grid(C, v, q, z, M):
    points = -np.cos(np.arange(5)*np.pi/4)
    output = []
    for i in range(2):
        axes = [bern(np.unique(np.r_[points, z[i, j]]), 4) for j in range(5)]
        a = transform(C[i], axes)
        a = a.reshape((-1, 20)) + q*(1-2*i)*v/2 - M[i]
        output.append(np.r_[a, a-(1-2*i)*q*v])
    return output


def evaluate_loss(y, W, A, i):
    variance = 2*(A**2).sum() + 4*((W@A)**2).sum(1)
    return (y-np.sum((W@A)*W, axis=1))*(1-2*i) + variance*K[i]


def optimize(grid, u, V):
    # Each fixed-control loss is convex in A. Minimize the sum of per-side
    # upper slacks on the finite training grid by tangent-plane cuts.
    n = len(V)
    ind, jnd = np.triu_indices(n)
    k = len(ind)
    B = np.zeros((k, n, n))
    B[np.arange(k), ind, jnd] = B[np.arange(k), jnd, ind] = 1
    B *= .001
    w = [a@V.T for a in grid]
    y = [a@u for a in grid]
    bnd = np.r_[np.zeros(k), np.ones(2)]
    active = []
    A = np.zeros((n, n))
    sol = np.zeros(k+2)
    for it in range(300):
        worst = 0.0
        for i in range(2):
            sign = 1-2*i
            loss = evaluate_loss(y[i], w[i], A, i)
            j = np.argmax(loss)
            worst = max(worst, loss[j]-sol[k+i])
            if loss[j] > sol[k+i] + 1.e-9 or not it:
                r = w[i][j]
                H = -sign*np.outer(r, r) + K[i]*(4*A + 8*np.outer(r, r@A))
                grad = np.einsum("kij,ij->k", B, H)
                active.append(np.r_[grad, -np.eye(2)[i], loss[j]-sol[:k]@grad])
        if worst < 2.e-8:
            break
        c = np.asarray(active)
        result = linprog(bnd, A_ub=c[:, :-1], b_ub=-c[:, -1],
                         bounds=[(-3, 3)]*k + [(0, None)]*2, method="highs",
                         options={"primal_feasibility_tolerance": 1.e-10,
                                  "dual_feasibility_tolerance": 1.e-10})
        if not result.success:
            raise RuntimeError(result)
        sol = result.x
        A = np.einsum("k,kij->ij", sol[:k], B)
    return A, it, sol[-2:]


def tensor_weights(n):
    x = comb(n, np.arange(n+1), exact=False)
    return np.prod(np.meshgrid(*([x]*5), indexing="ij"), axis=0).ravel()


W4, W8 = tensor_weights(4), tensor_weights(8)
INDEX = np.ravel_multi_index(np.unravel_index(np.arange(W4.size), INPUT_SHAPE),
                            OUTPUT_SHAPE).astype(np.int32)


def product(Z, H):
    out = np.zeros(W8.size)
    T = Z@H
    for j in range(0, Z.shape[0], 150):
        s = slice(j, j+150)
        val = (T[s]@Z.T)*W4[None, :]*W4[s, None]
        ind = INDEX[s, None] + INDEX[None, :]
        out += np.bincount(ind.ravel(), val.ravel(), minlength=out.size)
    return (out/W8).reshape(OUTPUT_SHAPE)


def loss_controls(A, i, D, u, V, q, v):
    # The gain parameter used here runs from the selected endpoint toward
    # the opposite endpoint. The final verifier uses ascending gain order.
    n = len(A)
    sign = 1-2*i
    X = np.c_[D[i]@V.T, D[i]@u, np.ones(len(D[i]))]
    g = np.r_[-sign*q*(v@V.T), -sign*q*(v@u), 0.]
    H = np.zeros((n+2, n+2))
    H[:n, :n] = -sign*A + K[i]*4*(A@A)
    H[n, n+1] = H[n+1, n] = sign*.5
    H[-1, -1] = 2*K[i]*np.sum(A**2)
    low = product(X, H)
    gain = product(X, np.outer(H@g, np.eye(n+2)[-1]))
    return np.stack([low, low+gain, low+2*gain+g@H@g], axis=5)


def split_matrix(n):
    S = np.zeros((n+1, n+1))
    for j in range(n+1):
        S[j, :j+1] = comb(j, np.arange(j+1))/(2**j)
    return np.r_[S, S[::-1, ::-1]]


SPLITTER = {k:split_matrix(k) for k in (8, 2)}


def split(c, a):
    Z = np.moveaxis(c, a, 0)
    n = Z.shape[0]-1
    out = (SPLITTER[n]@Z.reshape(n+1, -1)).reshape((-1,)+Z.shape[1:])
    return [np.ascontiguousarray(np.moveaxis(y, 0, a))
            for y in np.split(out, 2)]


def suggest_violation(c, tol=3.e-6):
    # Floating-point upper estimates only, used to locate the next cut.
    heap = [(-c.max(), 0, np.zeros(6), np.ones(6), c)]
    val = -np.inf
    for it in range(1000):
        z0, _, lo, hi, y = heapq.heappop(heap)
        j = np.array(np.unravel_index(y.argmax(), y.shape))
        dims = np.array(y.shape)-1
        p = j/dims
        if -z0 <= val+tol:
            break
        idx = tuple(np.where(p >= .5, dims, 0))
        val = max(val, y[idx])
        if -z0 <= val+tol:
            break
        reg = []
        for k in np.where((j>0) & (j<dims))[0]:
            J, L = j.copy(), j.copy()
            J[k] += 1
            L[k] -= 1
            reg.append((2*y[tuple(j)]-y[tuple(J)]-y[tuple(L)], k))
        if not reg:
            break
        axis = max(reg)[1]
        for l, new in enumerate(split(y, axis)):
            low, high = lo.copy(), hi.copy()
            if l == 0:
                high[axis] = (lo[axis]+hi[axis])/2
            else:
                low[axis] = (lo[axis]+hi[axis])/2
            heapq.heappush(heap, (-new.max(), 2*it+l+1, low, high, new))
        if it % 20 == 0:
            heap = [r for r in heap if r[0] < -val]
            heapq.heapify(heap)
            if not heap:
                z0 = -val
                break
    return -z0, lo+(hi-lo)*p


def local_search(x0, A, i, C, M, v, q, u, V):
    sign = 1-2*i
    def f(x):
        y, J = evaluate(C[i], x[:-1]*2-1, True)
        y += sign*q*v*(.5-x[-1])-M[i]
        w = y@V.T
        H = -sign*A+4*K[i]*(A@A)
        value = sign*(y@u)+w@H@w+2*K[i]*np.sum(A**2)
        gradient = (sign*u+2*w@H@V)@np.c_[2*J, -sign*q*v]
        return -value, -gradient
    result = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(0, 1)]*6,
                      options=dict(gtol=1.e-12, ftol=1.e-14))
    return result.x, -result.fun


def search(frozen=False):
    C, v, q, z = make_model(frozen)
    M, D, u, V, singular = initialize(C, v, q, z)
    grid = initial_grid(C, v, q, z, M)
    history = []
    for turn in range(30):
        A, iterations, slacks = optimize(grid, u, V)
        step = dict(turn=turn, grid_sizes=list(map(len, grid)),
                    lp_iterations=iterations, training_slacks=slacks.tolist(),
                    A=A.tolist(), estimated_bounds=[], added=[])
        for i in range(2):
            tensor = loss_controls(A, i, D, u, V, q, v)
            bound, x0 = suggest_violation(tensor)
            step["estimated_bounds"].append(bound)
            if bound < 1.e-5:
                continue
            x, value = local_search(x0, A, i, C, M, v, q, u, V)
            m = evaluate(C[i], x[:-1]*2-1) + (1-2*i)*q*v*(.5-x[-1]) - M[i]
            grid[i] = np.vstack((grid[i], m))
            step["added"].append(dict(side=i, candidate=x.tolist(), loss=value))
        history.append(step)
        if not step["added"]:
            break
    candidate = dict(
        origin=(M[0]+.5*np.log1p(-.005**2)*v).tolist(),
        seed_rows=np.vstack([u, V]).tolist(), A=A.tolist(),
        reference_separation="2.49695", epsilon="0.00001",
        k=["3/2", "3/5"], pair_normalized=z.clip(-1., 1.).tolist(),
        model_sha256=sha256(np.array(np.r_[C.ravel(), v], dtype="<f8").tobytes()).hexdigest())
    target = json.loads((ROOT / "witness.json").read_text(encoding="ascii"))
    return dict(search_mode="frozen_pair" if frozen else "full_forward",
                leading_singular_values=singular[:6].tolist(),
                candidate_matches_published_witness=(target == candidate),
                max_A_change_from_published=float(np.max(abs(A-np.asarray(target["A"])))),
                candidate=candidate, history=history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-pair", action="store_true",
                        help="Use the frozen polynomial and stored pair to skip fitting.")
    args = parser.parse_args()
    print(json.dumps(search(args.frozen_pair), indent=2, allow_nan=False))

