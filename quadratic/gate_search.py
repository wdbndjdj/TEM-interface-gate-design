"""Reproduce the exploratory search for three gate-selection rules.

Run python -B gate_search.py in quadratic/. The JSON on stdout includes
candidates and a comparison with gate_rules.json. It never changes the
frozen rules. As for search.py, use one BLAS and OpenMP thread for replay.
Only gate_subset.py certifies the fixed results.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import search as sc


HERE = Path(__file__).resolve().parent
PLANS = [
    ('keep_1_5', (2, 3, 4, 9, 18), '2.48865'),
    ('keep_1_2', (3, 4, 5, 9, 18), '2.48725'),
    ('keep_2_3_5', (1, 4, 9, 18), '2.48761'),
]


def design(C0, v0, q, initial, omitted, target):
    # Setting omitted outputs to zero leaves all retained outputs unchanged.
    ix = np.array(omitted)-1
    C, v = C0.copy(), v0.copy()
    C[..., ix], v[ix] = 0., 0.

    def residual(t):
        return sc.evaluate(C[1], t[5:])-sc.evaluate(C[0], t[:5])-q*v

    def jacobian(t):
        return np.column_stack((-sc.evaluate(C[0], t[:5], True)[1],
                                sc.evaluate(C[1], t[5:], True)[1]))

    sol = least_squares(residual, initial.ravel(), jac=jacobian,
                        bounds=(-1, 1), gtol=1.e-12, ftol=1.e-12)
    z = sol.x.reshape(2, 5)
    M, D, u, V, _ = sc.initialize(C, v, q, z)
    if 1 in omitted:
        # Gate 1 is used to orient the singular vectors in initialize().
        # Use gate 2 here and mix in a fourth direction to limit variance.
        P = np.eye(20)-np.outer(u, u)
        S = np.vstack((D[0]@P, D[1]@P, q*v@P*65))
        U = np.linalg.svd(S, full_matrices=False)[2][:4].copy()
        U[:, ix] = 0.
        U *= np.sign(U[:, 1])[:, None]
        V = U[:3].copy()
        V[2] = (U[2]+.8*U[3])/np.sqrt(1.64)
    V[:, ix] = 0.
    grid = sc.initial_grid(C, v, q, z, M)
    history = []
    for turn in range(16):
        A, it, slacks = sc.optimize(grid, u, V)
        bounds = []
        for i in range(2):
            tensor = sc.loss_controls(A, i, D, u, V, q, v)
            bound, x0 = sc.suggest_violation(tensor)
            bounds.append(float(bound))
            if bound < 1.e-5:
                continue
            x, _ = sc.local_search(x0, A, i, C, M, v, q, u, V)
            m = sc.evaluate(C[i], x[:-1]*2-1)+(1-2*i)*q*v*(.5-x[-1])-M[i]
            grid[i] = np.vstack((grid[i], m))
        history.append(dict(turn=turn, lp_iterations=it,
                            training_slacks=slacks.tolist(), estimated_bounds=bounds))
        if max(bounds) < 1.e-5:
            break
    witness = dict(
        omitted=list(omitted), reference_separation=target,
        pair_normalized=z.clip(-1., 1.).tolist(),
        origin=(M[0]+.5*np.log1p(-.005**2)*v).tolist(),
        seed_rows=np.vstack([u, V]).tolist(), A=A.tolist(),
    )
    return witness, history


def reconstruct():
    C, v, q, z = sc.make_model(True)
    model_id = sha256(np.r_[C.ravel(), v].astype('<f8').tobytes()).hexdigest()
    rules, history = {}, {}
    for name, omitted, target in PLANS:
        rules[name], history[name] = design(C, v, q, z, omitted, target)
    candidate = dict(model_sha256=model_id, epsilon='0.00001', k=['3/2', '3/5'],
                     rules=rules)
    frozen = json.loads((HERE/'gate_rules.json').read_text(encoding='ascii'))
    return dict(candidate_matches_frozen_rules=(candidate == frozen),
                candidate=candidate, history=history)


if __name__ == '__main__':
    print(json.dumps(reconstruct(), indent=2, allow_nan=False))
