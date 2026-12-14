"""Evaluate the published quadratic test on whitened log observations.

Call score(x) or reject(x, delta0=0.0), where x has final dimension 20.
The optional example uses only the fixed witness and the frozen polynomial.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "witness.json").read_text(encoding="ascii"))
ORIGIN = np.asarray(DATA["origin"])
A = np.asarray(DATA["A"])
Z_UPPER = 1.64485362695148
EPSILON = float(DATA["epsilon"])


def projection_rows():
    rows = []
    for row in np.asarray(DATA["seed_rows"]):
        v = row.copy()
        for q in rows:
            v -= (q @ v) * q
        rows.append(v / np.linalg.norm(v))
    return np.asarray(rows)


ROWS = projection_rows()


def projected(x):
    x = np.asarray(x, dtype=float)
    if x.shape[-1:] != (20,) or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite whitened observations with final dimension 20.")
    return (x - ORIGIN) @ ROWS.T


def score(x):
    y = projected(x)
    w = y[..., 1:]
    return y[..., 0] - np.sum(w*(w@A), axis=-1) + np.trace(A)


def threshold(delta0=0.0):
    if not 0 <= delta0 <= 0.006:
        raise ValueError("The reported threshold proof covers delta0 in [0, 0.006].")
    return Z_UPPER + EPSILON + delta0


def reject(x, delta0=0.0):
    return score(x) > threshold(delta0)


def illustration():
    with np.load(ROOT / "model.npz", allow_pickle=False) as f:
        C, v = f["C"], f["v"]
    output = []
    for side, point in enumerate(DATA["pair_normalized"]):
        a = C[side]
        for t in (1 + np.asarray(point)) / 2:
            for _ in range(4):
                a = (1-t)*a[:-1] + t*a[1:]
            a = a[0]
        mean = a + np.log1p(0.005*(1-2*side))*v
        output.append(dict(side=side, projected_mean=projected(mean).tolist(),
                           score_at_mean=float(score(mean)),
                           expected_score=float(score(mean)-np.trace(A)),
                           rejection_at_mean=bool(reject(mean))))
    return dict(projection_orthogonality_error=float(np.max(abs(ROWS@ROWS.T-np.eye(4)))),
                threshold=threshold(), examples=output)


if __name__ == "__main__":
    print(json.dumps(illustration(), indent=2))

