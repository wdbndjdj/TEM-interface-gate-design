"""Verify a quadratic TEM test on the entire declared Bernstein model.

Requires Python 3 and NumPy. The optional --from-source mode imports the
original decision.py and forward.py to rebuild the numerical coefficients.
The default input is a frozen copy of the exact numerical polynomial under test.
See PROOF.md for the statistic, model and all probability inequalities.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
from hashlib import sha256
from math import comb, factorial
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
if (ROOT.parent / "code" / "decision.py").is_file():
    sys.path.insert(0, str(ROOT.parent / "code"))
SCALE = 1 << 27
EPS = F(1, 100000)
D = F("2.49695")
K = (F(3, 2), F(3, 5))
V_MAX = F(12, 1000)
ND = 5
N = 4
SHAPE = (N+1,) * ND
OUT_SHAPE = (2*N+1,) * ND
BLOCK = 160


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def low(x):
    return np.nextafter(x, -np.inf)


def high(x):
    return np.nextafter(x, np.inf)


class I:
    """Closed binary64 interval, with NumPy broadcasting.

    Each floating point operation is immediately rounded outwards by one
    representable step. All operations are elementwise and use no BLAS.
    """

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = self.lo if hi is None else np.asarray(hi, dtype=np.float64)

    def __getitem__(self, index):
        return I(self.lo[index], self.hi[index])

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __add__(self, b):
        b = interval(b)
        return I(low(self.lo + b.lo), high(self.hi + b.hi))

    def __sub__(self, b):
        return self + (-interval(b))

    def __mul__(self, b):
        b = interval(b)
        return I(-upper_product(-self, b), upper_product(self, b))

    def __truediv__(self, b):
        b = interval(b)
        require(np.all(b.lo > 0), "A denominator includes zero.")
        return self * I(low(1.0 / b.hi), high(1.0 / b.lo))

    def sqrt(self):
        require(np.all(self.lo > 0), "A norm includes zero.")
        return I(low(np.sqrt(self.lo)), high(np.sqrt(self.hi)))


def interval(x):
    if isinstance(x, I):
        return x
    if isinstance(x, F):
        a = float(x)
        return I(low(a), high(a))
    return I(x)


def upper_product(a, b):
    a, b = interval(a), interval(b)
    x = np.maximum(a.lo * b.lo, a.lo * b.hi)
    y = np.maximum(a.hi * b.lo, a.hi * b.hi)
    return high(np.maximum(x, y))


def stack(sequence):
    a = list(sequence)
    return I(np.stack([x.lo for x in a], axis=-1),
             np.stack([x.hi for x in a], axis=-1))


def dot(a, b):
    """Interval dot product along the final axis."""
    c = interval(a) * interval(b)
    r = c[..., 0]
    for j in range(1, c.lo.shape[-1]):
        r = r + c[..., j]
    return r


def orthogonal_rows(seed):
    rows = []
    for vector in seed:
        a = I(vector)
        for row in rows:
            a = a - dot(a, row) * row
        rows.append(a / dot(a, a).sqrt())
    return rows


def log_gain_endpoint(sign):
    """Rational enclosure of log(1 +/- 1/200) through order 14."""
    x = F(sign, 200)
    y = sum((-1)**(j-1)*x**j/j for j in range(1, 15))
    error = abs(x)**15 / (15 * (1 - abs(x)))
    return I(low(float(y-error)), high(float(y+error)))


def read_inputs(from_source=False):
    witness = json.loads((ROOT / "witness.json").read_text(encoding="ascii"))
    require(F(witness["reference_separation"]) == D and F(witness["epsilon"]) == EPS,
            "Witness constants differ.")
    require(tuple(map(F, witness["k"])) == K, "Incorrect variance multipliers.")
    if from_source:
        from decision import Problem, field_spec, Design
        problem = Problem(field_spec(), 2.0, Design())
        C, v = np.asarray(problem.C), problem.v
    else:
        with np.load(ROOT / "model.npz", allow_pickle=False) as data:
            C, v = data["C"], data["v"]
    digest = sha256(np.array(np.r_[C.ravel(), v], dtype="<f8").tobytes()).hexdigest()
    if not from_source:
        require(digest == witness["model_sha256"], "Unexpected frozen input.")
    require(C.shape == (2,) + SHAPE + (20,) and v.shape == (20,),
            "Invalid model dimensions.")
    require(np.all(np.isfinite(C)) and np.all(np.isfinite(v)), "Nonfinite inputs.")
    origin = np.asarray(witness["origin"], dtype=float)
    A = np.asarray(witness["A"], dtype=float)
    seed = np.asarray(witness["seed_rows"], dtype=float)
    require(seed.shape == (4, 20) and A.shape == (3, 3) and np.array_equal(A, A.T)
            and origin.shape == (20,), "Invalid witness dimensions or symmetry.")
    return C, v, origin, A, seed, digest, digest == witness["model_sha256"]


def prepare(C, v, origin, A, rows, side):
    """Enclose each projected control and both variance and bilinear terms."""
    sign = 1 - 2 * side
    k = K[side]
    frob2 = dot(I(A.ravel()), I(A.ravel()))
    constant = interval(-sign * side * D) + frob2 * (2*k)
    H = [I(A[j]) * (-sign) + dot(I(A), I(A[j])) * (4*k)
         for j in range(3)]
    endpoints = []
    variance_upper = 0.0
    for gain_sign in (-1, 1):
        y = I(C.reshape(-1, 20)) - I(origin) + log_gain_endpoint(gain_sign)*I(v)
        p = stack(dot(y, row) for row in rows)
        w = p[:, 1:]
        aw = stack(dot(w, I(a)) for a in A)
        nu = frob2 * 2.0 + dot(aw, aw) * 4.0
        variance_upper = max(variance_upper, float(np.max(nu.hi)))
        hw = stack(dot(w, row) for row in H)
        endpoints.append((p[:, 0] * (sign * 0.5), w, hw))
    require(F.from_float(variance_upper) <= V_MAX, "The variance exceeds 0.012.")
    return endpoints, constant, variance_upper


def binomial_tensor(n):
    values = np.asarray([comb(n, i) for i in range(n+1)], dtype=np.int64)
    return np.prod(np.meshgrid(*([values]*ND), indexing="ij"),
                   axis=0, dtype=np.int64).ravel()


B4 = binomial_tensor(N)
B8 = binomial_tensor(2*N)
IND = np.ravel_multi_index(np.unravel_index(np.arange(B4.size), SHAPE),
                           OUT_SHAPE)
INT64_MAX = int(np.iinfo(np.int64).max)
# Vandermonde's identity bounds every partial integer sum, in any order.
require(32 * SCALE * int(B8.max()) < INT64_MAX, "Insufficient integer range.")


def product_controls(p, p2, constant):
    """Compute upper controls for one gain level using exact integer sums.

    Each bilinear upper bound b is quantized upward to ceil(2^27 b).
    A sum index h gets positive integer weights totalling B8[h], with
    B8[h] <= 70^5. Guard each term before multiplying or summing.
    """
    r, w, _ = p
    r2, _, hw2 = p2
    sums = np.zeros(len(B8), dtype=np.int64)
    for start in range(0, len(IND), BLOCK):
        part = slice(start, start+BLOCK)
        bound = high(r.hi[part, None] + r2.hi[None, :])
        bound = high(bound + constant.hi)
        for j in range(3):
            term = upper_product(w[part, None, j], hw2[None, :, j])
            bound = high(bound + term)
        require(np.max(np.abs(bound)) < 32.0, "Bilinear bound outside safe range.")
        integers = np.ceil(bound * SCALE).astype(np.int64)
        weights = B4[part, None] * B4[None, :]
        index = IND[part, None] + IND[None, :]
        np.add.at(sums, index.ravel(), (weights * integers).ravel())
    return (-np.floor_divide(-sums, B8)).reshape(OUT_SHAPE)


def split_matrices(n):
    """Midpoint subdivision, common exact denominator 2**n."""
    a = np.zeros((n+1, n+1), dtype=np.int64)
    for j in range(n+1):
        for t in range(j+1):
            a[j, t] = comb(j, t) * (1 << (n-j))
    return np.vstack((a, a[::-1, ::-1]))


MATRICES = {n: split_matrices(n) for n in (2, 2*N)}
require((1 << (2*N)) * 32 * SCALE < INT64_MAX, "Unsafe subdivision range.")


def split(array, axis):
    values = np.moveaxis(array, axis, 0)
    n = values.shape[0] - 1
    sub = MATRICES[n] @ values.reshape(n+1, -1)
    sub = -np.floor_divide(-sub, 1 << n)
    a, b = np.split(sub.reshape((-1,) + values.shape[1:]), 2, axis=0)
    return np.moveaxis(a, 0, axis), np.moveaxis(b, 0, axis)


def partition(array):
    """Cover the whole parameter domain by a finite binary tree.

    Choosing a split direction is only a heuristic. Every certified leaf is
    checked independently and no child is discarded.
    """
    todo = [("", array)]
    leaves = []
    internal = []
    limit = EPS.numerator * SCALE // EPS.denominator
    while todo:
        path, controls = todo.pop()
        maximum = int(controls.max())
        if maximum <= limit:
            leaves.append((path, maximum))
            continue
        idx = list(np.unravel_index(np.argmax(controls), controls.shape))
        candidates = []
        for a, j in enumerate(idx):
            if 0 < j < controls.shape[a]-1:
                left, right = idx.copy(), idx.copy()
                left[a] -= 1
                right[a] += 1
                curve = 2*maximum - int(controls[tuple(left)]) - int(controls[tuple(right)])
                candidates.append((curve, a))
        require(candidates and len(internal) < 1000, "Certificate could not be closed.")
        axis = max(candidates)[1]
        internal.append((path, axis))
        left, right = split(controls, axis)
        todo.extend([(path+"1", right), (path+"0", left)])
    require(len(leaves) == len(internal)+1, "Incomplete subdivision tree.")
    max_leaf = max(value for _, value in leaves)
    return dict(root_upper=int(array.max())/SCALE,
                leaf_upper=max_leaf/SCALE, leaf_upper_numerator=max_leaf,
                leaf_upper_denominator=SCALE, leaves=len(leaves),
                deepest_leaf=max(len(path) for path, _ in leaves),
                split_axes_by_path=dict(internal),
                leaf_numerators_by_path=dict(leaves))


def atan_bounds(x):
    """Alternating arctangent series for 0 < x < 1."""
    s = sum((-1)**j * x**(2*j+1)/(2*j+1) for j in range(20))
    return s, s + x**41/41


def gaussian_constants():
    """Bracket 1/sqrt(2 pi) via Machin's identity, using rational arithmetic."""
    lo, hi = F("0.39894228040143267"), F("0.39894228040143269")
    a, b = atan_bounds(F(1, 5))
    c, d = atan_bounds(F(1, 239))
    pi_lo, pi_hi = 16*a - 4*d, 16*b - 4*c
    require(2*pi_hi*lo**2 < 1 < 2*pi_lo*hi**2, "Gaussian prefactor failed.")
    return lo, hi


PREF_LO, PREF_HI = gaussian_constants()


def gaussian_bounds(x, cdf=True):
    """Rational bounds from the alternating tail of the exponential series."""
    require(0 <= x <= 2, "Gaussian argument outside the verified interval.")
    def term(j):
        t = (-x*x/2)**j / factorial(j)
        return t*x/(2*j+1) if cdf else t
    lower = sum(term(j) for j in range(30))
    upper = lower + term(30)
    offset = F(1, 2) if cdf else F(0)
    require(upper >= lower > 0, "Invalid Gaussian series bounds.")
    return offset + lower*PREF_LO, offset + upper*PREF_HI


def pair_upper(C, v):
    """Enclose an explicit feasible Gaussian pair under the same polynomial.

    Univariate de Casteljau contraction is used along each tensor axis.
    Bounds for the full minimax problem use just this one feasible pair.
    """
    witness = json.loads((ROOT / "witness.json").read_text(encoding="ascii"))
    z = np.asarray(witness["pair_normalized"], dtype=np.float64)
    require(z.shape == (2, 5) and np.all(np.abs(z) <= 1), "Infeasible pair.")
    means = []
    for side in (0, 1):
        a = I(C[side])
        for component in z[side]:
            t = (I(component) + 1) * 0.5
            for _ in range(N):
                a = (I(1) - t)*a[:-1] + t*a[1:]
            a = a[0]
        means.append(a + log_gain_endpoint(1 - 2*side)*I(v))
    difference = means[1] - means[0]
    distance = dot(difference, difference).sqrt()
    require(F.from_float(float(distance.hi)) < F("2.496950315"),
            "The fixed pair is outside the published bound.")
    zlo = F("1.64485362695147")
    upper = gaussian_bounds(F("2.496950315") - zlo)[1]
    require(upper < F("0.802919785"), "The upper power bound failed.")
    return dict(distance_lower=float(distance.lo), distance_upper=float(distance.hi),
                power_upper="0.802919785")


def probabilities():
    """Certify the normal quantile, the derivative signs and power lower bounds."""
    zlo, zhi = F("1.64485362695147"), F("1.64485362695148")
    require(gaussian_bounds(zlo)[1] < F(95, 100) < gaussian_bounds(zhi)[0],
            "The quantile is outside its bracket.")
    require(zhi + F(".006") < F("1.651"), "Null argument outside range.")
    require(0 < D-zhi-2*EPS-F(".006") < D-zlo-2*EPS < F(".86"),
            "Alternative argument outside range.")
    eta = gaussian_bounds(F(1), cdf=False)[1] / 2
    deriv = [k*gaussian_bounds(t + k*V_MAX, cdf=False)[0]
             for k, t in zip(K, (F("1.651"), F(".86")))]
    require(eta < F(".121") < F(".148") < deriv[0] and F(".164") < deriv[1],
            "Variance monotonicity failed.")
    output = dict(z_bracket=[str(float(zlo)), str(float(zhi))],
                  cdf_remainder_upper="0.121", derivative_lower=["0.148", "0.164"],
                  false_alarm_upper="0.05")
    for delta, key, reported in [
        (F(0), "polynomial", "0.8029141477"),
        (F(".005"), "conditional_transfer", "0.8001273973"),
    ]:
        lower = gaussian_bounds(D-zhi-2*EPS-2*delta)[0]
        require(lower > F(reported), "Published power lower bound failed.")
        output[key] = dict(radius=str(float(delta)), power_lower=reported,
                           threshold_with_upper_quantile=str(float(zhi+EPS+delta)))
    return output


def certify(from_source=False):
    np.seterr(over="raise", invalid="raise", divide="raise", under="ignore")
    C, v, origin, A, seed, digest, match = read_inputs(from_source)
    rows = orthogonal_rows(seed)
    output = dict(model_sha256=digest, matches_frozen_model=match,
                  model_source="regenerated" if from_source else "frozen",
                  probabilities=probabilities(), pair=pair_upper(C, v), hypotheses=[])
    for i in range(2):
        endpoints, constant, variance = prepare(C[i], v, origin, A, rows, i)
        tensor = np.stack([product_controls(endpoints[a], endpoints[b], constant)
                           for a, b in [(0, 0), (0, 1), (1, 1)]], axis=-1)
        record = partition(tensor)
        record.update(hypothesis=i, variance_upper=variance)
        output["hypotheses"].append(record)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-source", action="store_true",
                        help="Rebuild the coefficients using decision.Problem.")
    args = parser.parse_args()
    print(json.dumps(certify(args.from_source), indent=2, allow_nan=False))

