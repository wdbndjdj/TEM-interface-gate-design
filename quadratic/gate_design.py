"""Two gate comparisons in the frozen 2 m Gaussian experiment.

Run python -B gate_design.py in quadratic/. No fitting or simulation.
The first calculation allows all nuisances. The second fixes the four
conductivities at baseline but allows the full timing and gain ranges.
Input numbers in the polynomial are binary64 values interpreted exactly.
All numerical enclosures are rational, including those for log and Phi.
"""
from fractions import Fraction as F
from math import isqrt
import json

from linear_bounds import (
    H, L, Q, V, X, check, decimal_down, decimal_up, digest, evaluate,
    normal,
)

Z_LO, Z_HI = F('1.64485362695147'), F('1.64485362695148')
check(normal(Z_LO)[1] < F('.95') < normal(Z_HI)[0])
GAIN_GAP = (H[0]-L[1], H[1]-L[0])  # log(1.005) minus log(0.995)


def square_intervals(pair, gap=GAIN_GAP):
    """Per-gate squared separation with an enclosed log-gain difference.

    Inputs are two rows, each c1,...,c4,tau normalized to [-1,1].
    The log gain difference is null minus alternative. A rectangular
    enclosure is conservative because the true gap is shared by all gates.
    """
    check(len(pair) == 2 and gap[0] <= gap[1])
    m0, m1 = [evaluate(i, [F(t) for t in row]) for i, row in enumerate(pair)]
    out = []
    for a, b, v in zip(m0, m1, V):
        lo, hi = sorted(b-a-q*F(int(v), Q) for q in gap)
        lower = 0 if lo <= 0 <= hi else min(lo**2, hi**2)
        out.append((F(lower), max(lo**2, hi**2)))
    check(len(out) == 20)
    return out


def norm_bounds(squares, places=12):
    """Outward decimal bounds on a distance, returned as strings."""
    check(len(squares) > 0 and all(0 <= a <= b for a, b in squares))
    scale = 10**places
    def root(q):
        return isqrt(q.numerator*scale**2//q.denominator)
    l, h = map(sum, zip(*squares))
    a, b = F(root(l), scale), F(root(h)+1, scale)
    check(0 <= a and a*a <= l <= h < b*b)
    return [decimal_down(a, places), decimal_up(b, places)]


def power_ceiling(distance_upper):
    """Upper endpoint of a simple Gaussian pair power bound."""
    x = F(distance_upper)-Z_LO
    check(0 < x <= 2)
    return decimal_up(normal(x)[1])


def first_six():
    zero_pair = [[0]*5]*2
    nom = square_intervals(zero_pair, (F(0), F(0)))
    check(all(a == b for a, b in nom))
    share = 100*sum(a for a, _ in nom[:6])/sum(a for a, _ in nom)
    check(F('.00111325') < share < F('.00111326'))

    z = [['.941', '-1', '1', '-.143', '-1'], ['1', '1', '.72', '-1', '1']]
    sq = square_intervals(z)
    d = norm_bounds(sq[6:])
    check(F(d[1]) < F('2.143141'))
    cap = power_ceiling(d[1])
    check(F(cap) < F('.69086'))
    return dict(
        nominal_distance_1_to_20=norm_bounds(nom),
        nominal_distance_7_to_20=norm_bounds(nom[6:]),
        nominal_squared_share_percent_1_to_6=[decimal_down(share), decimal_up(share)],
        pair_normalized=z, pair_gain=['.005', '-.005'],
        pair_distance_1_to_20=norm_bounds(sq),
        pair_distance_1_to_6=norm_bounds(sq[:6]),
        pair_distance_7_to_20=d,
        all_test_power_upper_7_to_20=cap,
    )


def known_conductivity():
    """S = X15 + ... + X18, with gates numbered from one.

    For a zero conductivity change the Bernstein argument is 1/2.
    Contract each of the four axes with (1,4,6,4,1)/16, leaving five
    timing coefficients. Their convex hull covers all allowed timings.
    """
    gain = F(sum(int(v) for v in V[14:18]), Q)
    check(gain > 0)
    controls = []
    for i in (0, 1):
        array = X[i].reshape((5,)*5+(20,))[..., 14:18].sum(axis=-1)
        for _ in range(4):
            a, b, c, d, e = array
            array = a + 4*b + 6*c + 4*d + e
        check(array.shape == (5,))
        extreme = H[1] if i == 0 else L[0]
        controls.append([F(int(t), Q*16**4) + gain*extreme for t in array])

    null, alt = F('2.419'), F('9.084')
    check(max(controls[0]) < null and min(controls[1]) > alt)
    threshold = F('5.71')
    # Independent unit variance coordinates give standard deviation 2.
    size = 1-normal((threshold-null)/2)[0]
    power = normal((alt-threshold)/2)[0]
    check(size < F('.05') and power > F('.954'))
    return dict(
        gates=[15, 16, 17, 18], threshold='5.71', standard_deviation=2,
        timing_controls_null_upper=[decimal_up(t) for t in controls[0]],
        timing_controls_alt_lower=[decimal_down(t) for t in controls[1]],
        null_mean_upper='2.419', alt_mean_lower='9.084',
        size_upper=decimal_up(size), power_lower=decimal_down(power),
    )


if __name__ == '__main__':
    print(json.dumps(dict(
        model_sha256=digest, rise_m=2, alpha='0.05',
        early_gates=first_six(),
        fixed_conductivities=known_conductivity(),
    ), indent=2))
