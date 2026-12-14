"""Power bounds for known noise scale and independent mean-error balls.

Place beside certificate.py and run python -B scale_theorem.py. This rechecks
the frozen polynomial and its feasible pair, then uses exact rational arithmetic.
No files are written. See SCALE.md for the derivation and scope.
"""
from fractions import Fraction as F
import json

from certificate import D, EPS, K, V_MAX, certify, gaussian_bounds, require

S_MAX, R_MAX = F("1.005"), F(".006")
LOWER_D, UPPER_D = D - 2*EPS, F("2.496950315")
Z_LO, Z_HI = F("1.64485362695147"), F("1.64485362695148")
Q_LO, Q_HI = F(".84162123357291"), F(".84162123357292")


def phi(x):
    return gaussian_bounds(x, cdf=False)


def directed(x, up=False, places=12):
    """Format a nonnegative rational outwards to a fixed number of places."""
    y = x*10**places
    n = y.__ceil__() if up else y.__floor__()
    a, b = divmod(n, 10**places)
    return f"{a}.{b:0{places}d}"


def verify():
    proof = certify(False)
    require(F(proof["pair"]["distance_upper"]) < UPPER_D and
            F(proof["pair"]["distance_lower"]) > 2*R_MAX,
            "Cannot move the stated pair inward by these radii.")
    require(LOWER_D == F("2.49693") and K == (F("1.5"), F(".6")) and
            V_MAX == F(".012"), "Unexpected witness constants.")
    for lo, hi, p in [(Z_LO, Z_HI, F(".95")), (Q_LO, Q_HI, F(".8"))]:
        require(gaussian_bounds(lo)[1] < p < gaussian_bounds(hi)[0],
                "Quantile bracket failed.")

    # r = mean-error radius, s = known noise SD multiplier.
    # At the polynomial means, a = z+r/s, c = (LOWER_D-r)/s-z.
    # Both arguments a+k0*nu/s, c+k1*nu/s stay positive.
    require(Z_HI + R_MAX + K[0]*V_MAX < F("1.669"), "Null argument.")
    require((LOWER_D - 2*R_MAX)/S_MAX - Z_HI > F(".827") and
            LOWER_D - Z_LO + K[1]*V_MAX < F(".860"), "Alternative argument.")
    remainder = S_MAX**2 * phi(F(1))[1]/2
    derivatives = [k*phi(x)[0]/S_MAX for k, x in
                   zip(K, [F("1.669"), F(".860")])]
    require(remainder < F(".123") < F(".147") < derivatives[0] and
            F(".164") < derivatives[1], "Variance monotonicity.")
    require((UPPER_D-LOWER_D)*phi(F(".827"))[1] < F(".00000576"),
            "Uniform probability gap.")

    # Critical values at the two axes of the trade-off.
    s_lo, s_hi = LOWER_D/(Z_HI+Q_HI), UPPER_D/(Z_LO+Q_LO)
    r_lo, r_hi = (LOWER_D-Z_HI-Q_HI)/2, (UPPER_D-Z_LO-Q_LO)/2
    require(F("1.00420480") < s_lo < s_hi < F("1.00421298") and
            F(".00522756") < r_lo < r_hi < F(".00523773"),
            "Critical brackets.")
    cases = []
    for ss, rr, side, limit in [
        ("1.00420", "0", "lower", ".80000333"),
        ("1.00422", "0", "upper", ".79999513"),
        ("1.005", "0", "upper", ".79945442"),
        ("1", ".00522", "lower", ".80000423"),
        ("1", ".00524", "upper", ".79999873"),
    ]:
        s, r = F(ss), F(rr)
        require(1 <= s <= S_MAX and 0 <= r <= R_MAX, "Outside rectangle.")
        lo = gaussian_bounds((LOWER_D-2*r)/s-Z_HI)[0]
        hi = gaussian_bounds((UPPER_D-2*r)/s-Z_LO)[1]
        require(lo > F(limit) if side == "lower" else hi < F(limit),
                f"Endpoint check failed for s={ss}, radius={rr}.")
        cases.append(dict(sd_multiplier=ss, radius=rr,
                          lower=directed(lo), upper=directed(hi, up=True)))
    return dict(model_sha256=proof["model_sha256"], alpha="0.05",
                sd_multiplier_range=["1", "1.005"], radius_range=["0", "0.006"],
                noise="known isotropic Gaussian in original whitened coordinates",
                means="full Euclidean balls about each frozen polynomial mean",
                uniform_power_gap_upper="0.00000576",
                critical_multiplier_at_zero_radius=[directed(s_lo), directed(s_hi, True)],
                critical_radius_at_unit_multiplier=[directed(r_lo), directed(r_hi, True)],
                cases=cases)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
