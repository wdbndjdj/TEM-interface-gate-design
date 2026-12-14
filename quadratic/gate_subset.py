"""Certify attainable power of at least 0.8 for fixed TEM gate subsets.

The frozen 2 m model is unchanged. Each design observes a fixed subset
of its 20 coordinates at the original independent unit noise variances.
Two explicit pairs exclude designs. Three quadratic rules suffice for all
remaining designs. Verification never calls the exploratory optimizers.
"""
from fractions import Fraction as F
from itertools import combinations
import json

import numpy as np

import certificate as cert
from gate_design import (Z_LO, Z_HI, check, decimal_down, decimal_up,
                         digest, norm_bounds, power_ceiling, square_intervals)
from gate_statistic import ALL, RULES, THRESHOLD, score, select


MANDATORY = frozenset((6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20))
FORBIDDEN = ((1, 2), (1, 3), (1, 5), (2, 5))
TARGET = F('0.8')
FIRST = [['1', '-1', '1', '-.145', '-.539'], ['.861', '1', '.780', '-1', '-1']]
SECOND = [['1', '-1', '1', '-.144', '-.620'], ['.868', '1', '.778', '-1', '-1']]


def exclusions():
    """Every set missing a mandatory gate or a forbidden pair fails."""
    sq = [square_intervals(pair) for pair in (FIRST, SECOND)]
    records = []
    for omitted in [(j,) for j in sorted(MANDATORY)]+list(FORBIDDEN):
        index = int(omitted == (1, 3))
        keep = [t for j, t in enumerate(sq[index], 1) if j not in omitted]
        lo, hi = norm_bounds(keep)
        power = power_ceiling(hi)
        check(F(hi) < F('2.485388') and F(power) < F('.799696') < TARGET)
        records.append(dict(missing=omitted, pair=index+1, distance=[lo, hi],
                            all_test_power_upper=power))
    return dict(pairs_normalized=[FIRST, SECOND], pair_gain=['.005', '-.005'],
                excluded_by=records)


def feasible(name, row, C, v):
    """Apply the full-domain certificate to a rule with zero omitted weights."""
    omitted = row['omitted']
    gates = sorted(ALL.difference(omitted))
    check(sorted(ALL.difference(gates)) == omitted and MANDATORY <= set(gates))
    check(name == 'keep_'+'_'.join(map(str, sorted(set(gates)-MANDATORY))))
    D = F(row['reference_separation'])
    origin = np.asarray(row['origin'], dtype=float)
    A = np.asarray(row['A'], dtype=float)
    seed = np.asarray(row['seed_rows'], dtype=float)
    check(origin.shape == (20,) and A.shape == (3, 3) and seed.shape == (4, 20))
    check(all(np.isfinite(a).all() for a in (origin, A, seed)))
    check(np.array_equal(A, A.T) and np.all(seed[:, np.array(omitted)-1] == 0))
    # Exact Gram-Schmidt preserves the zero columns. No missing data are used.
    rows = cert.orthogonal_rows(seed)
    hypotheses = []
    for i in (0, 1):
        endpoints, constant, variance = cert.prepare(C[i], v, origin, A, rows, i)
        # The signed loss is (-1)^i (r - i D - w' A w) + k_i nu.
        # Only the alternative constant changes, by D - cert.D.
        if i == 1:
            constant = constant+cert.interval(D-cert.D)
        tensor = np.stack([cert.product_controls(endpoints[a], endpoints[b], constant)
                           for a, b in [(0, 0), (0, 1), (1, 1)]], axis=-1)
        result = cert.partition(tensor)
        check(F(result['leaf_upper_numerator'], result['leaf_upper_denominator']) <= cert.EPS)
        check(F(variance) <= cert.V_MAX)
        result.update(hypothesis=i, variance_upper=variance)
        hypotheses.append(result)

    # Uniform derivative check for the threshold z_hi + epsilon.
    x = D-Z_HI-2*cert.EPS
    check(0 < x < 1)
    for k, t in zip(cert.K, (Z_HI, x)):
        derivative = k*cert.gaussian_bounds(t+k*cert.V_MAX, cdf=False)[0]
        check(derivative > cert.gaussian_bounds(F(1), cdf=False)[1]/2)
    lower = decimal_down(cert.gaussian_bounds(x)[0])
    check(F(lower) > TARGET)
    squares = square_intervals(row['pair_normalized'])
    distance = norm_bounds([squares[j-1] for j in gates])
    cap = power_ceiling(distance[1])
    check(F(lower) < F(cap))
    return dict(name=name, gates=gates, omitted=omitted, reference_separation=str(row['reference_separation']),
                power_lower=lower, all_test_power_upper=cap, pair_distance=distance,
                hypotheses=hypotheses)


def classification(designs):
    """Explicitly check the 2^7 subsets left after imposing 13 mandatory gates."""
    minimal = [frozenset(d['gates']) for d in designs]
    check(len(minimal) == 3 and all(not (a <= b or b <= a)
                                     for a, b in combinations(minimal, 2)))
    optional = sorted(ALL-MANDATORY)
    counts = [0]*21
    for n in range(len(optional)+1):
        for extra in combinations(optional, n):
            keep = MANDATORY.union(extra)
            # Every set failing this condition has an exclusion witness.
            passes = all(keep.intersection(t) for t in FORBIDDEN)
            # Each success has a rule supported on a subset of kept gates.
            check(passes == any(A <= keep for A in minimal))
            check(passes == (select(keep) is not None))
            if passes:
                counts[len(keep)] += 1
                gates = sorted(keep, reverse=True)
                example = np.arange(40, dtype=float).reshape(2, 20)
                data = example[:, np.array(gates)-1]
                rule = RULES['rules'][select(gates)]
                use = sorted(ALL.difference(rule['omitted']))
                check(np.array_equal(score(data, gates), score(example[:, np.array(use)-1], use)))
    check(counts == [0]*15+[2, 10, 19, 17, 7, 1])
    candidates = [d for d in designs if len(d['gates']) == 15]
    candidates.sort(key=lambda d: F(d['power_lower']), reverse=True)
    check(len(candidates) == 2 and candidates[0]['name'] == 'keep_1_5')
    check(F(candidates[0]['power_lower']) > F(candidates[1]['all_test_power_upper']))
    return dict(total_subsets=2**20, feasible_subsets=sum(counts),
                feasible_count_by_number_kept=counts,
                minimum_number=15, unique_best_15=candidates[0]['gates'])


def verify():
    np.seterr(over='raise', invalid='raise', divide='raise', under='ignore')
    C, v, _, _, _, model, match = cert.read_inputs()
    check(match and model == RULES['model_sha256'] == digest)
    check(F(RULES['epsilon']) == cert.EPS and tuple(map(F, RULES['k'])) == cert.K)
    check(Z_HI+cert.EPS == F(str(THRESHOLD)))
    check(cert.gaussian_bounds(Z_LO)[1] < F('.95') < cert.gaussian_bounds(Z_HI)[0])
    excluded = exclusions()
    designs = [feasible(name, rule, C, v) for name, rule in RULES['rules'].items()]
    return dict(model_sha256=digest, rise_m=2, size_upper='0.05',
                threshold=str(THRESHOLD), mandatory=sorted(MANDATORY),
                classification=classification(designs),
                exclusions=excluded, minimal_designs=designs)


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2, allow_nan=False))
