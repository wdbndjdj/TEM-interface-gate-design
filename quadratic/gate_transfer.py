"""Conditional transfer of the TEM gate certificates to another Gaussian experiment.

Run python -B gate_transfer.py [--delta 0.00030 0.00034] [--archive].
Default: redo all frozen polynomial proofs used below. --archive reads the
three saved certificate summaries instead. No target-model error bound is
computed here. Each input is a hypothesised per-side whitened error radius.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
import json
from pathlib import Path
import sys

import certificate as cert

# linear_bounds supports a legacy positional research path at import.
# Isolate it from this program's command line.
_saved = sys.argv
try:
    sys.argv = _saved[:1]
    import gate_subset as gates
    import linear_bounds as linear
finally:
    sys.argv = _saved

from certificate import EPS, K, V_MAX, gaussian_bounds, require
from linear_bounds import decimal_down as down, decimal_up as up

Z0, Z1 = gates.Z_LO, gates.Z_HI
Q0, Q1 = F('.84162123357291'), F('.84162123357292')
R = F('.006')
N = F('1.000000000001')
T = F('2.803569146954')
PLANS = {'keep_1_5': 'I', 'keep_1_2': 'II', 'keep_2_3_5': 'III'}


def sources(archive):
    if archive:
        root = Path(cert.__file__).resolve().parent
        def read(name):
            return json.loads((root/(name+'.json')).read_text(encoding='utf-8'))
        all_gates, subsets, half = map(read, ('certificate', 'gate_subset', 'linear_bounds'))
        require(half['model_sha256'] == linear.digest and
                F(half['threshold_unscaled']) == T, 'Linear summary mismatch.')
        hi = F(half['linear_margin_upper'])
    else:
        all_gates = cert.certify(False)
        subsets = gates.verify()
        lo, _, bounds, norm = linear.lower()
        hi = linear.upper()
        require(bounds == [F('1.15871552'), F('-2.85404860')] and norm == N and
                T >= bounds[0] + norm*Z1 and Z1 < lo <= hi, 'Linear proof mismatch.')
    require(all_gates['model_sha256'] == subsets['model_sha256'] == linear.digest,
            'Different polynomial inputs.')
    require(F(all_gates['pair']['distance_upper']) < F('2.496950315'),
            'Unexpected full-model upper bound.')
    distances = {'all_20': (cert.D - 2*EPS, F('2.496950315'))}
    for d in subsets['minimal_designs']:
        name = PLANS[d['name']]
        distances[name] = (F(d['reference_separation'])-2*EPS, F(d['pair_distance'][1]))
        require(len(d['gates']) == (16 if name == 'III' else 15), 'Gate count mismatch.')
    bans = subsets['exclusions']['excluded_by']
    worst = max(bans, key=lambda b: F(b['distance'][1]))
    require(len(bans) == 17 and tuple(worst['missing']) == (2, 5) and
            subsets['classification']['feasible_count_by_number_kept'] ==
            [0]*15 + [2, 10, 19, 17, 7, 1], 'Unexpected classification.')
    return distances, F(worst['distance'][1]), hi


def limits(distances, excluded):
    """Check monotonicity for all four rules and bound sufficient radii."""
    require(EPS == F('.00001') and K == (F('1.5'), F('.6')) and V_MAX == F('.012'),
            'Unrecognised variance parameters.')
    for a, b, p in ((Z0, Z1, F('.95')), (Q0, Q1, F('.8'))):
        require(gaussian_bounds(a)[1] < p < gaussian_bounds(b)[0], 'Quantile bracket.')
    eta = gaussian_bounds(F(1), cdf=False)[1]/2
    for lo, hi in distances.values():
        require(Z1 + 2*R < lo <= hi, 'Invalid design bracket.')
        for k, t in zip(K, [Z1+R, lo-Z0]):
            require(k*gaussian_bounds(t+k*V_MAX, cdf=False)[0] > eta,
                    'Variance monotonicity failed.')
    weak = min(distances[k][0] for k in PLANS.values())
    require(weak == F('2.48723') and excluded <= F('2.485387054533'),
            'Unexpected distance bounds.')
    feasible = (weak-Z1-Q1)/2
    excluded_limit = (Z0+Q0-excluded)/2
    # z cancels in an exact comparison. The second bound allows the rounded z.
    rank = (distances['I'][0]-distances['II'][1])/4
    safe = rank-(Z1-Z0)/4
    require(F('.000344311684') < safe <= rank < feasible < excluded_limit < R,
            'Radius ordering failed.')
    return dict(three_minimal_designs_delta_at_most=down(feasible,14),
                all_17_exclusions_delta_below=down(excluded_limit,14),
                full_classification_delta_at_most=down(feasible,14),
                unique_15_exact_z_delta_below=down(rank,14),
                unique_15_rounded_z_delta_below=down(safe,14))


def interval(a, b):
    require(0 < a < b <= 2, 'Invalid probability arguments.')
    return [down(gaussian_bounds(a)[0]), up(gaussian_bounds(b)[1])]


def evaluate(value, distances, excluded, linear_hi):
    # Round the supplied radius outwards so thresholds print exactly.
    delta = F(up(F(value),14))
    require(0 <= F(value) <= delta <= R, 'Each radius must belong to [0,0.006].')
    loss = 2*delta
    powers = {k:interval(lo-Z1-loss, hi-Z0+loss) for k,(lo,hi) in distances.items()}
    linear_power = interval((F('2.85404860')-T)/N-loss, linear_hi-Z0+loss)
    exclude_power = up(gaussian_bounds(excluded-Z0+loss)[1])
    ok = (min(distances[k][0] for k in PLANS.values()) >= Z1+Q1+loss and
          excluded+loss < Z0+Q0)
    unique = ok and distances['I'][0]-Z1-loss > distances['II'][1]-Z0+loss
    if delta <= F('.00034'):
        require(ok and unique and F(powers['I'][0]) > F(powers['II'][1]),
                'Expected gate conclusions failed.')
    return dict(delta_per_side=up(delta,14),
                quadratic_threshold=up(Z1+EPS+delta,14),
                linear_threshold_unscaled=up(T+delta*N,26),
                optimal_power_intervals=powers, all_20_linear_interval=linear_power,
                upper_power_every_excluded_subset=exclude_power,
                full_classification_certified=ok, unique_best_15_certified=unique)


def verify(values, archive=False):
    distances, excluded, linear_hi = sources(archive)
    return dict(model_sha256=linear.digest, source='archived summaries' if archive else 'recomputed',
                conditional_on='Two-sided whitened mean distance, unchanged identity covariance',
                size_limit='0.05', target='0.8', minimal_design_names=PLANS,
                polynomial_ban_distance_upper=up(excluded),
                sufficient_radii=limits(distances, excluded),
                cases=[evaluate(x, distances, excluded, linear_hi) for x in values])


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--archive', action='store_true', help='Read saved proofs without rerunning them.')
    ap.add_argument('--delta', nargs='+', default=['.00030', '.00034'], help='One or more radii.')
    args = ap.parse_args()
    print(json.dumps(verify(args.delta, args.archive), indent=2, allow_nan=False))
