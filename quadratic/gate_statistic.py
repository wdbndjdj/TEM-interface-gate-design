"""Apply one certified subset rule to whitened observations.

Gate IDs are one-based. The last axis of x follows the order of gate_ids.
Choose a set before seeing data. A superset can ignore extra gates. This
implementation uses binary64 arithmetic and the proof uses real arithmetic.
"""
from numbers import Integral
from pathlib import Path
import json

import numpy as np


RULES = json.loads((Path(__file__).resolve().parent/'gate_rules.json')
                   .read_text(encoding='ascii'))
ALL = frozenset(range(1, 21))
THRESHOLD = 1.64486362695148


def select(gate_ids):
    """Return a rule for a prespecified subset, or None if infeasible."""
    ids = tuple(gate_ids)
    if (not all(isinstance(j, Integral) and not isinstance(j, bool) for j in ids)
            or len(set(ids)) != len(ids) or not set(ids) <= ALL):
        raise ValueError('Gate IDs must be distinct integers in 1,...,20.')
    choices = RULES['rules']
    valid = [name for name, row in choices.items()
             if ALL.difference(row['omitted']) <= set(ids)]
    if not valid:
        return None
    # Largest certified lower bound among the three stored rules that fit.
    # This need not be an optimal use of extra data in a larger design.
    return max(valid, key=lambda name: float(choices[name]['reference_separation']))


def score(x, gate_ids):
    """Quadratic score for any of the 56 certified gate configurations."""
    ids = tuple(gate_ids)
    name = select(ids)
    if name is None:
        raise ValueError('Those gates cannot attain the stated size and power target.')
    x = np.asarray(x, dtype=float)
    if x.shape[-1:] != (len(ids),) or not np.all(np.isfinite(x)):
        raise ValueError('The final observation axis must match the supplied gate IDs.')
    rule = RULES['rules'][name]
    use = sorted(ALL.difference(rule['omitted']))
    pos = [ids.index(j) for j in use]
    ix = np.asarray(use)-1
    rows = []
    for seed in np.asarray(rule['seed_rows'])[:, ix]:
        a = seed.copy()
        for unit in rows:
            a -= (a @ unit)*unit
        rows.append(a/np.linalg.norm(a))
    y = (x[..., pos]-np.asarray(rule['origin'])[ix])@np.asarray(rows).T
    A = np.asarray(rule['A'])
    w = y[..., 1:]
    return y[..., 0]-np.sum(w*(w@A), axis=-1)+np.trace(A)


def reject(x, gate_ids):
    return score(x, gate_ids) > THRESHOLD


if __name__ == '__main__':
    # Illustration on a zero vector, not a field observation.
    for r in RULES['rules'].values():
        gates = sorted(ALL.difference(r['omitted']))
        print(gates, select(gates), score(np.zeros(len(gates)), gates))
