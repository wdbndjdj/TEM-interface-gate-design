"""Independent offset TEM calculation using wire pairs and Laplace inversion.

Only the optional comparison routine imports forward.py. All geometry, pulse
integration and inversion within WireTalbot are independent of that module.
The default prediction contains the first 20 gate centres, in T/(A s).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import libdlf
import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
# Support both a local work/offset directory and an installed code directory.
PROJECT = HERE.parent if (HERE.parent / 'data' / 'Waveform.txt').is_file() else (
    HERE.parent.parent / 'research')
OUTPUT = PROJECT / 'results' if HERE == PROJECT / 'code' else HERE
MU0 = 4.0e-7 * np.pi
CASES = (
    ('three_layer', (25., 100., 5.), (5., 55.), (5., 54.5)),
    ('four_layer', (10.23, 176.45, 21.62, 6.91), (4., 16., 40.), (4., 16., 39.)),
)


def _wire_hankel(tx, rx, offset, n, filt):
    """Neumann mutual flux over the eight parallel pairs of square sides."""
    node, wt = leggauss(n)
    u, v = tx * node[:, None] / 2, rx * node[None, :] / 2
    pair_w = tx * rx * np.outer(wt, wt) / 4
    distances, weights = [], []
    for a in (-1, 1):
        for b in (-1, 1):
            transverse = (a * tx - b * rx) / 2
            # Horizontal sides and vertical sides, both loops counterclockwise.
            distances.append(np.hypot(offset + v - u, transverse))
            distances.append(np.hypot(offset - transverse, v - u))
            weights.extend((a * b * pair_w, a * b * pair_w))
    r, index = np.unique(np.ravel(distances), return_inverse=True)
    w = np.bincount(index, weights=np.ravel(weights))
    if r.min() <= 0:
        raise ValueError('Wire quadrature requires disjoint loops.')
    base, j0, _ = getattr(libdlf.hankel, filt)()
    k = np.outer(1.0 / r, base)
    # Divide by Rx area to report mean normal flux density.
    weight = MU0 / (4 * np.pi * rx**2) * np.outer(w / r, j0)
    return k.ravel(), weight.ravel()


def _compress(k, weights, spacing, order=16):
    """Accumulate the Hankel sums via local Lagrange interpolation in log k.

    A weighted value at each original k contributes to 'order' adjacent
    log-grid nodes. This geometry-only projection precedes all earth models.
    """
    if spacing == 0:
        return k, weights
    x = np.log(k) / spacing
    left = np.floor(x).astype(int) - order // 2 + 1
    x -= left
    index = left - left.min()
    size = index.max() + order
    compressed = np.zeros(size)
    for i in range(order):
        w = weights.copy()
        for j in range(order):
            if i != j:
                w *= (x - j) / (i - j)
        compressed += np.bincount(index + i, weights=w, minlength=size)
    return np.exp((np.arange(size) + left.min()) * spacing), compressed


def _contour(n):
    """Upper half of the fixed Talbot contour, scaled to unit time."""
    r = 2 * n / 5
    theta = np.pi * np.arange(1, n) / n
    cot = 1 / np.tan(theta)
    delta = np.r_[r, r * theta * (cot + 1j)]
    deriv = np.r_[0.5, 1 + 1j * (theta * (1 + cot**2) - cot)]
    return delta, 0.4 * np.exp(delta) * deriv


def _ages(times, pulse, ratio):
    """Positive age intervals and signed current drops, grouped by gate."""
    ids, ages, widths, drops = [], [], [], []
    for i, t in enumerate(times):
        for start, stop, first, last in pulse:
            if first == last:
                continue
            lo, hi = t - stop, t - start
            if lo <= 0:
                raise ValueError('This solver assumes post-turn-off gates.')
            n = max(1, int(np.ceil(np.log(hi / lo) / np.log(ratio))))
            edges = np.geomspace(lo, hi, n + 1)
            for a, b in zip(edges[:-1], edges[1:]):
                ids.append(i)
                ages.append((a + b) / 2)
                widths.append((b - a) / 2)
                drops.append((first - last) * (b - a) / (hi - lo))
    return tuple(np.asarray(x) for x in (ids, ages, widths, drops))


class WireTalbot:
    """Full TE response of two horizontal square wire loops at the surface.

    Set spacing=0 to evaluate all original Hankel abscissae directly (slow).
    All lengths are metres. Gate times in the file or in times are seconds.
    """
    def __init__(self, *, tx=5., rx=4., offset=14.5, times=None,
                 data_dir=PROJECT / 'data', sides=8, spacing=.04,
                 talbot=20, ratio=1.15, filt='key_401_2009'):
        data_dir = Path(data_dir)
        if times is None:
            times = np.loadtxt(data_dir / 'Gate_times.txt')[:20]
        self.times = np.asarray(times, dtype=float)
        if self.times.ndim != 1 or not np.isfinite(self.times).all():
            raise ValueError('Expected a finite vector of gate times.')
        if min(tx, rx) <= 0 or offset <= (tx + rx) / 2:
            raise ValueError('Positive lengths and separated loops required.')
        if not 1 < ratio <= 2 or spacing < 0 or min(sides, talbot) < 2:
            raise ValueError('Invalid quadrature settings.')
        raw = np.loadtxt(data_dir / 'Waveform.txt').ravel()
        self.pulse = raw[1:].reshape(-1, 4)
        if (raw[0] != len(self.pulse) or (self.pulse[:, 1] <= self.pulse[:, 0]).any()
            or not np.allclose(self.pulse[1:, 0], self.pulse[:-1, 1], atol=1e-15, rtol=0)
            or not np.allclose(self.pulse[1:, 2], self.pulse[:-1, 3], atol=1e-15, rtol=0)
            or self.pulse[0, 2] != 0 or self.pulse[-1, 3] != 0):
            raise ValueError('Expected a continuous pulse starting and ending at zero.')
        self.ratio = ratio
        self.delta, self.gamma = _contour(talbot)
        self.k, self.w = _compress(*_wire_hankel(tx, rx, offset, sides, filt), spacing)
        self.k2 = self.k**2

    def _transfer(self, s, rho, h):
        """Compute Bz/I, using scaled TE input admittances from bottom to top."""
        p = MU0 * s[:, None]
        y = np.sqrt(self.k2 + p / rho[-1])
        for j in reversed(range(len(h))):
            u = np.sqrt(self.k2 + p / rho[j])
            z = u * h[j]
            # tanh(z) differs from 1 by < 9e-18 once Re z >= 20.
            th = np.tanh(z, out=np.ones_like(z), where=z.real < 20.)
            y = u * ((y + u * th) / (u + y * th))
        reflection = (self.k - y) / (self.k + y)
        return np.einsum('ij,j->i', reflection, self.w)

    def predict(self, rho, h, delay_us=0.):
        """Return mean -dBz/dt per ampere. Positive delay samples later."""
        rho, h = (np.asarray(a, dtype=float) for a in (rho, h))
        if (rho.ndim != 1 or h.ndim != 1 or len(rho) != len(h) + 1
            or not all(np.isfinite(a).all() and (a > 0).all() for a in (rho, h))):
            raise ValueError('Expected positive resistivities and layer thicknesses.')
        times = self.times + float(delay_us) * 1e-6
        ids, age, half, drop = _ages(times, self.pulse, self.ratio)
        s = (self.delta / age[:, None]).ravel()
        batch = max(1, 200_000 // self.k.size)
        result = np.empty_like(s)
        for i in range(0, len(s), batch):
            sl = slice(i, i + batch)
            result[sl] = self._transfer(s[sl], rho, h)
        # Analytic interval average of exp(s*t) over a constant current slope.
        z = np.outer(half / age, self.delta)
        weighted = result.reshape(z.shape) * (np.sinh(z) / z)
        impulses = np.einsum('ij,j->i', weighted, self.gamma).real / age
        values = np.bincount(ids, weights=drop * impulses, minlength=len(times))
        if not np.isfinite(values).all():
            raise FloatingPointError('Non-finite response.')
        return values


def _write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _solver(path, times, pulse):
    """Load the production code only after defining the independent solver."""
    spec = importlib.util.spec_from_file_location('offset_production_solver', path)
    production = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(production)
    if not np.array_equal(pulse, production.PULSE):
        raise ValueError('Mismatched waveform files between methods.')
    return production.Square(times=times)


def compare(data_dir=PROJECT / 'data', forward_path=PROJECT / 'code' / 'forward.py',
            output=OUTPUT):
    """Write per-gate values and discrepancy summaries for four test models."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    independent = WireTalbot(data_dir=data_dir)
    alternate = WireTalbot(data_dir=data_dir, sides=10, spacing=.03,
                           talbot=21, ratio=1.08)
    production = _solver(forward_path, independent.times, independent.pulse)
    rows, summary = [], []
    for name, rho, h0, h1 in CASES:
        runs = []
        for h in (h0, h1):
            runs.append(np.stack((
                independent.predict(rho, h),
                production.predict(rho, h, n=10),
                production.predict(rho, h, n=16),
                alternate.predict(rho, h),
            )))
        runs.append(runs[1] - runs[0])
        for label, run in zip(('baseline', 'shifted', 'shifted_minus_baseline'), runs):
            ref, main, main16, alt = run
            if (ref == 0).any():
                raise ValueError('Relative discrepancies require nonzero reference values.')
            rel = np.abs((run[1:] - ref) / ref)
            for i, t in enumerate(independent.times):
                rows.append(dict(
                    model=name, quantity=label, gate=i + 1, time_s=t,
                    wire_T_per_A_s=ref[i], main_n10_T_per_A_s=main[i],
                    main_n16_T_per_A_s=main16[i], wire_alt_T_per_A_s=alt[i],
                    main_n10_abs_rel=rel[0, i], main_n16_abs_rel=rel[1, i],
                    wire_alt_abs_rel=rel[2, i]))
            result = dict(model=name, quantity=label, gates=len(ref),
                          main_n10_max_abs_rel=rel[0].max(),
                          main_n10_worst_gate=int(np.argmax(rel[0])) + 1,
                          main_n10_rms_rel=np.sqrt(np.mean(rel[0]**2)),
                          main_n16_max_abs_rel=rel[1].max(),
                          wire_alt_max_abs_rel=rel[2].max())
            summary.append(result)
            print(name, label, 'n10 / n16 / wire alternate maximum relative discrepancies',
                  *(f'{a:.7g}' for a in rel.max(axis=1)), flush=True)
    _write(output / 'offset_validation.csv', rows)
    _write(output / 'offset_summary.csv', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=PROJECT / 'data')
    parser.add_argument('--forward', type=Path, default=PROJECT / 'code' / 'forward.py')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    compare(args.data_dir, args.forward, args.output)


if __name__ == '__main__':
    main()
