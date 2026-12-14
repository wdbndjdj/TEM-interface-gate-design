"""Fixed-witness sensitivity to a translating conductive transition.

Run after study.py. In a work directory, put research/code on PYTHONPATH.
When placed in research/code, the script writes to research/results.
"""
import csv
from pathlib import Path
from functools import lru_cache
import numpy as np
from decision import Design, field_spec, power, whitening, KAPPA
from forward import Square, delta_reflection, GATES, MU, OUT

HERE = Path(__file__).resolve().parent
DEST = OUT if HERE == OUT.parent / 'code' else HERE
SPEC = field_spec()
GAINS = (0., .002, .005, .01, .02)
SHIFTS = (1., 2.)
PRIMARY = .005
IND, W, V = whitening(Design())
CONFIGS = [('sharp', 0)] + [(law, w) for law in ('linear_sigma', 'log_sigma')
                            for w in (5, 10, 20)]
STEPS = (1., .5, .25, .125)


class ThinInterior(Square):
    """Keep the 4 m top-layer cutoff even when interior cells are thinner.

    The difference from an infinite top layer has the factor exp(-2*u1*h1),
    so the high-wavenumber truncation depends on h1. Only this thickness
    check differs from Square.green. All deeper thicknesses must be positive.
    """
    def green(self, rho, h):
        assert h[0] >= self.hmin and min(h) > 0 and min(rho) > 0
        term = delta_reflection(self.k, self.s, rho, h)
        sp = term.imag @ self.b
        delta = -MU / (2*np.pi**2*self.knots) * (sp[self.idx] @ self.sin)
        return (self.primary(float(rho[0])) + delta)*self.tx**2*self.knots**2.5


def witnesses():
    with (OUT / 'main.csv').open(encoding='utf-8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['scenario'] == 'main'
                and float(r['shift']) in SHIFTS and float(r['gain']) in GAINS]
    result = {}
    for r in rows:
        g, shift = float(r['gain']), float(r['shift'])
        plan = Design(gain=g)
        for key in ('change', 'time', 'first', 'stop', 'ar', 'scale', 'reference'):
            assert float(r[key]) == getattr(plan, key)
        states = []
        for side in (0, 1):
            c = np.array([float(r[f'c{side}_{i}']) for i in range(1, 5)])
            tau, b = float(r[f'tau{side}_us']), float(r[f'b{side}'])
            assert abs(c).max() <= plan.change and abs(tau) <= plan.time
            assert np.log1p(-g)-1.e-15 <= b <= np.log1p(g)+1.e-15
            states.append((side*shift, tuple(np.array(SPEC.rho)/(1.+c)), tau, b))
        assert (shift, g) not in result
        result[shift, g] = (states, float(r['pair_d']), float(r['nominal_d']))
    assert len(result) == len(GAINS) * len(SHIFTS)
    return result


def profile(up, rho, law, width, dz):
    """Midpoint cells span a band centered at z=60-up in both states.

    Interpolate the two already-perturbed endmembers. No extra nuisance
    parameters are assigned to cells. A linear ramp preserves the horizontal
    sheet conductance of the sharp step over the same band exactly.
    """
    center = SPEC.depth[-1] - up
    upper = center - width/2
    h = np.diff([0., *SPEC.depth[:-1], upper])
    if law == 'sharp':
        assert width == 0
        return np.array(rho), h
    n = round(width/dz)
    assert n > 0 and n*dz == width
    t = (np.arange(n) + .5)/n
    a, b = 1./rho[2], 1./rho[3]
    if law == 'linear_sigma':
        sigma = (1.-t)*a + t*b
        assert np.isclose(dz*sigma.sum(), width*(a+b)/2, rtol=1.e-13, atol=0.)
    elif law == 'log_sigma':
        sigma = np.exp((1.-t)*np.log(a) + t*np.log(b))
    else:
        raise ValueError(law)
    h = np.r_[h, np.full(n, dz)]
    assert h.sum() == center + width/2
    return np.r_[rho[:3], 1./sigma, rho[3]], h


@lru_cache(maxsize=1024)
def response(solver, order, up, rho, tau, law, width, dz):
    resistivity, h = profile(up, rho, law, width, dz)
    f = solver.predict(resistivity, h, tau, SPEC.wave, SPEC.fraction, n=order)[IND]
    assert np.all(np.isfinite(f)) and min(f) > 0.
    return f


def evaluate(solver, order, states, law, width, dz):
    f = np.array([response(solver, order, up, rho, tau, law, width, dz)
                  for up, rho, tau, b in states])
    db = states[1][3] - states[0][3]
    delta = W @ np.log(f[1]/f[0]) + db*V
    return f, delta, float(np.linalg.norm(delta))


def save(name, rows):
    with (DEST / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run():
    pairs = witnesses()
    coarse = ThinInterior()
    fine = ThinInterior(nk=28, na=384, nr=7, grid_factor=2)
    summary, convergence, gates = [], [], []
    for gain in (PRIMARY, *(g for g in GAINS if g != PRIMARY)):
        for shift in SHIFTS:
            states, sharp_d, sharp_nominal_d = pairs[shift, gain]
            nominal = [(u, SPEC.rho, 0., 0.) for u in (0., shift)]
            for law, width in CONFIGS:
                identity = dict(shift=shift, gain=gain, law=law, width_m=width)
                cases = [('standard', coarse, 10, dz)
                         for dz in (STEPS if width else (0.,))]
                if gain == PRIMARY:
                    cases.append(('refined', fine, 16, STEPS[-1] if width else 0.))
                previous = None
                for kind, solver, order, dz in cases:
                    f, delta, d = evaluate(solver, order, states, law, width, dz)
                    item = dict(**identity, engine=kind, dz_m=dz,
                                cells=int(width/dz) if width else 0,
                                pair_d=d, pair_power_upper=power(d))
                    if previous is not None:
                        before_f, before_delta, before_d = previous
                        item.update(delta_d=d-before_d,
                                    delta_power=power(d)-power(before_d),
                                    white_change=np.linalg.norm(delta-before_delta),
                                    max_rel_curve_change=np.max(abs(f/before_f-1.)))
                    else:
                        item.update(delta_d='', delta_power='', white_change='',
                                    max_rel_curve_change='')
                    convergence.append(item)
                    previous = (f, delta, d)
                    if kind != 'standard' or (width and dz != STEPS[-1]):
                        continue
                    _, _, nominal_d = evaluate(solver, order, nominal, law, width, dz)
                    if not width:
                        assert abs(d-sharp_d) < 1.e-8
                        assert abs(nominal_d-sharp_nominal_d) < 1.e-8
                    summary.append(dict(**identity, dz_m=dz, nominal_d=nominal_d,
                                        nominal_power=power(nominal_d), pair_d=d,
                                        pair_power_upper=power(d), sharp_d=sharp_d,
                                        sharp_power_upper=power(sharp_d),
                                        delta_power_vs_sharp=power(d)-power(sharp_d),
                                        excludes_80=int(d < KAPPA)))
                    for k, i in enumerate(IND):
                        gates.append(dict(**identity, dz_m=dz, gate=i+1,
                                          t_us=GATES[i]*1.e6, f0=f[0,k], f1=f[1,k],
                                          b0=states[0][3], b1=states[1][3],
                                          sd_log_difference=1./W[k,k], white=delta[k]))
            print('Completed gain', gain, 'shift', shift, flush=True)
        save('transition.csv', summary)
        save('transition_refinement.csv', convergence)
        save('transition_gates.csv', gates)


if __name__ == '__main__':
    run()
