"""Audit primary CSV witnesses directly, without surrogate or search routines.

Run as python code/linear_audit.py from the research directory. Requires the
standard numerical dependencies and forward.py. All three source CSV files
remain unchanged. Independent here means independent statistical and witness
reconstruction. See linear_wire.py for a second physical solver.
"""
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import csv
import math

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri
from scipy.stats import chi2, ncx2
from scipy.optimize import brentq
from forward import Square


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent/'data'/'Waveform.txt').is_file() else HERE.parents[1]/'research'
OUT = ROOT/'results' if HERE == ROOT/'code' else HERE
Z = ndtri(.95)
CUT = chi2.ppf(.95, 20)
RHO = np.array([10.23, 176.45, 21.62, 6.91])
H = (.5, 1., 1.5, 1.8, 1.9, 2., 2.25, 2.5, 3., 4.)
G = (0., .002, .005, .01, .02)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def grouped(name):
    blocks = defaultdict(list)
    with (ROOT/'results'/name).open(encoding='utf-8-sig', newline='') as fp:
        for r in csv.DictReader(fp):
            require(r.pop('scenario') == 'main', name)
            blocks[float(r['shift']), float(r['gain'])].append({k: float(v) for k,v in r.items()})
    require(set(blocks) == {(h,g) for h in H for g in G}, name+' grid')
    return blocks


def save(name, data):
    with (OUT/name).open('w', encoding='utf-8', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=data[0], lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def run():
    main, mix, gate = map(grouped, ('main.csv', 'mixtures.csv', 'contrasts.csv'))
    engine = Square()
    t = np.loadtxt(ROOT/'data'/'Gate_times.txt')[:20]*1e6
    sd = np.median(np.loadtxt(ROOT/'data'/'output_uncertainty.csv', skiprows=1)[:20], axis=1)*math.sqrt(2)
    require(np.all(sd>0), 'invalid standard deviations')
    v = 1/sd
    norm = np.linalg.norm

    @lru_cache(None)
    def response(uplift, c=(0.,)*4, delay=0.):
        require(max(abs(delay), *map(abs, c)) <= .1, 'nuisance outside box')
        a = engine.predict(RHO/(1+np.array(c)), [4., 16., 40.-uplift], delay)[:20]
        require(np.all(a>0), 'invalid response')
        return a

    base = response(0.)
    rows, detail = [], []
    errors = defaultdict(float)
    for (h,g), singleton in sorted(main.items()):
        m, = singleton
        require([m[k] for k in ('change','time','first','stop','scale','ar','reference')] ==
                [.1,.1,0,20,1.,0.,math.inf], 'unrecognized study design')
        pts = sorted(gate[h,g], key=lambda r:r['gate'])
        support = sorted(mix[h,g], key=lambda r:r['index'])
        require([p['gate'] for p in pts] == list(range(1,21)), 'gate count or ordering')
        require([p['index'] for p in support] == list(range(int(m['active']))), 'support indices')
        local = {}
        def check(k, actual, expected=None, tol=2e-9):
            if expected is None:
                expected = m[k]
            err = np.max(np.abs(np.asarray(actual)-expected))
            require(err<=tol, (h, g, k, err))
            local[k] = err
            errors[k] = max(errors[k], err)

        def load_column(k):
            return np.array([p[k] for p in pts])

        def no_gain(row, j):
            c = tuple(row[f'c{j}_{i}'] for i in range(1,5))
            return np.log(response(j*h, c, row[f'tau{j}_us'])/base)/sd

        lo, hi = math.log1p(-g), math.log1p(g)
        check('t_us', load_column('t_us'), t)
        check('base_relative', load_column('base')/base, 1.)
        check('threshold', load_column('threshold'))
        check('threshold_offset', m['threshold']-m['sup0_bound'], Z)
        check('margin', m['inf1_bound']-m['sup0_bound'])
        check('poly_linear_lower', ndtr(max(0.,m['margin'])-Z))
        a = load_column('contrast')
        check('unit_norm', norm(a), 1.)
        check('av', abs(a@v))
        nominal = np.log(response(h)/base)/sd
        check('nominal_d', norm(nominal))
        check('nominal_power', ndtr(norm(nominal)-Z))

        # The feasible difference of log gains lies in [lo-hi, hi-lo].
        # Project onto this interval analytically using a weighted mean.
        f0, f1 = (no_gain(m,j) for j in (0,1))
        b0, b1 = m['b0'], m['b1']
        require(lo-1e-15 <= min(b0,b1) <= max(b0,b1) <= hi+1e-15, 'inadmissible gain')
        unconstrained = np.average((f1-f0)*sd, weights=v**2)
        fitted = np.clip(unconstrained, lo-hi, hi-lo)
        check('gain_difference', b0-b1, fitted, tol=1e-12)
        check('gain_centre', b0+b1, lo+hi, tol=1e-14)
        # The critical gain is conditional on this fixed nuisance pair.
        # Independently solve the target-power equation by scalar bracketing.
        def excess(q):
            return norm(f1-f0-q*v)-Z-ndtri(.8)
        if excess(0.)<0:
            critical = -1.
        elif excess(unconstrained)>=0:
            critical = 1.
        else:
            crossing = brentq(excess, *sorted((0.,unconstrained)), xtol=1e-15)
            critical = math.tanh(abs(crossing)/2)
        check('critical_g', critical)
        y0, y1 = f0+b0*v, f1+b1*v
        for j, y in enumerate((y0,y1)):
            check(f'mean{j}_white', y, load_column(f'mean{j}_white'))
            check(f'm{j}_log', y*sd, load_column(f'm{j}_log'))
            check(f'length{j}', norm(y))
            check(f'change{j}', ncx2.sf(CUT, 20, norm(y)**2))
        check('diff_white', y1-y0, load_column('diff_white'))
        d = norm(y1-y0)
        up = ndtr(d-Z)
        check('pair_d', d)
        check('pair_power_upper', up)
        check('false_alarm_naive', ndtr(nominal@y0/norm(nominal)-Z))

        # Evaluate the two gain endpoints separately for each hypothesis.
        # Every mixture component gives a pair of feasible physical means.
        weights = np.array([p['weight'] for p in support])
        check('weight_sum', math.fsum(weights), 1., tol=1e-12)
        require(min(weights)>=0, 'negative weight')
        weights /= math.fsum(weights)
        null, alt = [], []
        for i, (w, point) in enumerate(zip(weights, support)):
            s = point['gain_sign']
            require(s in (-1.,1.), 'invalid sign')
            bg0, bg1 = math.log1p(s*g), math.log1p(-s*g)
            z0 = no_gain(point, 0)+bg0*v
            z1 = no_gain(point, 1)+bg1*v
            null.append(z0)
            alt.append(z1)
            if (h,g) == (2.,.005):
                detail.append(dict(index=i,weight=w,log_gain0=bg0,log_gain1=bg1,
                    projected0=a@z0,projected1=a@z1,separation=a@(z1-z0),
                    component_distance=norm(z1-z0),size=ndtr(a@z0-m['threshold']),
                    power=ndtr(a@z1-m['threshold'])))
        null, alt = np.array(null), np.array(alt)
        centre = weights@alt-weights@null
        lin = norm(centre)
        cap = ndtr(lin-Z)
        check('direct_inner_norm', lin)
        check('physical_linear_upper', cap)
        check('linear_upper', min(up,cap))
        # Evaluate BOTH gain endpoints at all saved earth states and the
        # explicit pair. Finite checks can disprove uniform level, not prove it.
        n0 = np.r_[null@a - np.array([math.log1p(r['gain_sign']*g) for r in support])*(a@v), a@f0, 0.]
        n1 = np.r_[alt@a - np.array([math.log1p(-r['gain_sign']*g) for r in support])*(a@v), a@f1, a@nominal]
        max0 = n0.max() + max(lo*(a@v),hi*(a@v))
        min1 = n1.min() + min(lo*(a@v),hi*(a@v))
        rows.append(dict(shift=h,gain=g,pair_distance=d,pair_cap=up,
                         endpoint_status='fixed' if not g else 'endpoint' if abs(fitted)==hi-lo else 'interior',
                         gain_unconstrained=unconstrained,gain_fitted=fitted,critical_g=critical,
                         n_pairs=len(weights),centroid_distance=lin,linear_cap=cap,
                         pair_error=local['pair_d'],linear_error=local['direct_inner_norm'],
                         poly_lower_minus_direct_cap=m['poly_linear_lower']-cap,
                         finite_size=ndtr(max0-m['threshold']),finite_power=ndtr(min1-m['threshold']),
                         finite_threshold=max0+Z,finite_recalibrated_power=ndtr(min1-max0-Z),
                         nominal_power=m['nominal_power'],length0=norm(y0),length1=norm(y1),
                         change0=m['change0'], change1=m['change1'],
                         log10_miss0_cap=log_ndtr(math.sqrt(CUT)-norm(y0))/math.log(10.),
                         log10_miss1_cap=log_ndtr(math.sqrt(CUT)-norm(y1))/math.log(10.),
                         naive_z=nominal@y0/norm(nominal)-Z))
    save('linear_audit.csv', rows)
    save('linear_support.csv', detail)
    for k, v0 in sorted(errors.items()):
        print(f'{k:25s} max absolute error {v0:.4g}')
    print('Rows:', len(rows), 'pairs:', sum(r['n_pairs'] for r in rows), 'gates:', len(rows)*20)
    print('Physical support exceeds 5% at the polynomial threshold:',
          sum(r['finite_size']>.05+1e-12 for r in rows))
    print('Polynomial lower above physical cap:',
          sum(r['poly_lower_minus_direct_cap']>0 for r in rows))
    print('Maximum physical support size:', max(r['finite_size'] for r in rows))


if __name__ == '__main__':
    run()
