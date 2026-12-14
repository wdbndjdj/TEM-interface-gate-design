"""Recompute fixed-pair power from exported curves with the standard library."""
import csv
import math
from pathlib import Path
from statistics import median, NormalDist


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent/'data').is_dir() else HERE.parents[1]/'research'
DEST = ROOT/'results' if HERE == ROOT/'code' else HERE
NORMAL = NormalDist()


def read(file):
    with file.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def key(row):
    return (float(row['shift']), float(row['gain']), row['law'], int(row['width_m']))


def run():
    with (ROOT/'data'/'output_uncertainty.csv').open(encoding='utf-8') as f:
        next(f)
        sd = [math.sqrt(2)*median(map(float, line.split())) for line in f if line.strip()]
    witnesses = {(float(r['shift']), float(r['gain'])): r
                 for r in read(ROOT/'results'/'main.csv') if r['scenario'] == 'main'}
    summary = read(DEST/'transition.csv')
    groups = {key(r): {} for r in summary}
    assert len(groups) == len(summary) == 70
    for row in read(DEST/'transition_gates.csv'):
        group = groups[key(row)]
        i = int(row['gate'])-1
        assert 0 <= i < 20 and i not in group
        w = witnesses[key(row)[:2]]
        assert row['b0'] == str(float(w['b0'])) and row['b1'] == str(float(w['b1']))
        assert abs(float(row['sd_log_difference']) - sd[i]) < 1.e-12
        log_ratio = math.log(float(row['f1'])) - math.log(float(row['f0']))
        group[i] = (log_ratio + float(w['b1']) - float(w['b0']))/sd[i]
        assert abs(group[i] - float(row['white'])) < 1.e-9
    errors = []
    for row in summary:
        group = groups[key(row)]
        assert len(group) == 20
        d = math.sqrt(math.fsum(t*t for t in group.values()))
        p = NORMAL.cdf(d - NORMAL.inv_cdf(.95))
        assert abs(d - float(row['pair_d'])) < 1.e-9
        assert int(p < .8) == int(row['excludes_80'])
        errors.append(abs(p - float(row['pair_power_upper'])))
    assert max(errors) < 1.e-9
    print('Validated', len(errors), 'pairs and', 20*len(errors), 'gates.')
    print('Largest absolute discrepancy in power:', max(errors))
    ref = read(DEST/'transition_refinement.csv')
    assert len(ref) == 264
    for engine, dz in [('standard', .5), ('standard', .25), ('standard', .125),
                       ('refined', .125)]:
        cases = [r for r in ref if r['engine'] == engine and float(r['dz_m']) == dz]
        assert len(cases) == (60 if engine == 'standard' else 12)
        primary = [r for r in cases if float(r['gain']) == .005]
        print(engine, dz, 'max change (all available, primary):',
              *(max(abs(float(r['delta_power'])) for r in rows)
                for rows in (cases, primary)))
    wire = DEST/'transition_wire.csv'
    if wire.exists():
        independent = read(wire)
        assert len(independent) == 3
        index = {(key(r), float(r['dz_m'])): r for r in ref if r['engine'] == 'standard'}
        for row in independent:
            same = index[key(row), float(row['dz_m'])]
            assert abs(float(same['pair_d']) - float(row['d_area'])) < 1.e-9
            assert abs(float(same['pair_power_upper']) - float(row['power_wire'])) < 1.e-6
        print('Maximum wire comparison power difference:',
              max(abs(float(r['delta_power'])) for r in independent))


if __name__ == '__main__':
    run()
