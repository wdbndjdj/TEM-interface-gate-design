"""Independent wire-loop check of the five weighted pairs at h=2 m, g=.005."""
from pathlib import Path
import csv
import math
import numpy as np
from scipy.special import ndtr, ndtri
from offset_validation import WireTalbot
from forward import Square

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent/'data'/'Waveform.txt').is_file() else HERE.parents[1]/'research'
OUT = ROOT/'results' if HERE == ROOT/'code' else HERE


def run():
    with (ROOT/'results'/'mixtures.csv').open(encoding='utf-8', newline='') as src:
        rows = [r for r in csv.DictReader(src) if (float(r['shift']), float(r['gain'])) == (2., .005)]
    sd = math.sqrt(2)*np.median(np.loadtxt(ROOT/'data'/'output_uncertainty.csv', skiprows=1)[:20], axis=1)
    weights = np.array([float(r['weight']) for r in rows])
    if len(rows) != 5 or min(weights) < 0 or abs(sum(weights)-1) > 1e-12:
        raise ValueError('Invalid or changed support')
    weights /= weights.sum()
    engines = (Square(), WireTalbot())
    curves = {}
    vec = np.zeros((2, 20))
    results = []
    for i, (w, r) in enumerate(zip(weights, rows)):
        side = []
        for j in range(2):
            c = tuple(float(r[f'c{j}_{l}']) for l in range(1, 5))
            t = float(r[f'tau{j}_us'])
            key = (j, c, t)
            if key not in curves:
                rho = np.array([10.23, 176.45, 21.62, 6.91])/(1+np.array(c))
                curves[key] = np.stack([s.predict(rho, [4., 16., 40.-2*j], t)[:20] for s in engines])
            side.append(curves[key])
        signed = int(r['gain_sign'])*.005
        diff = (np.log(side[1]/side[0])+math.log1p(-signed)-math.log1p(signed))/sd
        vec += w*diff
        results.append(dict(index=i, weight=w, area_norm=np.linalg.norm(diff[0]),
                            wire_norm=np.linalg.norm(diff[1]), diff_norm=np.linalg.norm(diff[0]-diff[1])))
        print(i, results[-1], flush=True)
    lengths = np.linalg.norm(vec, axis=1)
    results.append(dict(index='barycentre', weight=1., area_norm=lengths[0],
                        wire_norm=lengths[1], diff_norm=np.linalg.norm(vec[0]-vec[1])))
    print(results[-1], 'powers', [float(ndtr(d-ndtri(.95))) for d in lengths], flush=True)
    with (OUT/'linear_wire.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=results[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    run()
