"""Two short, directly reproducible certificates for 2 m of uplift."""
from pathlib import Path
import csv
import math
import numpy as np
from scipy.special import ndtri, ndtr
from forward import Square
from offset_validation import WireTalbot


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent/'data'/'Waveform.txt').is_file() else HERE.parents[1]/'research'
OUT = ROOT/'results' if HERE == ROOT/'code' else HERE


def run():
    with (ROOT/'results'/'main.csv').open(encoding='utf-8', newline='') as fp:
        rows = {float(r['gain']):r for r in csv.DictReader(fp) if float(r['shift']) == 2.}
    sd = np.sqrt(2)*np.median(np.loadtxt(ROOT/'data'/'output_uncertainty.csv', skiprows=1)[:20], axis=1)
    rho = np.array([10.23, 176.45, 21.62, 6.91])
    def state(g,j):
        return np.array([float(rows[g][f'c{j}_{k}']) for k in range(1,5)] +
                        [float(rows[g][f'tau{j}_us'])])
    # Interpolate nuisance coordinates, never response vectors or powers.
    pair = [[(1., .94*state(.005,j)+.06*state(.01,j))] for j in (0,1)]
    # A five-state alternative to the full 2 m linear certificate. The two
    # sides have independent convex weights. Parameter rounding and grouping
    # are harmless because every state is re-evaluated with the forward model.
    short = [
        [(.39495, [-.1,-.1,-.1,.1,.1]), (.60505, [.1,-.1,.1,-.1,-.03281])],
        [(.24620, [.1,.1,-.05488,-.1,-.1]), (.23307,[.1,.1,-.05488,-.1,.1]),
         (.52073, [-.08936,.1,.03994,-.1,-.1])]]
    result = []
    for key, states, g in [('single_pair', pair, .0053), ('halfspace',short,.005)]:
        vectors = []
        for engine in [Square(), WireTalbot()]:
            delta = np.zeros(20)
            for j, block in enumerate(states):
                if min(w for w,_ in block)<0 or abs(math.fsum(w for w,_ in block)-1.)>1e-14:
                    raise ValueError('Invalid weights')
                for weight, x in block:
                    if np.max(np.abs(x))>.1:
                        raise ValueError('Invalid state')
                    y = engine.predict(rho/(1.+np.asarray(x[:4])), [4., 16., 40.-2*j], x[4])[:20]
                    delta += (2*j-1)*weight*np.log(y)
            vectors.append((delta + math.log1p(-g)-math.log1p(g))/sd)
        d, d_wire = np.linalg.norm(vectors, axis=1)
        result.append(dict(certificate=key,shift=2.,gain=g,area_d=d,wire_d=d_wire,
                      vector_difference=np.linalg.norm(vectors[0]-vectors[1]),
                      area_cap=ndtr(d-ndtri(.95)),wire_cap=ndtr(d_wire-ndtri(.95))))
        print(result[-1], flush=True)
    with (OUT/'linear_short.csv').open('w', encoding='utf-8', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=result[0], lineterminator='\n')
        w.writeheader()
        w.writerows(result)


if __name__ == '__main__':
    run()
