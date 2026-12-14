"""Independent wire/Talbot checks for fixed witnesses near the 80% target.

The two engines are compared on exactly the same cells. Refinement of the
conductivity profile is reported separately in transition_refinement.csv.
"""
import numpy as np
from offset_validation import WireTalbot
from transition import (ThinInterior, PRIMARY, W, V, power, profile,
                        evaluate, save, witnesses)


def run():
    area = ThinInterior()
    wire = WireTalbot()
    shift = 2.
    states, _, _ = witnesses()[shift, PRIMARY]
    rows = []
    for law, width, dz in [('linear_sigma', 5, .25), ('log_sigma', 5, .25),
                           ('log_sigma', 10, .5)]:
        a, wa, da = evaluate(area, 10, states, law, width, dz)
        f = []
        for up, rho, tau, b in states:
            model, h = profile(up, rho, law, width, dz)
            f.append(wire.predict(model, h, tau))
        f = np.stack(f)
        assert f.shape == a.shape and np.all(f > 0.)
        ww = W @ np.log(f[1]/f[0]) + (states[1][3]-states[0][3])*V
        dw = np.linalg.norm(ww)
        row = dict(shift=shift, gain=PRIMARY, law=law, width_m=width, dz_m=dz,
                   d_area=da, d_wire=dw, power_area=power(da), power_wire=power(dw),
                   delta_power=power(dw)-power(da), white_change=np.linalg.norm(ww-wa),
                   max_rel_curve_change=np.max(abs(f/a-1.)))
        rows.append(row)
        print(row, flush=True)
        save('transition_wire.csv', rows)


if __name__ == '__main__':
    run()
