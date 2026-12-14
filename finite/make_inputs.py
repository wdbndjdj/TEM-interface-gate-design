"""Reconstruct the real-arithmetic quadrature constants from the TEM code.

The proof uses the distributed arrays, not a requirement that regeneration
be bit-for-bit identical across platforms. Run with --write to create a new
file in a working copy. Without --write, report differences only.
"""
from pathlib import Path
import argparse
import sys
import numpy as np
from scipy.interpolate import make_interp_spline

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent if (HERE.parent/'code').is_dir() else HERE.parents[1]/'research'
sys.path.insert(0,str(ROOT/'code'))
from forward import Square, gauss, PULSE, GATES, MU
from decision import FIELD_RHO

def inputs():
    a=Square()
    x,w=gauss(10,0.,1.)
    start,end,i0,i1=PULSE[PULSE[:,2]!=PULSE[:,3]].T
    tau=start[:,None]+(end-start)[:,None]*x
    ages=GATES[:20,None]-tau.ravel()
    weights=((i0-i1)[:,None]*w).ravel()
    spline=make_interp_spline(np.log(a.knots),np.eye(len(a.knots)),k=5)
    return dict(
        k=a.k,omega_mu=a.s.imag.ravel(),b=a.b,sin=a.sin,idx=a.idx,
        rho=np.asarray(FIELD_RHO),foot=a.w,
        H=np.array(MU*a.tx**2/(4*np.pi*np.sqrt(np.pi))*(MU/(4*FIELD_RHO[0]))**1.5),
        z=a.r[None,:]**2*MU/(4*a.knots[:,None]*FIELD_RHO[0]),
        d=-MU*a.tx**2/(2*np.pi**2)*a.knots**1.5,
        W=weights[None,:]*ages**(-2.5),
        log_age=np.log(ages),e=1.e-7/ages,
        knots=spline.t,coeff=spline.c)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true')
    opts=ap.parse_args()
    a=inputs()
    f=HERE/'quadrature.npz'
    if opts.write:
        np.savez_compressed(f,**a)
        print('Wrote',f.name)
    else:
        with np.load(f,allow_pickle=False) as doc:
            assert sorted(doc)==sorted(a)
            for key,val in a.items():
                print(key,'match' if np.array_equal(val,doc[key]) else
                      f'max absolute difference {np.max(np.abs(val-doc[key])):.4g}')
