"""Independent spot check by complex ball arithmetic in the admittance form.
Uses python-flint 0.9.0 and NumPy. No claim of global coverage by spot checks.
Usage: python -B arb_nodes.py [folder-with-quadrature.npz]
Without a path, place this script alongside quadrature.npz.
"""
from pathlib import Path
import sys, itertools, json
import numpy as np

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('The numerical comparison needs assertions enabled.')
from flint import arb as A, acb as Z, ctx
ctx.prec=192
ctx.threads=1
folder=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
sys.path.insert(0,str(folder))
def make(x):
    r=A(float(x))
    assert r.is_exact()
    return r

def build():
    with np.load(folder/'quadrature.npz',allow_pickle=False) as f:
        return dict(f)

def independent(q,indices):
    w=[1+(A(i)/12).cos_pi()/10 for i in indices]
    return green_values(q,w)

def green_values(q,w,sides=(0,1),rise=2):
    # All comparisons use the frozen binary64 constants as exact rationals.
    sigma=[f/make(r) for f,r in zip(w,q['rho'])]
    k=list(map(make,q['k']))
    kk=[u*u for u in k]
    bw=list(map(make,q['b']))
    time=list(map(make,q['sin']))
    footprint=list(map(make,q['foot']))
    half=[]
    # Lower incomplete gamma evaluated via erf, not the Green code's series.
    cp=A.pi().sqrt()*3/4
    hf=make(q['H'])*w[0]*w[0].sqrt()
    for zz in q['z']:
        val=A(0)
        for x,weight in zip(zz,footprint):
            t=make(x)*w[0]
            s=t.sqrt()
            decay=(-t).exp()
            gamma=cp*s.erf()-(t+A(3)/2)*s*decay
            val+=weight*(4*decay-6*gamma/(t*t*s))
        half.append(hf*val)
    # Full admittance recursion. Avoid merged reflection coefficients.
    spectra=[[],[]]
    for f in q['omega_mu']:
        inc=[Z(0,make(f)*a) for a in sigma]
        acc=[A(0),A(0)]
        for kj,k2,r in zip(k,kk,bw):
            p=[(v+k2).sqrt() for v in inc]
            g=(kj-p[0])/(kj+p[0])
            T=[(p[i]*h).tanh() for i,h in enumerate((4,16))]
            for side in sides:
                z=p[-1]
                for j in (2,1,0):
                    t=(p[2]*(40-rise*side)).tanh() if j==2 else T[j]
                    z=p[j]*(z+p[j]*t)/(p[j]+z*t)
                delta=(kj-z)/(kj+z)-g
                acc[side]+=r*delta.imag
        for j in sides:
            spectra[j].append(acc[j])
    return [[h+make(d)*sum(s[int(i)]*b for i,b in zip(index,time))
             for h,index,d in zip(half,q['idx'],q['d'])] for s in (spectra[j] for j in sides)]

def upper(x):
    return np.nextafter(float(x.upper()),np.inf)

def run():
    q=build()
    import green
    setup=green.inputs(q)
    tables=[dict(zip(('table','err'),green.nodes(q,setup,side))) for side in (0,1)]
    pts=[(6,)*4,(1,5,8,11),(10,11,1,2),(3,9,7,4)]
    pts+=list(itertools.product([0,12],repeat=4))
    stats=[]
    for indices in pts:
        vals=independent(q,indices)
        for side,t in enumerate(tables):
            x=t['table'][indices]
            v=vals[side]
            errors=[abs(a-make(b)) for a,b in zip(v,x)]
            bounds=list(map(make,t['err']))
            assert all(a<b for a,b in zip(errors,bounds))
            stats.append(dict(side=side,ix=indices,max_abs=max(map(upper,errors)),
                max_ratio=max(upper(a/b) for a,b in zip(errors,bounds)),
                max_radius=max(upper(a.rad()) for a in v)))
    return dict(precision_bits=ctx.prec,grid_points_counted_by_side=len(stats),
                green_comparisons=len(stats)*56,records=stats,
                max_ratio=max(row['max_ratio'] for row in stats),
                max_radius=max(row['max_radius'] for row in stats))
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
