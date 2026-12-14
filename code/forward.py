"""Layered, quasistatic offset square loops on the air-earth interface.
Outputs are -dBz/dt per unit current, averaged over a horizontal receiver.
Positive time refers to the start of the final turn-off in the waveform file.
"""
from pathlib import Path
import csv
from functools import lru_cache
import numpy as np
import libdlf
from scipy.special import gammainc,j0,roots_legendre
from scipy.interpolate import make_interp_spline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
OUT = ROOT/'results'
MU = 4.e-7*np.pi
GATES = np.loadtxt(DATA/'Gate_times.txt')
PULSE = np.loadtxt(DATA/'Waveform.txt').ravel()
assert int(PULSE[0])*4+1==len(PULSE)
PULSE = PULSE[1:].reshape(-1,4)


def table(name,rows):
    path=OUT/name
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def gauss(n,lo,hi):
    x,w=roots_legendre(n)
    return lo+(hi-lo)*.5*(x+1),w*(hi-lo)*.5


def area_axis(tx,rx,n):
    """Distribution of x_T-x_R for two uniform intervals."""
    assert tx>=rx>0
    a,b=(tx-rx)/2,(tx+rx)/2
    x,w=zip(*(gauss(n,*v) for v in ((-b,-a),(-a,a),(a,b))))
    x,w=np.concatenate(x),np.concatenate(w)
    w*=np.minimum(rx,b-np.abs(x))/(tx*rx)
    assert abs(w.sum()-1)<1e-10
    return x,w


def footprints(tx,rx,offset,n):
    x,w=area_axis(tx,rx,n)
    r=np.hypot(offset+x[:,None],x[None,:])
    return r.ravel(),np.outer(w,w).ravel()


def kernel(lam,tx,rx,offset,n=96):
    """Angular Fourier average for axis-aligned squares, offset along x."""
    phi=(np.arange(n)+.5)*(2*np.pi/n)
    arg=lam[:,None]*np.cos(phi)
    arg2=lam[:,None]*np.sin(phi)
    a=np.cos(arg*offset)
    for d in (tx,rx):
        a*=np.sinc(d*arg/(2*np.pi))*np.sinc(d*arg2/(2*np.pi))
    return a.mean(axis=1)


def uniform_step(times,rho,r,w):
    """Vertical dipole response per unit moment, averaged over offsets r."""
    z=r[None,:]**2*MU/(4*rho*times[:,None])
    f=(4/np.sqrt(np.pi))*z**1.5*np.exp(-z)-4.5*gammainc(2.5,z)/z
    return MU/(4*np.pi*times)*((f/r[None,:]**3)@w)


def delta_reflection(k,s,rho,thickness):
    """Compute TE reflection minus reflection of an infinite first layer.
    s = i omega mu. All layers non-magnetic, no displacement current.
    """
    assert len(rho)==len(thickness)+1
    v=1/np.asarray(rho)
    below=np.sqrt(k*k+s*v[-1])
    q=0.
    for j in reversed(range(len(thickness))):
        top=np.sqrt(k*k+s*v[j])
        local=s*(v[j]-v[j+1])/(top+below)**2
        q=(local+q)/(1+local*q)*np.exp(-2*top*thickness[j])
        below=top
    r0=-s*v[0]/(k+below)**2
    return (1-r0*r0)*q/(1+r0*q)


def legendre_k(n,hmin):
    # Split to resolve the small horizontal wavenumbers as well as the
    # exponential decay of the reflection difference at large wavenumbers.
    cut=np.array([0.,.002,.01,.04,.12,.35,1.,2.3,22/hmin])
    cut=np.unique(np.minimum(cut,22/hmin))
    x,w=zip(*(gauss(n,a,b) for a,b in zip(cut,cut[1:])))
    return np.concatenate(x),np.concatenate(w)


def gate_matrix(t,knots,pulse=PULSE,frac=0.,n=10,degree=5):
    """Apply finite source waveform to a log-time spline of t^2.5 F(t)."""
    if frac:
        a,b=gauss(6,-.5,.5)
        mm=gate_matrix((t[:,None]*(1+frac*a)).ravel(),knots,pulse,0.,n,degree)
        return np.einsum('ijk,j->ik',mm.reshape(len(t),len(a),-1),b)
    if pulse is None:
        ages=t[:,None]
        w=np.ones(1)
    else:
        x,w=gauss(n,0.,1.)
        start,end,i0,i1=pulse[pulse[:,2]!=pulse[:,3]].T
        tau=start[:,None]+(end-start)[:,None]*x
        ages=t[:,None]-tau.ravel()
        w=((i0-i1)[:,None]*w).ravel()
    if ages.min()<=0 or ages.min()<knots[0] or ages.max()>knots[-1]:
        raise ValueError("out-of-range time")
    spline=make_interp_spline(np.log(knots),np.eye(len(knots)),k=degree)
    return np.einsum('ijk,ij->ik',spline(np.log(ages)),w[None,:]/ages**2.5)


class Square:
    """Default step-off Green function and reusable convolution matrix."""
    def __init__(self,tx=5.,rx=4.,offset=14.5,nk=16,na=128,nr=4,grid_factor=1,
                 filt="key_201_2012",hmin=4.,times=GATES):
        self.tx=tx
        self.times=np.asarray(times)
        self.filt=filt
        self.hmin=hmin
        self.r,self.w=footprints(tx,rx,offset,nr)
        self.k,kw=legendre_k(nk,hmin)
        self.b=kw*self.k**2*kernel(self.k,tx,rx,offset,na)
        yy,sin,_=getattr(libdlf.fourier,filt)()
        dl=np.median(np.diff(np.log(yy)))/grid_factor
        assert np.max(abs(np.diff(np.log(yy))-dl*grid_factor))<1.e-12
        t0=2.4e-6
        n=int(np.ceil(np.log(.005/t0)/dl))+1
        self.knots=t0*np.exp(dl*np.arange(n))
        freq=yy[0]/t0*np.exp(dl*np.arange(1-n,(len(yy)-1)*grid_factor+1))
        self.s=1j*MU*freq[:,None]
        self.idx=n-1-np.arange(n)[:,None]+grid_factor*np.arange(len(yy))
        assert np.max(abs(freq[self.idx]*self.knots[:,None]/yy-1.))<1.e-10
        self.sin=sin

    @lru_cache(200)
    def matrix(self,delay_us=0.,wave='full',frac=0.,n=10):
        pulse={'full':PULSE,'step':None,'ramp':np.array([[0.,4.e-6,1.,0.]])}[wave]
        return gate_matrix(self.times+delay_us*1.e-6,self.knots,pulse,frac,n)

    @lru_cache(1024)
    def primary(self,rho):
        return uniform_step(self.knots,rho,self.r,self.w)

    def green(self,rho,h):
        assert min(h)>=self.hmin
        term=delta_reflection(self.k,self.s,rho,h)
        sp=term.imag@self.b
        delta=-MU/(2*np.pi**2*self.knots)*(sp[self.idx]@self.sin)
        return (self.primary(float(rho[0]))+delta)*self.tx**2*self.knots**2.5

    def predict(self,rho,h,delay_us=0.,wave='full',frac=0.,n=10):
        return self.matrix(delay_us,wave,frac,n)@self.green(rho,h)


if __name__=='__main__':
    from time import perf_counter
    m=Square()
    rho=np.array([25.,100.,5.])
    h=[5.,55.]
    ref=m.predict(rho,h)
    print("Scale, log-slope and raw median",np.c_[GATES,ref,np.median(
        np.loadtxt(DATA/'output_data.csv',skiprows=1),axis=1)],sep="\n")
    a=perf_counter()
    for j in range(100):
        y=m.predict(rho+np.array([.01*j,0,0]),h)
    print("seconds/curve",(perf_counter()-a)/100)
    for extra in [dict(nk=28,na=384,nr=7),dict(grid_factor=2),
                  dict(filt='wer_201_2018',nk=28,na=320,nr=7)]:
        alt=Square(**extra).predict(rho,h)
        print(extra, np.max(abs(alt/ref-1.)))
