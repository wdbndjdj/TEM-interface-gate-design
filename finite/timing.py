"""Enclose the full pulse convolution, including crossings of spline knots."""
from math import comb
import numpy as np
from arithmetic import Ball, U, L, up, check, power

def spans(a):
    """Polynomial coefficients of all log-time B-spline branches.

    Each polynomial has independent variable y = log(time) - left knot.
    """
    knots=a['knots']
    check(np.all(knots[:6]==knots[0]) and np.all(knots[-6:]==knots[-1]))
    check(np.diff(knots[5:-5])>0)
    check(len(knots)==len(a['coeff'])+6)
    i=np.arange(5,len(knots)-6)
    t=Ball(knots)
    d=[]
    for j in range(6):
        b=np.zeros((len(i),6,len(a['d'])))
        b[:,0]=a['coeff'][i-5+j]
        d.append(Ball(b))
    for r in range(1,6):
        for j in reversed(range(r,6)):
            low=t[i-5+j,None,None]
            wi=t[i+1+j-r,None,None]-low
            delta=(d[j]-d[j-1])/wi
            dy=Ball(np.pad(delta.c[:,:-1],((0,0),(1,0),(0,0))),
                    np.pad(delta.r[:,:-1],((0,0),(1,0),(0,0))))
            d[j]=d[j-1]+(t[i,None,None]-low)*delta+dy
    return d[-1]

def timing(a):
    branch=spans(a)
    knots=a['knots'][5:-5]
    lam=a['log_age']
    eps=a['e']
    check((0<eps)&(eps<.02))
    radius=up(eps/(1.-eps))
    check((lam-radius>knots[0]+1.e-10)&(lam+radius<knots[-1]-1.e-10))
    i=np.searchsorted(knots,lam,side='right')-1
    shift=Ball(lam)-knots[i]
    powers=[Ball(np.ones_like(lam))]
    for j in range(5):
        powers.append(powers[-1]*shift)
    # Coefficients of the local branch about log(age), before composing
    # with the log1p of the timing displacement.
    P=[]
    for d in range(6):
        y=Ball(0.)
        for j in range(d,6):
            y=y+branch[i,j]*(comb(j,d)*powers[j-d][...,None])
        P.append(y)
    # Exact scalar recurrences, enclosed by disk arithmetic.
    a0=[Ball(1.)]+[Ball(0.) for j in range(5)]
    weights=Ball(a['W'])
    mid=[];err=[]
    for n in range(13):
        z=Ball(0.)
        for d in range(min(6,n+1)):
            z=z+P[d]*a0[d]
        b=(z*weights[...,None]).total(1)
        mid.append(b.c);err.append(b.r)
        weights=weights*eps
        a0=[(-(n+2.5)*a0[d]+d*a0[d-1])/(n+1) for d in range(6)]
    M=Ball(np.stack(mid),np.stack(err))
    # Analytic remainder of the local Taylor expansion, before summing.
    tail=6*power(2*eps,13)/(1-2*eps)
    remainder=up((sum(p.absmax() for p in P)*
                  (np.abs(a['W'])*tail)[...,None]).sum(axis=1))
    # Use a downward distance bound so that *every* potential crossing
    # contributes to the sum. No actual transition locations are needed.
    dlow=np.abs(lam[...,None]-knots[None,None,1:-1])*(1.-1.e-12)-1.e-14
    row,col,idx=np.where(dlow<=radius[...,None])
    length=up(radius[row,col]-dlow[row,col,idx]+1.e-14)
    weight=up(np.abs(a['W'][row,col])*1.06*power(length,5))
    # Adjacent quintic C4 branches differ by a fifth power, whose
    # multiplier is the difference in the highest-degree coefficients.
    J=branch[1:,5]-branch[:-1,5]
    return M,remainder,(J,row,idx,weight)

def jump_bound(table,egreen,extra):
    J,row,idx,weight=extra
    g=table.reshape(-1,table.shape[-1])
    mg=np.abs(g).max(axis=0)
    dots=np.abs(g@J.c.T).max(axis=0)
    # Bound each contraction before taking its absolute sum. There
    # are 56 time knots. The factor 128 covers dot-product rounding.
    dj=power(L,4)*(dots+(128*U*np.abs(J.c)+J.r)@mg)+J.absmax()@egreen
    return up(np.bincount(row,weights=weight*dj[idx],minlength=20))
