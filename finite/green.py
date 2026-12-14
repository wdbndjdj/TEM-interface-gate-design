"""Conductivity-node enclosures for the layered, finite TEM quadrature."""
from math import factorial
import numpy as np
from arithmetic import Ball, U, L, up, mag, check, cosines, decay, analytic_tail

def first_layer(a,factor):
    # f(y) = sum (4 - 12/(2j+5)) (-y)^j/j!
    z=factor[:,None,None]*a['z']
    # The more conductive surface in sweep D requires a longer series.
    limit,n=(6,60) if np.all(z.absmax()<6.) else (9,84)
    check(z.absmax()<limit)
    check(8*limit**(n+1)*10**34 < factorial(n+1))
    x=Ball(4.)-Ball(12.)/(2*n+5)
    for j in reversed(range(n)):
        x=4.-Ball(12.)/(2*j+5)-z*x/(j+1)
    x=Ball(x.c,up(x.r+1.e-34))
    return (x*a['foot']).total(2)*(a['H']*factor*factor.sqrt())[:,None]

def inputs(a,top=4.):
    # The exact conductivities are (1+x_j/10)/rho_j.
    factor=1.+Ball(cosines(),4*U)/10.
    h=first_layer(a,factor)
    b=(factor[None,:,None,None]/a['rho'][:,None,None,None])*a['omega_mu'][:,None]
    k=a['k'][None,:]
    x=Ball(k)*k
    y=(x*x+b*b).sqrt()
    pr=((y+x)*.5).sqrt()
    pi=b/(2.*pr)
    p=Ball(pr.c+1j*pi.c,up(pr.r+pi.r))
    def reflection(num,den):
        return Ball(1j*num.c,num.r)/(den*den)
    R=reflection(-b[0],k+p[0])
    A=decay((2.*top)*p[0])
    B=R*A
    P=(1.-R*R)*A
    rf=[reflection(b[j,:,None]-b[j+1,None,:],p[j,:,None]+p[j+1,None,:])
        for j in range(3)]
    return h,p,B,P,rf

def bound_fraction(P,r,D0,D1,X,R,centres=None):
    """Enclose P*(r+x)/(D0+D1*x) simultaneously over a block of x.

    X and R bound the modulus of the computed x and its disk radius.
    The 'central' ratio is formed in real arithmetic on the stored centres.
    Error includes deviations of the inputs and arithmetic in imag_fraction.
    """
    M=mag(P.c);m=mag(r.c);A=mag(D0.c);B=mag(D1.c)
    T=m+X
    upper=A+B*X
    lower=A-B*X
    # Some large contrasts defeat the grouped reverse-triangle test.
    # Inspect those entries individually instead of discarding the profile.
    mask=lower<=.1
    if np.any(mask) and centres is not None:
        den=D0.c[mask]+D1.c[mask]*centres[...,mask]
        # For |D0|+|D1|X < 4 this absolute allowance exceeds rounding
        # in the complex product, sum, and modulus by over two orders.
        lower[mask]=mag(den).min(axis=(0,1))-1.e-12
    check((lower>.1)&(upper<4.)&(M<3.)&(T<3.),
          f'Fraction bounds: lower={lower.min()}, upper={upper.max()}, M={M.max()}, T={T.max()}')
    low=.999999*lower
    bound=M*T/low
    dr=(P.r*T+(M+P.r)*(r.r+R))
    ds=(D0.r+D1.r*X+(B+D1.r)*R)
    check(ds<1.e-8)
    mathematical=(dr+bound*ds)/low
    numerical=(8*U*M*T+bound*8*U*upper)/low+12*U*bound
    return up(bound),up(mathematical+numerical)

def imag_fraction(P,r,D0,D1,x):
    num=P*(r+x)
    den=D0+D1*x
    return (num.imag*den.real-num.real*den.imag)/(den.real*den.real+den.imag*den.imag)

def analytic(a):
    # Complex-product ellipses with radius 18, conductivity disk <0.903.
    bound=(20*a['H']*np.abs(a['foot']).sum()+
           10*np.abs(a['d'])*np.abs(a['sin']).sum()*np.abs(a['b']).sum())
    return up(analytic_tail(4,18.)*bound)

def nodes(a,setup,side,middle=16.,bottom=40.,rise=2.):
    h,p,B,P,rf=setup
    n=len(h.c)
    decay2=decay((2.*middle)*p[1])
    q3=decay(float(2*(bottom-rise*side))*p[2])[:,None]*rf[2]
    table=np.zeros((n,n,n,n,len(a['d'])))
    err=np.zeros(len(a['d']))
    y=np.empty(q3.c.shape,dtype=np.complex128)
    W=np.abs(a['b'])
    S=np.abs(a['sin'])
    F=np.abs(a['d'])
    idx=a['idx']
    # Disks through the lower two layers. The final rational expression
    # is evaluated at centres, with a uniform radius for the trailing axes.
    for j in range(n):
        R=np.zeros(y.shape[-2:])
        for l in range(0,n,2):
            block=slice(l,l+2)
            r=rf[1][j,block,None]
            u=q3[block]
            x=decay2[j]*(r+u)/(1.+r*u)
            y[block]=x.c
            R=np.maximum(R,x.r.max(axis=(0,1)))
        X=mag(y).max(axis=(0,1))
        for i in range(n):
            r=rf[0][i,j]
            D0=1.+B[i]*r
            D1=B[i]+r
            size,radius=bound_fraction(P[i],r,D0,D1,X,R,y)
            # Dot products of lengths 128 and 201, followed by scaling.
            # The allowance covers the products, summation and final multiply.
            delta=F*(((radius+700*U*size)@W)[idx]@S)
            total=delta+h.r[i]+2*U*(F*((size@W)[idx]@S)+np.abs(h.c[i]))
            err=np.maximum(err,up(total))
            for l in range(0,n,2):
                block=slice(l,l+2)
                terms=imag_fraction(P.c[i],r.c,D0.c,D1.c,y[block])
                sp=terms@a['b']
                table[i,j,block]=h.c[i]+a['d']*(sp[...,idx]@a['sin'])
    check(np.isfinite(table))
    check(np.isfinite(err))
    return table,err
