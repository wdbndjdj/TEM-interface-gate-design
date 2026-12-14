"""Exact checks for the finite TEM quadrature comparison.

Use check_transform(C,v) and check_lebesgue(). The only array operations
on the proofs' coefficients are integer operations. Binary64 input values
are interpreted as the exact dyadic rationals that they represent.
"""
from fractions import Fraction as F
from math import comb, isqrt
import numpy as np


def _check(b):
    if not b:
        raise ArithmeticError('A transform bound failed')


def _up(x, places=15):
    q=10**places
    n=-((-x*q)//1)
    return f'{n//q}.{n%q:0{places}d}'


def _bernstein_to_cheb():
    """Column j expresses B^4_j((1+x)/2) in T_l, scaled by 256."""
    a=np.zeros((5,5),dtype=object)
    for j in range(5):
        # B_j = binom(4,j) (1+x)^j (1-x)^(4-j) / 16.
        for r in range(j+1):
            for s in range(5-j):
                m=r+s
                b=comb(4,j)*comb(j,r)*comb(4-j,s)*(-1)**s
                # x^m = 2^-m sum_t binom(m,t) T_|m-2t|(x).
                for t in range(m+1):
                    a[abs(m-2*t),j]+=b*comb(m,t)*(2**(4-m))
    # Constant preservation and evaluations at the two endpoints.
    _check(list(a.sum(axis=1))==[256,0,0,0,0])
    _check(list(a.sum(axis=0))==[0,0,0,0,256])
    _check(list(np.array([1,-1,1,-1,1],dtype=object)@a)==[256,0,0,0,0])
    return a


def _sum_tensor(x,w):
    for _ in range(5):
        x=np.tensordot(w,x,axes=(0,1))
    return x


def check_transform(C,v,real_limit=F(22,100)):
    """Verify both sides on the five-fold product ellipse of radius 6."""
    _check(C.shape==(2,5,5,5,5,5,20) and v.shape==(20,))
    _check(C.dtype==np.dtype('float64') and v.dtype==np.dtype('float64'))
    dyad=[float(t).as_integer_ratio() for t in np.concatenate([C.ravel(),v])]
    den=max(b for _,b in dyad)
    _check(den&(den-1)==0)
    z=np.array([a*(den//b) for a,b in dyad],dtype=object)
    c=z[:-20].reshape(C.shape)
    u=z[-20:]
    _check(all(t>0 for t in u))

    def ratios(values,scale):
        return [[F(t,r*scale) for t,r in zip(row,u)] for row in values]
    real=ratios(abs(c.reshape(2,-1,20)).max(axis=1),1)
    _check(max(map(max,real))<real_limit)
    zero_weights=np.array([comb(4,j) for j in range(5)],dtype=object)
    centre=ratios(abs(_sum_tensor(c,zero_weights)),16**5)
    p0=max(centre[0])
    # The stationary polynomial at the origin need not vanish exactly.
    _check(p0<F(1,10**10))
    ref_exp_error=p0/(1-p0)

    a=_bernstein_to_cheb()
    for j in range(1,6):
        c=np.moveaxis(np.tensordot(a,c,axes=(1,j)),0,j)
    rho=6
    # |T_j| <= (rho^j+rho^-j)/2 on the closed Bernstein ellipse.
    w=np.array([rho**(4+j)+rho**(4-j) for j in range(5)],dtype=object)
    values=_sum_tensor(abs(c),w)
    ellipse=ratios(values,(256*2*rho**4)**5)
    _check(max(map(max,ellipse))<1)
    return dict(axes=5,rho=rho,
        real_upper_by_side=[_up(max(row)) for row in real],
        ellipse_upper_by_side=[_up(max(row)) for row in ellipse],
        zero_polynomial_log_upper=_up(p0,25),
        zero_polynomial_exp_minus_one_upper=_up(ref_exp_error,25))


def _cos12(m,Q):
    """Return integer c with |c/Q - cos(m*pi/12)| <= 1/Q."""
    m=m%24
    if m>12:
        m=24-m
    if m>6:
        return -_cos12(12-m,Q)
    # Use square roots on a grid 16 times finer than the requested grid.
    roots={i:isqrt(256*Q*Q*i) for i in (2,3,6)}
    z=[64*Q,roots[6]+roots[2],2*roots[3],2*roots[2],
       32*Q,roots[6]-roots[2],0][m]
    # In units of 1/Q the root floors cost <= 2/64 and rounding <= 1/2.
    return (z+32)//64


def check_lebesgue():
    """Bound the norm of interpolation at extrema cos(j*pi/12), 0<=j<=12.

    For w_0=w_12=1/2 and all other w_j=1, the cardinal polynomial is
      l_j(x)=(2/12)*w_j*sum_k w_k cos(j k pi/12) T_k(x).
    Its derivative has |T_k'|<=k^2 on the real interval, including by
    endpoint limits. Therefore sum_j |l_j'|<= 2 sum_k w_k k^2 = 1156.
    The Lebesgue function is even, so a mesh on [0,1] suffices.
    """
    N=16384
    Q=2**48
    w=[1]+[2]*11+[1]   # twice the DCT-I endpoint weight
    h=[[w[j]*w[k]*_cos12(j*k,Q) for k in range(13)] for j in range(13)]
    # The common scale is 24*Q*N^12. Each integer sum is exact.
    top=0
    for j in range(N+1):
        terms=[N**12,j*N**11]
        # T_{k+1} = 2x T_k - T_{k-1}. Store uniform scaling by N^12.
        for k in range(1,12):
            terms.append((2*j*terms[-1])//N-terms[-2])
        top=max(top,sum(abs(sum(a*b for a,b in zip(row,terms))) for row in h))
    # Twice weights have total 24, so 24^2/24=24 bounds the cosine error.
    grid=F(top,24*Q*N**12)+F(24,Q)
    deriv=sum(w[k]*k*k for k in range(13))
    _check(deriv==1156)
    upper=grid+F(deriv,2*N)
    _check(upper<F(26,10))
    return dict(degree=12,mesh_denominator=N,grid_upper=_up(grid),
                derivative_sum_upper=deriv,lebesgue_upper=_up(upper))
