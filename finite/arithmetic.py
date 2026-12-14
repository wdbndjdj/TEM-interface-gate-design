"""Basic disk arithmetic for the finite TEM quadrature.

Only real binary64 +, -, *, /, sqrt, and their complex combinations are
needed. Error bounds use conservative analytic allowances, see THEORY.md.
"""
from functools import lru_cache
from math import factorial
import numpy as np

U=2.0**-53
N=13
L=2.6
PAD=1.+2.**-36

def check(condition,msg='Numerical enclosure failed'):
    if not np.all(condition):
        raise ArithmeticError(msg)

def up(x):
    # Used for nonnegative, well-conditioned radius expressions only.
    return x*PAD+1.e-135

def mag(x):
    if np.iscomplexobj(x):
        return np.sqrt(x.real*x.real+x.imag*x.imag)
    return np.abs(x)

def disk(x):
    return x if isinstance(x,Ball) else Ball(x)

class Ball:
    __array_priority__=1000
    def __init__(self,c,r=0.):
        self.c=np.asarray(c)
        self.r=np.broadcast_to(np.asarray(r),self.c.shape)
    def __getitem__(self,j):
        return Ball(self.c[j],self.r[j])
    def __neg__(self):
        return Ball(-self.c,self.r)
    def __add__(self,y):
        y=disk(y)
        z=self.c+y.c
        return Ball(z,up(self.r+y.r+2*U*mag(z)))
    __radd__=__add__
    def __sub__(self,y):
        return self+(-y if isinstance(y,Ball) else -np.asarray(y))
    def __rsub__(self,y):
        return (-self)+y
    def __mul__(self,y):
        y=disk(y)
        z=self.c*y.c
        r=(self.r*(mag(y.c)+y.r)+mag(self.c)*y.r)+4*U*mag(z)
        return Ball(z,up(r))
    __rmul__=__mul__
    def __truediv__(self,y):
        y=disk(y)
        m=mag(y.c)
        check((m>1.e-30)&(y.r<.01*m),'Denominator')
        if np.iscomplexobj(y.c):
            z=(self.c*np.conjugate(y.c))*(1./(y.c.real*y.c.real+y.c.imag*y.c.imag))
        else:
            z=self.c*(1./y.c)
        b=mag(z)
        r=(self.r+(1.+14*U)*b*y.r)/(m-y.r)+14*U*b
        return Ball(z,up(r))
    def __rtruediv__(self,y):
        return disk(y)/self
    def sqrt(self):
        check((self.c>1.e-25)&(self.r<.01*self.c),'Square root')
        z=np.sqrt(self.c)
        return Ball(z,up(self.r/(1.99*z)+2*U*z))
    def total(self,axis):
        n=self.c.shape[axis]
        check(n<=1000,'Sum length')
        return Ball(self.c.sum(axis=axis),up((self.r+2*n*U*mag(self.c)).sum(axis=axis)))
    def absmax(self):
        return up(mag(self.c)+self.r)

def cosines():
    # Cos(j*pi/12), 0 <= j <= 12. Exact radicals, rounded here.
    a,b,c=np.sqrt(np.array([2.,3.,6.]))
    h=np.array([1.,(c+a)*.25,b*.5,a*.5,.5,(c-a)*.25])
    return np.r_[h,0.,-h[::-1]]

def dct_matrix():
    a=cosines()
    k=np.multiply.outer(np.arange(13),np.arange(13))%24
    D=a[np.minimum(k,24-k)]/6.
    D[:,[0,-1]]*=.5
    D[[0,-1],:]*=.5
    return D

def transform(x,M,d):
    """Apply M to each of d leading dimensions; never transform output channels."""
    for j in range(d):
        x=np.moveaxis(np.tensordot(M,x,axes=(1,j)),0,j)
    return x

def power(x,n):
    y=1.
    for _ in range(n):
        y=y*x
    return y

def analytic_tail(d,rho):
    return up(4*d/(power(rho,13)*(1.-1./rho))*power((rho+1.)/(rho-1.),d-1))

@lru_cache(None)
def exp_tables():
    """Bounds at half-integers from 0 to 50 using exact integer series."""
    n=256
    den=(2**n)*factorial(n)
    check(2*50**(n+1)*10**68 < factorial(n+1))
    exp=[];phase=[]
    for x in range(101):
        term=den
        acc=[0,0,0,0]
        for j in range(n+1):
            acc[j%4]+=term
            if j<n:
                # (-x/2)**(j+1)/(j+1)! in the common denominator.
                term=-(term*x)//(2*(j+1))
        exp.append(sum(acc)/den)
        phase.append(complex((acc[0]-acc[2])/den,(acc[1]-acc[3])/den))
    return np.array(exp),np.array(phase)

def decay(p):
    """Disk enclosing exp(-p) for Re p, Im p nonnegative."""
    check((p.c.real>=0)&(p.c.imag>=0)&(p.c.imag<=p.c.real*1.0001))
    check(p.r<1.e-7)
    a,b=exp_tables()
    skip=p.c.real>50.
    x=np.where(skip,0.,p.c.real)
    y=np.where(skip,0.,p.c.imag)
    m=np.floor(2*x+.5).astype(int)
    n=np.floor(2*y+.5).astype(int)
    check((m<=100)&(n<=100))
    h=(x-.5*m)+1j*(y-.5*n)
    check(mag(h)<=.355)
    c=1.
    for j in range(18,0,-1):
        c=1.-(h*c)*(1./j)
    v=np.where(skip,0.j,c*(a[m]*b[n]))
    return Ball(v,up(2.1e-22+(1.000001*p.r+32*U)*mag(v)))
