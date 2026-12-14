"""Conservative exact-rational budgets for finite quadrature computations.

The scalar bounds assume correctly rounded binary64 +, -, *, /, sqrt and
ordinary (possibly fused or reassociated) dot products. They supplement
the operation-level error argument in the text. They do not inspect
the runtime's hardware or compiler. Run with Python's standard library.
"""
from fractions import Fraction as F
from math import factorial
import json

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
u=F(1,2**53)
q=1+u
def g(n):
    assert n*u<1
    return n*u/(1-n*u)

def budget(extended=False):
    # Factor sqrt(2) for complex multiplication, using sqrt(2) < 1.42.
    assert F('1.42')*g(2)<3*u
    div=(1+3*u)*q*q/(1-g(2))-1
    assert div<8*u
    # Bounding final rational fraction numerator and denominator perturbations.
    assert (1+3*u)*q-1<5*u
    assert q*(1+g(2))/(1-g(2))-1<6*u
    assert g(2*128+2*201+1)<700*u
    assert g(2*56)<128*u
    # Except for the long residual coefficient sum, scalar upper estimates
    # have short nonnegative summations. PAD also allows 4096 accumulated u.
    assert (1+F(1,2**36))*(1-g(4096))>1
    assert F('1.000000001')*(1-g(13**5))>1

    # Error for the complex exponential with half-unit range reduction.
    # 18 terms past the constant in the Horner scheme.
    # |h| <= .356 and exp(.356)<1.43. Bound by termwise positive series.
    x=F('.356')
    assert sum(x**j/factorial(j) for j in range(10))+2*x**10/factorial(10)<F('1.43')
    assert 2*50**257*10**68<factorial(257)
    assert F('1.43')**2*x**19/factorial(19)<F(1,10**24)
    # The complex multiply, reciprocal, real scale, and sum together.
    fac=(1+3*u)*q**3
    b=1
    eps=0
    for j in range(18,0,-1):
        eps=u+(fac-1)*(x/j)*b+fac*(x/j)*eps
        b=1+x/j*b
    relative=eps*F('1.43')+F(1,10**24)
    # Up to 2u to allow rounding of the reduced argument, <2u for
    # each table element, 3u per complex product, and final normalisation.
    normalised=(1+relative)*(1+2*u)**3*(1+3*u)**2-1
    assert normalised/(1-normalised)<24*u
    assert (1+24*u)/(1-F('0.0000001'))<F('1.000001')

    # Each cosine is accurate to 4u absolute, hence both half shifts
    # (1 +/- z)/2 to 4u absolute. Exact row-sum perturbation for
    # nonnegative degree-4 products is at most (1+8u)^4 - 1.
    row=(1+8*u)**4*(1+g(8))
    p_error=F('.25' if extended else '.22')*(q*(row*(1+g(10)))**5-1)
    # Exponential and comparison ratio, with a factor 11 from the code's
    # checked value < 10 of the absolute-coefficient bound.
    exp_tail=2*F('.251' if extended else '.221')**19/factorial(19)
    exp_error=2*(p_error+g(18*4))+exp_tail
    vals_error=11*((1+g(26))*(1+4*u)**12*(1+g(56*2))*q-1)
    residual_error=vals_error+exp_error+4*u
    assert residual_error<F('2.e-12')
    # Absolute DCT-I row sum <= 2. A product of 5 such transforms
    # amplifies coefficient perturbations, not the number of grid points.
    dct_row=2*(1+4*u)*q
    coefficient_error=F('1.e-5' if extended else '1.e-6')*((dct_row*(1+g(26)))**5-2**5)
    assert coefficient_error<F('3.e-17' if extended else '3.e-18')
    return dict(complex_division_in_u=float(div/u),
                reduced_exponential_in_u=float(normalised/(1-normalised)/u),
                node_error=float(residual_error),
                coefficient_error=float(coefficient_error))

if __name__=='__main__':
    print(json.dumps(budget(),indent=2))
