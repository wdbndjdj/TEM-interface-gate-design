"""Optional covariance extension. Keeps the original deterministic certificate.
Run Python -B unknown_covariance.py next to roc_check.py.
"""
from roc_check import F, w, normal, d, e, K, check
check()
A = [[F(x) for x in row] for row in w['A']]
assert A == [list(row) for row in zip(*A)]

def minors(sign,shift):
    (a,b,c),(_,f,g),(_,_,h)=[[sign*A[j][k]+(j==k)*shift
            for k in range(3)] for j in range(3)]
    return a, a*f-b*b, a*f*h+2*b*c*g-a*g*g-f*c*c-h*b*b

def check_covariance():
    assert minors(1,0)[2] < 0 < A[0][0]
    z = F('1.64485362695148')
    assert normal(z)[0] > F('.95')
    h = z+e+F('.003')
    t = [h-e,d-h-e]
    a = [F('1.65'),F('.86')]
    C = [F('.0008'),F('.00048')]
    # P(chi^2_3 > 800) <= 2^(3/2) exp(-200) < 3 / 2^200
    gamma = F(3,2**200)
    assert normal(F(1),False)[1]/2 < F('.121')
    err = []
    for i in range(2):
        r = 1+i
        c = C[i]
        assert min(minors(1-2*i,c)) > 0
        assert 800*c < t[i] < a[i] and t[i] <= 2*K[i]
        q = t[i]-c*(a[i]**2+r)
        err.append(1-normal(q)[0]+F('.121')*2*r*c*c+gamma)
    assert err[0] < F('.04999789')
    assert 1-err[1] > F('.80171444')
    print('Without trace term use threshold',float(h))
    print('Size <=',float(err[0]),'power >=',float(1-err[1]))
    tr = sum(A[j][j] for j in range(3))
    print('Including trace term equivalent threshold (nearest)',float(h+tr))
    print('Threshold increment for existing score (nearest)',float(h+tr-z-e))
if __name__ == '__main__':
    check_covariance()

