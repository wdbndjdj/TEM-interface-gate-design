"""Independent Arb verification of all first 13 timing-series coefficients.
Use same environment and path argument as arb_nodes.py.
"""
from arb_nodes import A,make,upper,build,ctx,np,json
from flint import arb_series as S,arb_mat as Matrix
from bisect import bisect_right
import timing
ctx.cap=13

def basis(knots,index,t):
    # Cox-de Boor basis recursion. All entries of t may be power series.
    prev={index:S(1)}
    for degree in range(1,6):
        cur={}
        for j,x in prev.items():
            low,high=knots[j],knots[j+degree]
            s=x/(high-low)
            cur[j]=cur.get(j,S(0))+s*(t-low)
            cur[j-1]=cur.get(j-1,S(0))+s*(high-t)
        prev=cur
    return prev

def run():
    q=build()
    computed,rem,(J,row,idx,wt)=timing.timing(q)
    knots=list(map(make,q['knots']))
    coeff=Matrix([list(map(make,v)) for v in q['coeff']])
    n=56
    counts={}
    for j,(r,k) in enumerate(zip(row,idx)):
        key=(int(r),int(k+6))
        counts[key]=counts.get(key,A(0))+make(wt[j])
    risks={}
    true_crossings=0
    # Jump in each spline's highest-order coefficient using basis recursion.
    highest=[]
    for k in range(5,n):
        x=basis(knots,k,S([knots[k],1]))
        highest.append([x.get(j,S(0))[5] for j in range(n)])
    high=Matrix(highest)*coeff
    ratios=[]
    for k,j in np.ndindex(J.c.shape):
        err=abs(high[k+1,j]-high[k,j]-make(J.c[k,j]))
        rad=make(J.r[k,j])
        assert err<rad,(k,j,err,rad)
        ratios.append(upper(err/rad))
    ratio=0.
    for gate in range(20):
        accum=[S(0)]*n
        for x,b,w in zip(q['log_age'][gate],q['e'][gate],q['W'][gate]):
            span=bisect_right(q['knots'],x)-1
            lam,e,weight=map(make,(x,b,w))
            age=S([1,e])
            argument=age.log()+lam
            multiplier=(age**A('-2.5'))*weight
            for i,a in basis(knots,span,argument).items():
                accum[i]+=a*multiplier
            lo=lam+(1-e).log()
            hi=lam+(1+e).log()
            assert lo>knots[5] and hi<knots[n]
            assert lo>knots[span-1] and hi<knots[span+2]
            for j in [span,span+1]:
                if j==5 or j==n: continue
                if lo<knots[j]<hi:
                    true_crossings+=1
                    assert lam!=knots[j]
                    halfwidth=knots[j]-lo if lam>knots[j] else hi-knots[j]
                    extra=abs(weight)*halfwidth**5*(1-e)**A('-2.5')
                    risks[gate,j]=risks.get((gate,j),A(0))+extra
                else:
                    assert hi<knots[j] or lo>knots[j]
        result=Matrix([[a[k] for a in accum] for k in range(13)])*coeff
        for j,k in np.ndindex(13,n):
            centre=make(computed.c[j,gate,k])
            rad=make(computed.r[j,gate,k])
            err=abs(result[j,k]-centre)
            assert err<rad,(j,gate,k,err,rad)
            ratio=max(ratio,upper(err/rad))
    assert all(v<counts.get(k,A(0)) for k,v in risks.items())
    return dict(precision=ctx.prec,n_entries=computed.c.size,max_ratio=ratio,
                jump_coefficients=J.c.size,jump_ratio=max(ratios),
                actual_crossings=true_crossings,bound_candidates=len(row),
                max_weight_ratio=max(upper(v/counts[k]) for k,v in risks.items()))
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
