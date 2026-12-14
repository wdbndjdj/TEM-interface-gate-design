"""Stress the frozen nonlinear rule at fixed, feasible means.
The bivariate blocks refer to one axial and three transverse coordinates.
The first four-coordinate covariance is given by compressing the full
20-gate correlation matrix. No retraining or threshold changes.
"""
import numpy as np
from scipy.special import roots_hermitenorm,ndtr
from holdout import constants
from forward import OUT,table
from decision import evaluate,field_spec,Design,whitening,predict
from itertools import product
from pathlib import Path
import csv
from functools import lru_cache


@lru_cache(8)
def nodes(n):
    z,w=roots_hermitenorm(n)
    w/=np.sqrt(2*np.pi)
    e=np.stack(np.meshgrid(z,z,z),axis=-1).reshape(-1,3)
    weights=np.prod(np.meshgrid(w,w,w),axis=0).ravel()
    return e,weights


def probability(coordinates,mat,C,n=12,threshold=1.64486362695148):
    z,w=nodes(n)
    L=np.linalg.cholesky(C[1:,1:])
    regression=np.linalg.solve(L,C[1:,0])
    sd=np.sqrt(C[0,0]-regression@regression)
    scores=z@regression
    a=coordinates[:,1:]
    y=z@L.T
    # Conditional expectation of the indicator, integrated over three normals.
    start=coordinates[:,0]+np.trace(mat)-np.einsum('ij,ij->i',a@mat,a)-threshold
    main=scores-np.einsum('ij,ij->i',y@mat,y)
    return np.asarray([ndtr((r+main-2*y@t)/sd)@w for r,t in zip(start,a@mat)])


def main():
    C,v,U,par=constants()
    o=np.array(par['origin'])
    A=np.array(par['A'])
    a=np.arange(20)
    scenarios=[('base',1,0.),('sd_80',.8,0.),('sd_120',1.2,0.),
               ('AR_50',1,.50),('AR_20',1,.20),('AR_minus30',1,-.30)]
    checks=[];summary=[]
    for i in range(2):
        # Include the proposed near pair as well as every corner and inner mixtures.
        points=[np.array(par['pair_normalized'][i])]
        points+=list(np.array(list(product((-1.,1.),repeat=5))))
        with (OUT/'mixtures.csv').open() as f:
            for r in csv.DictReader(f):
                if float(r['shift'])==2. and float(r['gain'])==.005:
                    pts=[float(r[f'c{i}_{j}']) for j in range(1,5)]+[float(r[f'tau{i}_us'])]
                    points.append(10*np.array(pts))
        b=[np.log1p(.005),np.log1p(-.005)]
        if i==1:b.reverse()
        vals=np.array([U@(evaluate(C[i],p)+gain*v-o) for p in points for gain in b])
        for name,sd,rho in scenarios:
            S=sd**2*(rho**abs(a[:,None]-a[None,:]))
            q=U@S@U.T
            p1=probability(vals,A,q,n=12)
            p2=probability(vals,A,q,n=20)
            idx=int(np.argmin(p2) if i==1 else np.argmax(p2))
            summary.append(dict(side=i,scenario=name,sd=sd,rho=rho,n=len(p2),
                    endpoint_rejection=p2[0],extreme=p2[idx],row0=idx,
                    max_quadrature_diff=max(abs(p2-p1))))
            for j,x in enumerate(p2):
                row=dict(side=i,scenario=name,testpoint0=j,loggain=b[j%2],probability=x)
                row.update({f'z{k+1}':p for k,p in enumerate(points[j//2])})
                checks.append(row)
    table('noise_points.csv',checks)
    table('noise_summary.csv',summary)
    for row in summary:print(row['side'],row['scenario'],row['endpoint_rejection'],row['extreme'],row['max_quadrature_diff'])


if __name__=='__main__':main()
