"""Optional construction of the higher-gain witness, separate from verification."""
import sys
from pathlib import Path
import numpy as np
import json
from scipy.optimize import least_squares
from finite_check import ROOT, MODEL
sys.path.insert(0,str(ROOT/'quadratic'))
import search as s

def solve(g=.005242,d='2.487005'):
    C,v,q,z=s.make_model(True)
    q=s.width(g)
    def gap(x):
        return s.evaluate(C[1],x[5:])-s.evaluate(C[0],x[:5])-q*v
    def jac(x):
        return np.column_stack((-s.evaluate(C[0],x[:5],True)[1],s.evaluate(C[1],x[5:],True)[1]))
    sol=least_squares(gap,z.ravel(),bounds=(-1.,1.),jac=jac,gtol=1.e-10,xtol=1.e-13,ftol=1.e-13)
    z=sol.x.reshape(2,5)
    M,D,u,V,_=s.initialize(C,v,q,z)
    grid=s.initial_grid(C,v,q,z,M)
    for turn in range(30):
        A,_,_=s.optimize(grid,u,V)
        updated=False
        for i in (0,1):
            tensor=s.loss_controls(A,i,D,u,V,q,v)
            bound,x0=s.suggest_violation(tensor)
            if bound<7.e-6:
                continue
            x,value=s.local_search(x0,A,i,C,M,v,q,u,V)
            m=s.evaluate(C[i],x[:-1]*2-1)+(1-2*i)*q*v*(.5-x[-1])-M[i]
            grid[i]=np.vstack((grid[i],m))
            updated=True
        if not updated:
            break
    return dict(model_sha256=MODEL,gain=str(g),origin=(M[0]+.5*np.log1p(-g*g)*v).tolist(),
                seed_rows=np.vstack([u,V]).tolist(), A=A.tolist(),
                reference_separation=d,pair_normalized=z.tolist(),epsilon='0.00001',
                steps=turn+1,estimated_distance=np.linalg.norm(gap(sol.x)))

if __name__=='__main__':
    print(json.dumps(solve(),indent=2))
