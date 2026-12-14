"""Counterexample to transferring the auxiliary loss bound verbatim.
This numerical check does not refute the probability conclusion itself.
"""
from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"code"))
import numpy as np
from decision import Design, field_spec, whitening, evaluate, predict
from forward import Square
here=Path(__file__).resolve().parent
data=here if (here/'model.npz').exists() else here.parents[1]/'research'/'quadratic'
doc=json.loads((data/'witness.json').read_text())
C=np.load(data/'model.npz')['C']
rows=[]
for a in np.asarray(doc['seed_rows']):
    for r in rows:
        a=a-(a@r)*r
    rows.append(a/np.linalg.norm(a))
u=rows[0]
V=np.stack(rows[1:])
A=np.asarray(doc['A'])
origin=np.asarray(doc['origin'])
ind,W,v=whitening(Design())
spec=field_spec()
x=np.array([.4344542,1.,1.,-1.,-1.])
b=np.log1p(-.005)
modes=[None,dict(),dict(nk=24,na=256,nr=6,grid_factor=2),
       dict(filt='wer_201_2018',nk=24,na=256,nr=6)]
for op in modes:
    if op is None:
        m=evaluate(C[1],x)
    else:
        s=Square(**op)
        base=predict(spec,0,np.zeros(4),0,s)
        m=W@np.log(predict(spec,2,x[:-1]*.1,x[-1]*.1,s)[ind]/base[ind])
    y=m+b*v-origin
    w=V@y
    loss=2.49695-u@y+w@A@w+.6*(4*np.linalg.norm(A@w)**2+2*np.linalg.norm(A)**2)
    print('Polynomial' if op is None else ('Direct',op),loss)
    if (loss>1.e-5)!=(op is not None):
        raise ArithmeticError('Expected loss comparison did not reproduce')
