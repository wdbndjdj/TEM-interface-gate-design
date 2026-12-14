"""List all successful designs and supply a noiseless usage example."""
import csv,sys
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
from forward import ROOT,OUT,table
sys.path.insert(0,str(ROOT))
from gates import design,apply,doc,gate_statistic
from decision import predict,field_spec,evaluate
import statistic

def build():
    base=doc('quadratic','gate_subset')
    allids=set(range(1,21))
    optional=sorted(allids-set(base['mandatory']))
    rows=[]
    for size in range(5,-1,-1):
        for omit in combinations(optional,size):
            r=design(omit)
            if not r['attainable']:continue
            p=design(omit,'polynomial')
            assert p['attainable'] and r['rule']==p['rule']
            def fmt(a):return ' '.join(map(str,a))
            rows.append(dict(n_gates=len(r['gate_ids']),retained=fmt(r['gate_ids']),
                       omitted=fmt(omit),verified_rule=r['rule'],used=fmt(r['used']),
                       quadrature_lower=r['power_lower'],quadrature_upper=r.get('all_test_upper',''),
                       polynomial_lower=p['power_lower'],polynomial_upper=p.get('all_test_upper','')))
    assert len(rows)==56 and Counter(r['n_gates'] for r in rows)=={15:2,16:10,17:19,18:17,19:7,20:1}
    table('successful_designs.csv',rows)
    x,y=[predict(field_spec(),h,np.zeros(4),0.)[:20] for h in (0.,2.)]
    obs=[dict(gate=j+1,baseline=a,followup=b) for j,(a,b) in enumerate(zip(x,y))]
    # Reverse the order to test the gate-ID mapping.
    table('synthetic_epochs.csv',obs[::-1])
    a=apply(design(),OUT/'synthetic_epochs.csv')
    with np.load(ROOT/'quadratic/model.npz') as coeff:
        nominal=evaluate(coeff['C'][1],np.zeros(5))
    assert a['reject_stationary_model'] and abs(a['score']-statistic.score(nominal))<1.e-7
    omit=[2,3,4,9,18]
    table('synthetic_epochs_I.csv',[r for r in obs if r['gate'] not in omit])
    b=apply(design(omit),OUT/'synthetic_epochs_I.csv')
    ids=b['gate_ids']
    reference=gate_statistic.score(nominal[np.array(ids)-1],ids)
    assert b['reject_stationary_model'] and abs(b['score']-reference)<1.e-7
    print('Successful designs',len(rows),'Noiseless scores',a['score'],b['score'])

if __name__=='__main__':build()
