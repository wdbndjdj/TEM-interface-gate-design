"""Choose a verified rule for a prespecified gate subset in the 2 m experiment.

Example: python -B gates.py --omit 2 3 4 9 18
Optional --epochs CSV has columns gate,baseline,followup, one row per retained
gate. Amplitudes must be positive. The design must be fixed before seeing data.
No dates are inferred. Scores assume background A and the noise model in the
paper. This is not a calibrated field instrument or a displacement estimator.
"""
from pathlib import Path
from argparse import ArgumentParser
import csv,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
Q=ROOT/'quadratic'
sys.path.insert(0,str(Q))
import gate_statistic,statistic

def doc(folder,name):
    return json.loads((ROOT/folder/(name+'.json')).read_text(encoding='utf8'))

def design(omit=(),model='quadrature'):
    omitted=set(omit)
    if len(omitted)!=len(omit) or not omitted<=gate_statistic.ALL:
        raise ValueError("Omissions must be distinct gate numbers in 1,...,20.")
    if model not in ('quadrature','polynomial'):
        raise ValueError('Unknown experiment')
    ids=sorted(gate_statistic.ALL-omitted)
    subset=doc('quadratic','gate_subset')
    finite=model=='quadrature'
    points=doc('finite','finite_pairs')
    bounds=doc('results','implications') if finite else None
    result=dict(experiment=model,gate_ids=ids,omitted=sorted(omitted),
                size_limit=.05,power_target=.8,rise_m=2,gain_half_range=.005)
    name=gate_statistic.select(ids)
    if name is None:
        cases=points['excluded'] if finite else subset['exclusions']['excluded_by']
        ban,cap=('omitted','power_upper') if finite else ('missing','all_test_power_upper')
        rec=min((r for r in cases if set(r[ban])<=omitted),key=lambda r:float(r[cap]))
        result.update(attainable=False,forbidden_omission=rec[ban],
                      exclusion_pair=rec['pair'],all_test_upper=rec[cap])
        if set(range(1,7))<=omitted:
            result.update(forbidden_omission=list(range(1,7)),exclusion_pair='early-deletion example',
                          all_test_upper=points['early_deleted']['power_upper'] if finite else
                          doc('quadratic','gate_design')['early_gates']['all_test_power_upper_7_to_20'])
        return result
    if not omitted:
        name='all_20'
        keep=ids
        if finite:
            low,up=bounds['full_power_interval'][0],points['all_20']['power_upper']
        else:
            cert=doc('quadratic','certificate')
            low,up=cert['probabilities']['polynomial']['power_lower'],cert['pair']['power_upper']
    else:
        r=next(a for a in subset['minimal_designs'] if a['name']==name)
        keep=r['gates']
        if finite:
            low,up=bounds['minimal_power_intervals'][name][0],points['minimal'][name]['power_upper']
        else:
            low,up=r['power_lower'],r['all_test_power_upper']
    result.update(attainable=True,rule=name,used=keep,power_lower=low,
                  threshold='1.64511362695148' if finite else '1.64486362695148')
    if ids==keep:
        result['all_test_upper']=up
    else:
        result['ignored_extra_gates']=sorted(set(ids)-set(keep))
    return result

def apply(d,f):
    if not d['attainable']:raise ValueError('No certified rule meets the target on these gates.')
    with Path(f).open(encoding='utf-8-sig',newline='') as inp:
        rows=list(csv.DictReader(inp))
    ids=[int(r['gate']) for r in rows]
    if sorted(ids)!=d['gate_ids']:raise ValueError('CSV gate IDs do not match the specified design.')
    data=np.array([[float(r[k]) for k in ('baseline','followup')] for r in rows])
    if not (np.all(np.isfinite(data)) and np.all(data>0)):
        raise ValueError('Both epochs require finite positive amplitudes.')
    with np.load(Q/'model.npz',allow_pickle=False) as m:v=m['v']
    x=(np.log(data[:,1])-np.log(data[:,0]))*v[np.array(ids)-1]
    t=statistic.score(x[np.argsort(ids)]) if d['rule']=='all_20' else gate_statistic.score(x,ids)
    d.update(score=float(t),reject_stationary_model=bool(t>float(d['threshold'])))
    return d

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--omit',type=int,nargs='*',default=[])
    ap.add_argument('--model',choices=['polynomial','quadrature'],default='quadrature')
    ap.add_argument('--epochs',type=Path)
    args=ap.parse_args()
    try:
        d=design(args.omit,args.model)
        if args.epochs:d=apply(d,args.epochs)
        print(json.dumps(d,indent=2,allow_nan=False))
    except (ValueError,OSError,KeyError) as err:
        ap.error(str(err))
