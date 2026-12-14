"""Run the computations on an unpacked copy. Network access is not used."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT=Path(__file__).resolve().parent


def run(task):
    args=task.split()
    script=ROOT/args[0]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUTF8='1',PYTHONHASHSEED='0')
    env.pop('PYTHONPATH',None)
    start=perf_counter()
    print("Running",task,flush=True)
    p=subprocess.run([sys.executable,'-B','-u',str(script),*args[1:]],cwd=ROOT,env=env,
                     text=True,encoding='utf-8',capture_output=True)
    if p.returncode:
        print(p.stdout,p.stderr,flush=True)
        p.check_returncode()
    if script.stem in ('linear_bounds','certificate','search','gate_search','gate_design',
                       'gate_subset','gate_audit','gate_brackets','scale_theorem',
                       'gate_transfer','finite_check','implications','finite_pairs','arithmetic_bounds',
                       'gain_bounds','gain_search'):
        obj=json.loads(p.stdout)
        target=script.stem
        if '--from-source' in args:target='regenerated'
        if '--physical' in args:target='gate_physical'
        if script.stem=='finite_check':
            print('Uniform radii',[case['delta'] for case in obj['cases']])
        (ROOT/'results'/(target+'.json')).write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
        if script.name=='certificate.py':
            print(obj['model_source'],obj['matches_frozen_model'],obj['probabilities']['polynomial'],flush=True)
        elif script.name=='linear_bounds.py':
            print(obj['linear_power_lower'],obj['linear_power_upper'],flush=True)
        elif script.name=='search.py':
            print("Heuristic recovered published rule:",obj["candidate_matches_published_witness"])
        elif script.name=='gain_search.py':
            ref=json.loads((ROOT/'finite'/'gain_witness.json').read_text(encoding='utf-8-sig'))
            print("Search recovered gain rule:",obj==ref)
        elif script.name=='gate_search.py':
            print("Search recovered the three rules:",obj["candidate_matches_frozen_rules"])
        else:
            print('Saved',target+'.json')
    else:print(p.stdout[-380:].strip(),flush=True)
    print("Finished",task,"in",round(perf_counter()-start,1),'s',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--certificates',action='store_true',help='Verify all stored tests and the finite quadrature comparison using NumPy.')
    group.add_argument('--full',action='store_true',help='Rebuild fits, nuisance searches, sweeps and checks.')
    group.add_argument('--check-only',action='store_true',help='Audit distributed tables only.')
    ap.add_argument('--workers',type=int,choices=range(1,5),default=1,
                    help='Worker processes for the four-profile extension only (1-4).')
    a=ap.parse_args()
    if not __debug__: raise ValueError('Assertions are needed')
    (ROOT/'results').mkdir(exist_ok=True)
    tasks=[] if a.check_only else ['quadratic/certificate.py','quadratic/linear_bounds.py',
                                    'quadratic/exact_audit.py','quadratic/roc_check.py','quadratic/unknown_covariance.py',
                                    'quadratic/scale_theorem.py','quadratic/gate_design.py',
                                    'quadratic/gate_subset.py','quadratic/gate_audit.py',
                                    'quadratic/gate_brackets.py','quadratic/gate_exact.py keep_1_5',
                                    'quadratic/gate_exact.py keep_1_2','quadratic/gate_exact.py keep_2_3_5',
                                    'quadratic/gate_transfer.py --archive --delta 0.00025 0.00030 0.00034',
                                    'finite/arithmetic_bounds.py','finite/finite_check.py',
                                    'finite/implications.py results/finite_check.json','finite/finite_pairs.py','finite/gain_bounds.py']
    if a.full:
        tasks+=['finite/make_inputs.py','finite/gain_search.py','quadratic/search.py','quadratic/certificate.py --from-source',
                'quadratic/direct_witness.py','quadratic/gate_search.py',
                'quadratic/gate_audit.py --physical']
        tasks+=['code/'+s+'.py' for s in (
                'fit_falster','field_scale','scale_controls','study','noise_stress','linear_audit',
                'wire_pairs','linear_wire','linear_short','offset_validation',
                'physics_stress','verify_physics','transition','transition_wire',
                'audit_transition','holdout')]
    if not a.certificates:
        if not a.check_only:tasks+=['code/figures.py','code/design_tables.py']
        if a.full:
            tasks+=[f'regime_sweep.py --full --workers {a.workers}']
        elif not a.check_only:
            tasks+=['regime_sweep.py --plot-only']
        tasks+=['code/verify.py', 'regime_sweep.py --check-only','test_sweep.py']
    for task in tasks:run(task)
