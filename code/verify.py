"""Independent checks of numbers in the supplied data tables. No downloads."""
from pathlib import Path
import numpy as np
import json,csv,hashlib
from scipy.special import ndtr,ndtri
from forward import ROOT,DATA,OUT,Square,MU,GATES
from decision import field_spec,Design,whitening,evaluate,power,critical_gain,pair_gap,KAPPA
from field_scale import inputs
from holdout import constants
from envelope import projected_min
from scipy.stats import ncx2,chi2

def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def almost(a,b,tol=1e-8):
    assert np.allclose(a,b,rtol=tol,atol=tol),(a,b)


def one(name,**kw):
    rows=[r for r in read(name) if all(r[k]==str(v) for k,v in kw.items())]
    assert len(rows)==1,(name,kw)
    return rows[0]


def check_data():
    raw=np.loadtxt(DATA/'output_data.csv',skiprows=1)
    unc=np.loadtxt(DATA/'output_uncertainty.csv',skiprows=1)
    assert raw.shape==unc.shape==(21,775)
    assert np.all(np.diff(raw,axis=0)<0)
    for f in read('fit/inputs'):
        assert hashlib.sha256(((ROOT/'code' if f['file'].endswith('.py') else DATA)/f['file']).read_bytes()).hexdigest()==f['sha256']
    baseline=one('fit/models',model='rounded4_A')
    almost(float(baseline['rms_rel_pct']),1.73195551836)
    assert len(read('fit/benchmark'))==20
    assert len(read('main'))==50 and len(read('mixtures'))>=50
    for r in read('linear_audit'):
        assert float(r['pair_error'])<1e-7 and float(r['linear_error'])<1e-7
    for row in read('main'):
        assert float(row['margin'])<=float(row['inner_gap'])+1.e-6
        p=power(float(row['pair_d']))
        almost(p,float(row['pair_power_upper']))
        almost(power(float(row['direct_inner_norm'])),float(row['physical_linear_upper']))
    row=one('main',shift=2.,gain=.005)
    almost(float(row['pair_d']),2.49695343065,5e-6)
    almost(float(row['direct_inner_norm']),1.69534006518,5e-6)
    assert float(one('main',shift=1.,gain=.005)['pair_power_upper'])<.218
    assert float(one('linear_short',certificate='single_pair')['wire_cap'])<.8
    assert len(read('wire_pairs'))==5
    assert max(float(r['diff_norm']) for r in read('wire_pairs'))<2.e-5
    assert max(float(r['main_n10_max_abs_rel']) for r in read('offset_summary'))<1.e-5
    assert len(read('transition'))==70
    assert len(read('physics_stress/physics_stress'))==23
    assert len(read('physics_stress/physics_witnesses'))==202
    d=next(r for r in read('small_changes') if r['name']=='small')
    assert .7474<float(d['power_cap'])<.7475
    assert all(float(r['gap_worst'])<KAPPA for r in read("small_changes") if r['name'].startswith("moderate"))
    assert len(read('holdout'))==16448
    assert all(np.isfinite(float(r["euclidean"])) and float(r["euclidean"])<.0015 for r in read("holdout"))
    almost(float(one('noise_summary',side=0,scenario='AR_50')['endpoint_rejection']),.0974136875,1e-6)
    a=one("physics_stress/physics_stress",case="width_10pct_fit")
    assert float(a["conservative_gap"])>0
    assert len(read('roc'))==101
    assert all(float(q['all_upper'])-float(q['quadratic_lower'])<6.14e-6 for q in read('roc'))
    assert len(read('successful_designs'))==56
    assert len(read('gate_design_plot'))==20 and len(read('reference_curves'))==20
    assert len(read('synthetic_epochs_I'))==15 and len(read('synthetic_epochs'))==20
    for i in range(1,6):
        path=ROOT/'figures'/f'fig{i}.pdf'
        if path.exists(): assert path.read_bytes().startswith(b'%PDF')


def check_proofs():
    def result(name):
        return json.loads((OUT/(name+'.json')).read_text(encoding='utf-8-sig'))
    def archived(folder,name):
        return json.loads((ROOT/folder/(name+'.json')).read_text(encoding='utf-8-sig'))
    digest=archived('quadratic','witness')['model_sha256']
    s=result('gate_subset')
    assert s['model_sha256']==digest and s['classification']['feasible_subsets']==56
    assert s['classification']['minimum_number']==15
    assert s['classification']['feasible_count_by_number_kept']==[0]*15+[2,10,19,17,7,1]
    assert result('gate_audit')['not_excluded_by_gate_count']==s['classification']['feasible_count_by_number_kept']
    fc=result('finite_check')
    d=result('implications')
    p=result('finite_pairs')
    g=result('gain_bounds')
    assert fc['crossing_count']==140 and all(float(z['delta'])<.00025 for z in fc['cases'])
    for t in (fc,d,p,g):
        assert t['model_sha256']==digest and t['quadrature_sha256']==fc['quadrature_sha256']
    assert d['read_finite_proof'] and d['quadratic_threshold']=='1.64511362695148'
    assert .80277537<=float(d['full_power_interval'][0])<float(p['all_20']['power_upper'])<=.80292068
    assert .51993061<=float(d['linear_power_interval'][0])<float(p['linear_centroid']['power_upper'])<=.52013267
    assert float(p['exclusion_power_upper'])<.79969605
    assert float(p['early_deleted']['power_upper'])<.690861
    assert float(g['power_lower'])>.8 and float(g['upper_case']['power_upper'])<.8
    for k,v in d['minimal_power_intervals'].items():
        assert .8<float(v[0])<float(p['minimal'][k]['power_upper'])<float(v[1])
    assert float(d['minimal_power_intervals']['keep_1_5'][0])>float(p['minimal']['keep_1_2']['power_upper'])
    a=archived('finite','arb_pairs')
    assert a['finite_pairs_all_checks']
    b=archived('finite','arb_table')
    assert len(b['full_range'])==10 and float(b['small_1m']['power_interval'][1])<.7475
    assert float(b['gain_0.005256']['power_interval'][1])<float(g['upper_case']['power_upper'])
    assert all(x['candidate_matches_frozen_rules'] for x in [archived('quadratic','gate_search')])
    e=result('gate_transfer')['cases'][0]
    assert float(e['delta_per_side'])==.00025 and e['unique_best_15_certified']
    assert float(result('scale_theorem')['cases'][0]['lower'])>.8


def check_algebra():
    g=np.random.default_rng(2856)
    C,v,U,doc=constants()
    almost(U@U.T,np.eye(4))
    for _ in range(10):
        x=g.uniform(-.97,.97,5)
        f,j=evaluate(C[0],x,True)
        almost(evaluate(C[0],x),f)
        for k,w in enumerate(np.eye(5)*1e-5):
            almost((evaluate(C[0],x+w)-evaluate(C[0],x-w))/2e-5,j[:,k],2.e-6)
    # Linear, interior and corner minima of two-dimensional Bernstein quadratics.
    a=np.array([1.,-1.,1.])
    for test,value in [(a[:,None]+a[None,:],0.),(np.outer(a,a),0.),(-np.outer(a,a),-1.),
                       (np.array([0.,.5,1.])[:,None]+np.ones((3,3)),1.)]:
        lo,hi,_,_=projected_min(test)
        assert lo-1e-8<=value<=hi+1e-8 and hi-lo<1.e-6
    for _ in range(100):
        v=g.normal(size=20)*30
        r=g.normal(size=20)*.35+v*.04
        a=critical_gain(r,v)
        if 0<=a<1:
            almost(pair_gap(r,v,a)[0],KAPPA)
    h=ROOT/'quadratic'
    summary=json.loads((h/'certificate.json').read_text())
    linear=json.loads((h/'linear_bounds.json').read_text())
    assert doc['model_sha256']==summary['model_sha256']==linear['model_sha256']
    digest=hashlib.sha256(np.r_[C.ravel(),np.load(h/'model.npz')['v']].astype('<f8').tobytes()).hexdigest()
    assert digest==doc['model_sha256']
    assert float(linear['linear_power_upper'])<.520131
    assert float(summary['probabilities']['polynomial']['power_lower'])>.802914
    assert float(summary['pair']['power_upper'])<.802920
    for name in ['certificate','linear_bounds']:
        run=OUT/(name+'.json')
        if run.exists():
            q=json.loads(run.read_text())
            if name=='certificate':
                assert q['probabilities']==summary['probabilities']
                assert q['pair']['power_upper']==summary['pair']['power_upper']
            else:
                assert q['linear_power_upper']==linear['linear_power_upper']


if __name__=="__main__":
    check_algebra()
    check_data()
    check_proofs()
    print("Passed algebraic, operator, data, physical-pair, stress and certificate consistency checks.")
