"""Bracket the minimax powers of all three inclusion-minimal TEM designs.

Run python -B gate_brackets.py. The deterministic loss inequalities for the
lower bounds must also be verified with gate_exact.py or the gate-rule verifier.
This program verifies rational probability bounds and the upper bounds.
"""
from gate_audit import (HASH, B, R, SCALE, control_mean, log_ratio, upper_norm,
                        phi_upper, np, Path, hashlib, json, factorial)
ROOT=Path(__file__).resolve().parents[2]/'research'
for a in Path(__file__).resolve().parents:
    if (a/'quadratic/model.npz').is_file():
        ROOT=a
        break
with np.load(ROOT/'quadratic/model.npz', allow_pickle=False) as m:
    C, v=m['C'],m['v']
assert HASH==hashlib.sha256(C.astype('<f8').tobytes()+v.astype('<f8').tobytes()).hexdigest()
src=ROOT/'quadratic/gate_rules.json'
rules=json.loads(src.read_text(encoding='utf8'))
assert rules['model_sha256']==HASH and R(rules['epsilon'])==R('0.00001')
def lower(x):
    assert 0 <= x <= R(165,100)
    def atan_series(k, n):
        return sum(R((-1)**j, (2*j+1)*k**(2*j+1)) for j in range(n))
    pi_high = 16*atan_series(5,21)-4*atan_series(239,6)
    norm = R('.3989422804014326')
    assert 2*pi_high*norm**2 < 1
    integral = sum((-x*x/2)**j * x/(factorial(j)*(2*j+1)) for j in range(30))
    return R(1,2)+norm*integral
z0,z1=R('1.6448536269514'),R('1.6448536269515')
assert phi_upper(z0)<R('.95')<lower(z1)
# Use 4 decimal places on each free normalised coordinate.
states={'keep_1_5':(-1605,-5464,8598,7839),
        'keep_1_2':(-1549,-5198,8604,7816),
        'keep_2_3_5':(-1538,-5923,8662,7797)}
out={}
for name, t in states.items():
    doc=rules['rules'][name]
    keep={int(i) for i in name.split('_')[1:]}|B
    assert set(doc['omitted']) == set(range(1,21))-keep
    a,b,c,d=[R(x,10) for x in t]
    y=control_mean(C[1],(c,1000,d,-1000,-1000))
    x=control_mean(C[0],(1000,-1000,1000,a,b))
    q=[max((j-i-k*R(float(w)))**2 for k in log_ratio()) for i,j,w in zip(x,y,v)]
    upper_sq = [ -((-val*SCALE)//1) for val in q]
    du=R(upper_norm(upper_sq, doc['omitted']),SCALE)
    dl=R(doc['reference_separation'])-2*R(rules['epsilon'])
    low=lower(dl-z1)
    high=phi_upper(du-z0)
    assert R('.8')<low<high and high-low<R('.000008')
    def rounded(x,up,n=10):
        k=-((-x*10**n)//1) if up else (x*10**n)//1
        return f"{k//10**n}.{k%10**n:0{n}d}"
    out[name]=dict(normalised_free_coordinates=[float(a/10000) for a in t],
        d_upper=rounded(du,True,12),lower=rounded(low,False),upper=rounded(high,True))
assert R(out['keep_1_2']['upper'])<R(out['keep_2_3_5']['lower'])
assert R(out['keep_2_3_5']['upper'])<R(out['keep_1_5']['lower'])
print(json.dumps(out,indent=2))
