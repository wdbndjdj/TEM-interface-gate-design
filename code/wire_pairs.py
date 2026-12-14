"""Recalculate four-layer nuisance witnesses with the independent wire/Talbot engine."""
import csv
import numpy as np
from scipy.special import ndtr
from forward import OUT,Square,table
from decision import field_spec,Design,whitening,Z,thickness
from offset_validation import WireTalbot


def run():
    with (OUT/'main.csv').open(encoding='utf-8') as f:
        rows=[r for r in csv.DictReader(f) if float(r['gain'])==.005
            and float(r['shift']) in (1.,1.5,2.,2.5,3.)]
    sp=field_spec()
    wire=WireTalbot()
    baseline=Square()
    fine=Square(nk=28,na=384,nr=7,grid_factor=2)
    inds,W,v=whitening(Design())
    summary=[]
    results=[]
    for row in rows:
        h=float(row["shift"])
        fw=[]
        for j in (0,1):
            c=[float(row[f'c{j}_{k}']) for k in range(1,5)]
            tau=float(row[f'tau{j}_us'])
            r=np.array(sp.rho)/(1+np.array(c))
            z=thickness(sp,j*h)
            y0=baseline.predict(r,z,tau)[inds]
            y1=fine.predict(r,z,tau,n=16)[inds]
            y2=wire.predict(r,z,tau)
            fw.append(np.stack([y0,y1,y2]))
            for k,(a,b,d) in enumerate(zip(y0,y1,y2)):
                results.append(dict(shift=h,side=j,gate=k+1,area=a,refined=b,wire=d))
        bg=float(row['b1'])-float(row['b0'])
        delta=np.log(fw[1]/fw[0])@W.T+bg*v
        d=np.linalg.norm(delta,axis=1)
        assert abs(d[0]-float(row['pair_d']))<1e-8
        delta_err=np.linalg.norm(delta[0]-delta[2])
        fine_err=np.linalg.norm(delta[1]-delta[2])
        rel=max(np.max(abs(y[0]/y[2]-1.)) for y in fw)
        summary.append(dict(shift=h,d_area=d[0],d_refined=d[1],d_wire=d[2],
                     diff_norm=delta_err,diff_refined=fine_err,max_rel=rel,
                     power_area=ndtr(d[0]-Z),power_wire=ndtr(d[2]-Z)))
        print(h,d,delta_err,fine_err,rel,flush=True)
    table('wire_pairs.csv',summary)
    table('wire_pair_gates.csv',results)


if __name__=='__main__':run()
