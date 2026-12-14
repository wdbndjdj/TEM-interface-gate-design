"""Construct illustrative nuisance pairs near a date-free, median-size contrast.
Use the real data only for the scale and shape of a benchmark difference.
No observations are assigned a date or a known interface position.
"""
import csv,hashlib
import numpy as np
from scipy.stats import ncx2,chi2
from scipy.spatial.distance import pdist
from scipy.optimize import least_squares,minimize
from decision import *
from forward import OUT

def nearest(pr,y,side,start=None):
    C=pr.C[side]
    hw=pr.q/2
    avg=np.log1p(-pr.plan.gain**2)*.5
    def fn(z):
        return evaluate(C,z[:-1])+pr.v*(z[-1]*hw+avg)-y
    def jac(z):
        return np.column_stack((evaluate(C,z[:-1],True)[1],pr.v*hw))
    res=least_squares(fn,np.zeros(6) if start is None else start,bounds=(-1.,1.),jac=jac,max_nfev=200)
    return res.x,fn,jac

def constrained(pr,y,eps):
    a,f0,j0=nearest(pr,y,0)
    b,f1,j1=nearest(pr,y,1)
    norms=np.linalg.norm(f0(a)),np.linalg.norm(f1(b))
    if max(norms)>eps: return norms,None
    N=6
    def distance(x):
        j=np.column_stack((-j0(x[:N]),j1(x[N:])))
        d=f1(x[N:])-f0(x[:N])
        return d@d,2*d@j
    def cons(x):
        return np.array([eps**2-f0(x[:N])@f0(x[:N]),eps**2-f1(x[N:])@f1(x[N:])])
    def dj(x):
        return -2*np.stack([np.r_[f0(x[:N])@j0(x[:N]),np.zeros(N)],np.r_[np.zeros(N),f1(x[N:])@j1(x[N:])]])
    res=minimize(distance,np.r_[a,b],method='SLSQP',jac=True,bounds=[(-1.,1.)]*(2*N),
                 constraints=[dict(type='ineq',fun=cons,jac=dj)],options=dict(maxiter=400,ftol=1e-11))
    r=np.clip(res.x,-1,1)
    m=[]
    for i,x in enumerate([r[:N],r[N:]]):
        val=pr.no_gain(i,x[:-1])+(x[-1]*pr.q/2+np.log1p(-pr.plan.gain**2)*.5)*pr.v
        m.append(val)
    d=np.linalg.norm(m[0]-m[1])
    return norms,(r,d,np.linalg.norm(m[0]),np.linalg.norm(m[1]),np.linalg.norm(m[0]-y),np.linalg.norm(m[1]-y),*m)


def inputs():
    keys={"output_data.csv":"a14995ef035ac1927445bc502375ff0651289d2f21544a1eba43c09ee8c7c58f",
          "output_uncertainty.csv":"2a04964d3392daa8c6eedc8a73666f16fa3fca36eec82a5b9bccda90911fc375",
          "Gate_times.txt":"c7b6648f394a03d22ae4aeea7013ea42b30dcce3b3d596ad186d7826083e72ae",
          "Waveform.txt":"b08df1e9cd81dc1eb94d946a5ba82960acb6ccbe59216257c1631293087164e7"}
    for f,h in keys.items():
        assert hashlib.sha256((DATA/f).read_bytes()).hexdigest()==h
    mats=[]
    for name in list(keys)[:2]:
        with (DATA/name).open(encoding="utf-8-sig") as stream:
            header,*data=list(csv.reader(stream,delimiter="\t"))
        labels=[v for v in header if v.strip()]
        assert len(labels)==len(set(labels))==762 and len(data)==21
        assert all(len(row)==776 and row[-1]=='' for row in data)
        a=np.array([v[:-1] for v in data],float)
        assert np.all(np.isfinite(a)) and a.min()>0
        mats.append(a)
    y,u=mats
    info=[]
    for j,t in enumerate(GATES):
        r=dict(gate=j+1,center_us=t*1.e6)
        for label,a in zip(["signal","uncertainty"],mats):
            b=np.sort(a[j])
            r.update({label+'_median':b[387],label+'_low':b[380:382].mean(),
                      label+'_high':b[393:395].mean(),label+'_min':b.min(),label+'_max':b.max()})
        info.append(r)
    table('gates.csv',info)
    x=np.log(y[:20].T)/UMED[:20]/np.sqrt(2)
    d=pdist(x)
    ranks=np.argsort(d)
    i,j=np.triu_indices(len(x),1)
    k=ranks[len(d)//2]
    a,b=i[k],j[k]
    f=x[a]-x[b]
    if f[:8].sum()<0:
        a,b=b,a
        f=-f
    quant=[0.,.1,.25,.5,.75,.90,.95,.99,1.]
    table('pair_quantiles.csv',[dict(q=t,distance=u) for t,u in zip(quant,np.quantile(d,quant))])
    assert len(ranks)==299925
    print("Pairs, median pair, median norm, any-13 fixed-weight median range",
          len(d),a+1,b+1,np.linalg.norm(f),d[ranks[144970]],d[ranks[154954]])
    return a+1,b+1,f


def main():
    a,b,y=inputs()
    summary=[]
    values=[]
    for h in (1.,1.5,2.):
        p=Problem(field_spec(),h,Design())
        norms,c=constrained(p,y,4.4)
        if c is None: raise RuntimeError("No near-data pair constructed")
        z,d,l0,l1,e0,e1,m0,m1=c
        assert max(e0,e1)<=np.sqrt(20) and max(abs(z))<=1.
        rec=dict(shift=h,positive_column=a,negative_column=b,norm_y=np.linalg.norm(y),
               length0=l0,length1=l1,resid0=e0,resid1=e1,gap=d,upper=power(d))
        for i,w in enumerate([z[:6],z[6:]]):
            for j,t in enumerate(w[:4]):
                rec[f'c{i}_{j+1}']=t*.10
            rec[f'tau{i}_us']=w[4]*.10
            rec[f'b{i}']=w[5]*p.q/2+np.log1p(-p.plan.gain**2)/2
            rec[f'change{i}']=ncx2.sf(chi2.isf(.05,20),20,[l0,l1][i]**2)
        print(rec,flush=True)
        summary.append(rec)
        for k in range(len(y)):
            values.append(dict(shift=h,gate=k+1,time_us=GATES[k]*1e6,
                selected_white=y[k],fixed_white=m0[k],moving_white=m1[k]))
    table('near_data.csv',summary)
    table('near_data_gates.csv',values)


if __name__=='__main__':main()

