"""Run the complete two-epoch experiment with finite physical witnesses.
The nonlinear upper bounds do not assume that the search is globally optimal.
All linear lower bounds concern the supplied tensor polynomial only.
"""
from time import perf_counter
from dataclasses import replace
import numpy as np
from scipy.stats import chi2,ncx2
from scipy.optimize import brentq
from decision import (Design,Spec,Problem,field_spec,ALPHA,KAPPA,Z,power,
                      critical_gain,width,thickness,controls)
from forward import OUT,table,GATES
from envelope import separation

SHIFTS=(.5,1.,1.5,1.8,1.9,2.,2.25,2.5,3.,4.)
GAINS=(0.,.002,.005,.01,.02)


def summarise(p,tag,starts,collect=False):
    row,_,_,_=p.solve(starts)
    sep,u,mix=separation(p)
    design=p.plan
    row["full_active"]=row.pop("active")
    data=dict(scenario=tag,**vars(design),**row,**sep)
    data['poly_linear_lower']=power(data['margin'])
    data['physical_linear_upper']=power(data['direct_inner_norm'])
    data['slack80']=data['margin']-KAPPA
    data['av']=abs(u@p.v)
    y=[]; points=[]
    for j in [0,1]:
        fields=np.array([row[f'c{j}_{i}'] for i in range(1,p.dim)])
        tau=row[f'tau{j}_us']
        z=np.r_[fields/max(design.change,1.e-30),tau/max(design.time,1.e-30)]
        y.append(p.no_gain(j,z)+row[f'b{j}']*p.v)
        data['length'+str(j)]=np.linalg.norm(y[-1])
        data['change'+str(j)]=ncx2.sf(chi2.isf(ALPHA,len(p.v)),len(p.v),y[-1]@y[-1])
    assert np.isclose(np.linalg.norm(y[1]-y[0]),data['pair_d'],atol=1e-9)
    data['linear_upper']=min(data['physical_linear_upper'],data['pair_power_upper'])
    data['critical_slack']=data['margin']-KAPPA
    if collect:
        assert len(p.v)==len(p.inds)
        for i in range(len(p.inds)):
            points.append(dict(scenario=tag,shift=p.up,gain=design.gain,gate=i+1,t_us=1.e6*GATES[p.inds[i]],
                contrast=u[i],threshold=sep['threshold'],base=np.exp(p.base[p.inds[i]]),
                mean0_white=y[0][i],mean1_white=y[1][i],diff_white=(y[1]-y[0])[i],
                m0_log=(np.linalg.solve(p.W,y[0]))[i],m1_log=(np.linalg.solve(p.W,y[1]))[i]))
    combos=[]
    if collect:
        for k,(wt,a,b,sg) in enumerate(mix):
            line=dict(scenario=tag,shift=p.up,gain=design.gain,index=k,weight=wt,gain_sign=sg)
            for j,x in enumerate((a,b)):
                for i,t in enumerate(x[:-1]):
                    line[f'c{j}_{i+1}']=t*design.change
                line[f'tau{j}_us']=x[-1]*design.time
            combos.append(line)
    return data,points,combos


def run():
    start=perf_counter()
    primary=[]; sensitivities=[]; contrasts=[]; mixtures=[]
    base=Design()
    spec=field_spec()
    for h in SHIFTS:
        for g in GAINS:
            plan=replace(base,gain=g)
            p=Problem(spec,h,plan)
            data,points,combos=summarise(p,'main',8,True)
            primary.append(data)
            contrasts.extend(points)
            mixtures.extend(combos)
            if g==.005:
                print("shift,nominal,pair,linear upper,polynomial lower,change",h,
                      *[round(data[k],6) for k in ('nominal_power','pair_power_upper','linear_upper',
                          'poly_linear_lower','change0','change1')],flush=True)
    table('main.csv',primary)
    table('contrasts.csv',contrasts)
    table('mixtures.csv',mixtures)
    print('Primary seconds',round(perf_counter()-start,2),flush=True)
    options=[
         ('no_timing',dict(time=0.)),('no_instrument',dict(time=0.,gain=0.)),
         ('instrument_only',dict(change=0.)),('conductivity_2pct',dict(change=.02)),
         ('conductivity_5pct',dict(change=.05)),('AR_plus',dict(ar=.5)),
         ('AR_minus',dict(ar=-.3)),('high_noise',dict(scale=2.)),
         ('low_noise',dict(scale=.5)),('omit_first6',dict(first=6)),
         ('omit_last4',dict(stop=16)),('include_last',dict(stop=21)),
         ('gain_ref_0.001',dict(reference=.001)),('gain_ref_0.003',dict(reference=.003)),
         ('gain_ref_0.01',dict(reference=.01))]
    for h in [1.,1.5,2.,2.5]:
        for label,args in options:
            p=Problem(spec,h,replace(base,**args))
            row,_,_=summarise(p,label,4,False)
            sensitivities.append(row)
        print('Sensitivity',h,round(perf_counter()-start,2),flush=True)
    table('sensitivity.csv',sensitivities)
    alt=[]
    # Rebuild each surface. The baseline is not refitted across scenarios.
    for label,geometry in [
        ('step',replace(spec,wave='step')),('ramp',replace(spec,wave='ramp')),
        ('width_20pct',replace(spec,fraction=.20)),('clock_plus4',replace(spec,phase_us=4.)),
        ('shallower',replace(spec,depth=(4.,20.,45.))),
        ('deeper',replace(spec,depth=(4.,20.,75.))),
        ('other_fit',replace(spec,rho=(12.95,82.83,19.82,7.26),depth=(5.,25.,60.)))]:
        controls.cache_clear()
        for h in [1.,2.]:
            row,_,_=summarise(Problem(geometry,h,base),label,5)
            alt.append(row)
        print('Variant',label,round(perf_counter()-start,2),flush=True)
        table('geometry.csv',alt)
    print('Total seconds',round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    run()
