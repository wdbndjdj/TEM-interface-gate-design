"""Five vector figures for the manuscript. All plotted data are in results/."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri,ndtr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from forward import ROOT,OUT,GATES,table
from decision import evaluate
from holdout import constants

navy="#134f79"
gold="#b1480b"
teal="#14796f"
slate="#62707a"
ink="#122631"
light="#d9e0e4"
plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':9.2,'axes.labelsize':9.5,'axes.titlesize':10.1,
    'axes.titleweight':'bold','axes.titlepad':7,'axes.edgecolor':ink,'axes.labelcolor':ink,
    'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.top':True,'ytick.right':True,
    'xtick.direction':'in','ytick.direction':'in','xtick.minor.size':2,'ytick.minor.size':2,
    'xtick.major.size':3.5,'ytick.major.size':3.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
    'xtick.major.pad':4,'ytick.major.pad':4,'lines.linewidth':1.3,'legend.frameon':False,
    'legend.fontsize':8,'legend.handlelength':2.0,'legend.handletextpad':.45,
    'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.7,'axes.axisbelow':True})


def panel(a,label):
    a.set_title(label,loc="left")
    a.grid(color=light,lw=.45)


def timing(a):
    a.set_xscale('log')
    a.set_xlim(8,900)
    a.set_xticks([10,30,100,300,750],[10,30,100,300,750])
    a.set_xlabel('Gate centre (µs)')


def two():
    return plt.subplots(1,2,figsize=(6.65,2.9),gridspec_kw={'wspace':.39})


def save(fig,i):
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/f'fig{i}.pdf',bbox_inches='tight',pad_inches=.08,
                metadata={'Author':'Hanlin Wu','CreationDate':None,'Creator':'Matplotlib'})
    if png:
        fig.savefig(out/f'fig{i}.png',bbox_inches='tight',pad_inches=.08,dpi=167)
    plt.close(fig)


def data():
    fig,(a,b)=two()
    panel(a,'(a)  Falster response')
    panel(b,'(b)  Baseline fit')
    df=pd.read_csv(OUT/'fit/gate_residuals.csv')
    ref=df[df.model=='rounded4_A']
    from forward import Square
    # F is the alternative 60 m fit (legacy CSV tag B); sweep B is the 30 m regime.
    alt=df[df.model=='fixed4_B'].copy()
    fitB=Square().predict([12.95,82.83,19.82,7.26],[5.,20.,35.])[:20]
    alt['rel_pct']=100*(fitB/ref.median_V_m2_A.to_numpy()-1.)
    x=ref.center_us.to_numpy()
    table('reference_curves.csv',[dict(gate=k+1,center_us=x[k],median=m,model_A=a1,
        model_B=b1,three_layer=t1,A_residual_pct=100*(a1/m-1),B_residual_pct=100*(b1/m-1))
        for k,(m,a1,b1,t1) in enumerate(zip(ref.median_V_m2_A,ref.pred_V_m2_A,fitB,
                                            df[df.model=='nominal3'].pred_V_m2_A))])
    a.loglog(x,ref.median_V_m2_A,'o',color=ink,ms=4.5,mfc='white',label='Archive median')
    a.plot(x,ref.pred_V_m2_A,c=navy,label='Four layers A')
    a.plot(x,df[df.model=='nominal3'].pred_V_m2_A,c=gold,ls='--',label='Three layers')
    a.set_ylabel(r'$-({\rm d}B_z/{\rm d}t)/I$  (V m$^{-2}$ A$^{-1}$)')
    a.legend(loc="upper right",handlelength=1.4)
    a.set_ylim(8.e-11,4.e-5)
    b.axhline(0,c=slate,lw=1.)
    for d,co,tag,m,sty in [(ref,navy,'A','o','-'),(alt,gold,'F','s','--')]:
        b.plot(x,d.rel_pct,color=co,label=tag,marker=m,ms=3.3,mfc='white',ls=sty)
    b.set_ylim(-7,8)
    b.set_ylabel('Relative residual (%)')
    b.legend(ncol=2,loc='upper right',handlelength=1.45)
    for ax in a,b:timing(ax)
    save(fig,1)


def pairs():
    fig,(a,b)=two()
    panel(a,'(a)  A 1 m contrast')
    panel(b,'(b)  Bounds from feasible pairs')
    x=GATES[:20]*1.e6
    q=pd.read_csv(OUT/'small_gates.csv')
    q=q[q.name=='small']
    a.errorbar(x,q.log_ratio/q.difference_sd,yerr=1,fmt='o',ms=3.,color=ink,
               ecolor='#99a6ad',capsize=1.8,elinewidth=.7,label='Selected contrast')
    a.plot(x,q.fixed/q.difference_sd,c=navy,label='Fixed interface')
    a.plot(x,q.mobile/q.difference_sd,c=gold,ls='--',label='1 m rise')
    a.set_ylabel('Standardized log ratio')
    a.set_ylim(-2,10.7)
    timing(a)
    a.legend(loc='upper right')
    g=pd.read_csv(OUT/'main.csv')
    f=g[g.gain==.005]
    b.axhline(80,ls=':',lw=.9,c=ink)
    for field,label,c,m,sty in [('nominal_power','Only depth varies',slate,'v',':'),
                  ('pair_power_upper','All tests',navy,'o','-'),
                  ('linear_upper','One linear threshold',gold,'s','--')]:
        b.plot(f['shift'],f[field]*100,ls=sty,marker=m,ms=3.6,mfc='white',color=c,label=label)
    b.set(xlim=(.32,4.15),ylim=(0,105),xlabel='Interface rise (m)',ylabel='Power or upper bound (%)')
    b.set_xticks([.5,1,1.5,2.,2.5,3.,4.],['0.5','1','1.5','2','2.5','3','4'])
    b.legend(bbox_to_anchor=(.5,-.215),loc='upper center',ncol=1,borderaxespad=0.)
    a.get_legend().remove()
    a.legend(bbox_to_anchor=(.5,-.215),loc='upper center',ncol=1,borderaxespad=0.)
    a.set_ylim(-2,8)
    save(fig,2)


def geometry():
    fig,(a,b)=two()
    panel(a,'(a)  Curvature of the means')
    panel(b,'(b)  Worst-case power')
    C,v,U,doc=constants()
    o=np.array(doc['origin'])
    A=np.array(doc['A'])
    # Near each pair endpoint, sweep conductivity changes, including
    # full-range corners and independent interior points.
    rng=np.random.default_rng(13911)
    pts=np.r_[rng.uniform(-1.,1.,(370,5)),np.array(np.meshgrid(*([[-1.,1.]]*5))).reshape(5,-1).T]
    records=[]
    for i,co,m,label in [(0,navy,'o','Fixed'),(1,gold,'^','2 m rise')]:
        g=np.log1p((1-2*i)*.005)
        pp=np.r_[pts,np.array(doc['pair_normalized'][i])[None,:]]
        c=np.array([U@(evaluate(C[i],z)+g*v-o) for z in pp])
        y=c[:,0]
        x=np.einsum('ij,ij->i',c[:,1:]@A,c[:,1:])
        a.scatter(x[:-1],y[:-1],s=8,c='none',edgecolor=co,marker=m,lw=.52,label=label)
        a.scatter(x[-1],y[-1],color=co,s=31,marker=m,zorder=4)
        for j,(xx,yy) in enumerate(zip(x,y)):
            records.append(dict(side=i,point=j,correction=xx,projection=yy))
    table('figure_coordinates.csv',records)
    grid=np.array([-.7,3.4])
    a.plot(grid,grid,c=navy,ls='--',lw=.9)
    a.plot(grid,grid+2.49695,c=gold,ls='--',lw=.9)
    a.set(xlim=(-.7,3.4),ylim=(-2.4,9.5),xlabel=r'Correction $w^{\mathrm{T}}Aw$',ylabel=r'Projection $r$')
    a.legend(loc='upper left',handlelength=1.3)
    alpha=np.linspace(.04,.09,101)
    z=-ndtri(alpha)
    lo,hi=ndtr(2.49693-z),ndtr(2.496950315-z)
    lin=ndtr(1.6953336165464-z)
    b.plot(alpha*100,lo*100,c=navy,label='Quadratic lower')
    b.plot(alpha[::20]*100,hi[::20]*100,ls='none',marker='o',mfc='white',ms=5,c=navy,label='All tests upper')
    b.plot(alpha*100,lin*100,c=gold,ls='--',label='Linear upper')
    b.axvline(5,ls=':',lw=.9,c=slate)
    b.set(xlim=(3.8,9.2),ylim=(43,91),xlabel='False alarm limit (%)',ylabel='Power (%)')
    b.legend(loc='center right',bbox_to_anchor=(.995,.596),handlelength=1.7,fontsize=7.9)
    table("roc.csv",[dict(alpha=x,z=q,quadratic_lower=l,all_upper=h,linear_upper=f)
                     for x,q,l,h,f in zip(alpha,z,lo,hi,lin)])
    save(fig,3)


def design():
    """Shared horizontal coordinate for signal differences and minimal designs."""
    fig, (a,b)=plt.subplots(2,1,figsize=(6.55,3.95),sharex=True,
                             gridspec_kw={'hspace':.46,'height_ratios':[1.65,1]})
    C,v,_,_=constants()
    m=np.zeros(5)
    nom=evaluate(C[1],m)-evaluate(C[0],m)
    x0=np.array([.941,-1,1,-.143,-1])
    x1=np.array([1,1,.72,-1,1])
    dif=evaluate(C[1],x1)-evaluate(C[0],x0)-np.log(1.005/.995)*v
    gates=np.arange(1,21)
    core={6,7,8,10,11,12,13,14,15,16,17,19,20}
    choices=({1,5},{1,2},{2,3,5})
    times=1e6*GATES[:20]
    table('gate_design_plot.csv', [dict(gate=k,time_us=times[k-1],
          nominal=nom[k-1],adverse=dif[k-1],required=int(k in core),
          **{'design_'+str(j+1):int(k in (core|add)) for j,add in enumerate(choices)})
          for k in gates])
    panel(a,'(a)  Effect of changing the competing states')
    a.axvspan(.5,6.5,color='#eef4f8',lw=0,zorder=-1)
    a.axhline(0,color=slate,lw=.8)
    a.plot(gates,nom,marker='o',color=navy,mfc='white',ms=4,label='Depth alone')
    a.plot(gates,dif,marker='^',color=gold,mfc='white',ms=4.4,ls='--',label='Competing changes')
    a.set(xlim=(.5,20.5),ylim=(-7,4.5),ylabel='Whitened difference')
    a.set_yticks([-6,-4,-2,0,2,4])
    a.legend(loc='lower right',ncol=2,columnspacing=1.2)
    panel(b,'(b)  Three minimal designs attaining 80 per cent power')
    b.set(ylim=(2.6,-.6),xlabel='Gate number')
    b.set_yticks([0,1,2],['I  (15)','II  (15)','III  (16)'])
    b.set_xticks(gates)
    b.grid(False)
    b.grid(axis='x',color=light,lw=.45)
    for j,add in enumerate(choices):
        for s,co,m,sz,label in [(core,navy,'s',5.9,'Required in all designs'),
                                 (add,gold,'D',5.5,'Additional gates'),
                                 (set(gates)-core-add,slate,'_',6.5,'Omitted')]:
            b.plot(sorted(s),[j]*len(s),marker=m,color=co,ms=sz,ls='none',
                   label=label if j==0 else None)
    b.tick_params(axis='y',length=0)
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.44),ncol=3,columnspacing=1.4,handlelength=1.)
    save(fig,4)


def challenge():
    fig,(a,b)=two()
    panel(a,'(a)  Transition thickness')
    panel(b,'(b)  A fixed rule off design')
    df=pd.read_csv(OUT/'transition.csv')
    df=df[(df['shift']==2.)&(df.gain==.005)]
    a.axhline(80,c=ink,ls=':',lw=1)
    for law,co,m,ls,tag in [('linear_sigma',navy,'o','-','Linear conductivity'),
                            ('log_sigma',gold,'s','--','Log conductivity')]:
        q=df[df.law.isin(['sharp',law])]
        a.plot(q.width_m,100*q.pair_power_upper,marker=m,mfc='white',color=co,label=tag,ls=ls)
    a.set(xlim=(-1,21),ylim=(60,84),ylabel='All-test upper bound (%)',xlabel='Transition thickness (m)')
    a.legend(loc='lower left',handlelength=1.4)
    s=pd.read_csv(OUT/'physics_stress/physics_witnesses.csv')
    n=pd.read_csv(OUT/'noise_summary.csv')
    items=[]
    for tag,kind in [('A','published_pair'),('B','two_blocks_3pct'),('B','two_blocks_5pct'),
                     ('width_20pct_fit','adverse')]:
        g=s[(s['case']==tag)&(s.point==kind)].sort_values('side')
        assert len(g)==2,(tag,kind)
        items.append(g.p_reject.to_numpy())
    for code in ('sd_120','AR_50'):
        items.append(n[n.scenario==code].sort_values('side').endpoint_rejection.to_numpy())
    y=np.arange(len(items))
    grid=[r'A, pair','F, 3%','F, 5%','Wide','SD +20%','AR(1)']
    for j,(tag,co,m) in enumerate([('False alarm',navy,'o'),('Power',gold,'s')]):
        b.plot(np.array(items)[:,j]*100,y,ls='none',marker=m,color=co,label=tag,mfc='white',mew=1.3)
    b.set_yticks(y,grid)
    b.set(xlabel='Rejection probability (%)',xlim=(-2,100),ylim=(6.75,-.55))
    b.axvline(5,ls=':',lw=.85,color=navy)
    b.axvline(80,ls=':',lw=.85,color=gold)
    b.legend(loc='lower center',ncol=2,handlelength=1.,fontsize=7.4,columnspacing=.8)
    save(fig,5)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'figures')
    ap.add_argument('--png',action='store_true')
    args=ap.parse_args()
    out=args.out;png=args.png
    for fn in data,pairs,geometry,design,challenge:fn()
