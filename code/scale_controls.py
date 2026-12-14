"""Date-free illustrative contrasts. No assumptions about temporal order."""
import numpy as np
import csv
from scipy.spatial.distance import pdist
from scipy.stats import ncx2,chi2
from forward import DATA,OUT,table
from decision import field_spec,UMED,predict,power

# Sign specifies the order of subtraction for the middle-ranked pair.
# Conductivities in these arrays are percentage changes. Differential
# timing and gain are zero for all cases.
POINTS={
 'small':(1,[[2,.834,.153,2],[2,2,-.89,-2]]),
 'reverse':(-1,[[-1.966,-2,.458,2],[-2,-.383,-.612,-2]]),
 'moderate':(1,[[2.7,-3,.1,1.4],[2.3,3,-1.4,-3]]),
 'moderate_reverse':(-1,[[-2.1,-3,.4,1.1],[-2.5,3,-1.1,-3]]),
 'shared':(1,[[2.4,0,0,2.5],[2.4,0,-1,-3]]),
}


def largest(x,r):
    """Max AR(1) norm over all SDs >= sqrt(2)*0.005.
    Maximization over reciprocal scales reaches endpoints by convexity.
    Use the tridiagonal precision and keep two possible terminal states.
    """
    v=x[:,None]*np.array([0.,1./(.005*np.sqrt(2))])
    cost=v[0]**2
    for j in range(1,len(v)):
        cost=(cost[:,None]+(v[j,None,:]-r*v[j-1,:,None])**2/(1-r*r)).max(axis=0)
    return np.sqrt(cost.max())


def main():
    z=np.loadtxt(DATA/'output_data.csv',skiprows=1)[:20].T
    w=np.sqrt(2)*UMED[:20]
    signed=np.log(z[512]/z[716])
    scaled=np.log(z)/w
    vals=pdist(scaled)
    assert np.isclose(np.median(vals),np.linalg.norm(signed/w))
    rows=[];gates=[]
    sp=field_spec()
    ref=predict(sp,0.,np.zeros(4),0.)[:20]
    for name,(sign,points) in POINTS.items():
        a,b=[np.log(predict(sp,float(i),np.asarray(x)/100,0.)[:20]/ref) for i,x in enumerate(points)]
        row=dict(name=name,sign=sign)
        for i,c in enumerate(np.array(points)/100):
            for j,f in enumerate(c):row[f'c{i}_{j+1}']=f
        for label,x in [('gap',b-a),('resid0',a-sign*signed),('resid1',b-sign*signed)]:
            row[label]=np.linalg.norm(x/w)
            row[label+'_worst']=max(largest(x,r) for r in (0.,.50))
        row['power_cap']=power(row['gap'])
        row['power_cap_worst']=power(row['gap_worst'])
        for i,x in enumerate((a,b)):
            row[f'norm{i}']=np.linalg.norm(x/w)
            row[f'change{i}']=ncx2.sf(chi2.isf(.05,20),20,row[f'norm{i}']**2)
        rows.append(row)
        for j in range(20):
            gates.append(dict(name=name,gate=j+1,log_ratio=sign*signed[j],
                             fixed=a[j],mobile=b[j],difference_sd=w[j]))
        print(name,*[round(row[k],6) for k in ('gap','power_cap','resid0','resid1','power_cap_worst','resid0_worst','resid1_worst')])
    table('small_changes.csv',rows)
    table('small_gates.csv',gates)
    print("Maximum observed pairwise norm",vals.max())


if __name__=="__main__":main()
