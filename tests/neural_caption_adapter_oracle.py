"""Independent frozen-feature ridge reference, pivoted elimination, matched refusal accounting."""
import math
def unit(a):
    n=math.sqrt(math.fsum(x*x for x in a));assert n>1e-6
    return [x/n for x in a]
def solve(a,b):
    a=[list(r)+[v] for r,v in zip(a,b)];n=len(a)
    for i in range(n):
        k=max(range(i,n),key=lambda k:abs(a[k][i]));a[i],a[k]=a[k],a[i]
        assert abs(a[i][i])>1e-12
        scale=a[i][i];a[i]=[x/scale for x in a[i]]
        for j in range(n):
            if j==i:continue
            v=a[j][i];a[j]=[x-v*y for x,y in zip(a[j],a[i])]
    return [r[-1] for r in a]
def fit(data,ridge):
    n=data['rows'];d=len(data['features'])//n;x=[data['features'][i*d:(i+1)*d] for i in range(n)]
    y=[data['conditions_q1000'][i]/1000 for i in range(2*n)]
    mu=[math.fsum(r[k] for r in x)/n for k in range(d)]
    label=[math.fsum(y[2*i+c] for i in range(n))/n for c in range(2)]
    xc=[[v-m for v,m in zip(r,mu)] for r in x]
    # Primal solve for small widths, independent of NEX's dual Cholesky.
    a=[[math.fsum(r[i]*r[j] for r in xc)+(ridge*n if i==j else 0) for j in range(d)] for i in range(d)]
    w=[];bias=[]
    for c in range(2):
        b=[math.fsum(r[k]*(y[2*i+c]-label[c]) for i,r in enumerate(xc)) for k in range(d)]
        q=solve(a,b);w.extend(q);bias.append(label[c]-math.fsum(v*m for v,m in zip(q,mu)))
    return dict(schema='nex-caption-adapter/1',encoder=data['encoder'],rows=n,anchors=data['features'],weights=w,bias=bias,mean_labels=label)
def predict(m,x,limit):
    d=len(x);near=min(math.fsum((v-w)**2 for v,w in zip(x,m['anchors'][i*d:(i+1)*d])) for i in range(m['rows']))
    p=[m['bias'][c]+math.fsum(v*w for v,w in zip(x,m['weights'][c*d:(c+1)*d])) for c in range(2)]
    reason=2 if near>limit else 3 if max(map(abs,p))>1 else 1
    return [reason,*p,near]
def evaluate(m,data,limit):
    d=len(data['features'])//data['rows'];r=[];summary=[0]*8
    for i in range(data['rows']):
        q=predict(m,data['features'][i*d:(i+1)*d],limit);r.append(q)
        y=[v/1000 for v in data['conditions_q1000'][2*i:2*i+2]]
        b=math.fsum((x-v)**2 for x,v in zip(m['mean_labels'],y));e=math.fsum((x-v)**2 for x,v in zip(q[1:3],y))
        summary[0]+=1;summary[1]+=b;summary[2]+=e
        if q[0]==1:summary[3]+=1;summary[4]+=b;summary[5]+=e
        else:summary[4+q[0]]+=1
    return summary,r
