"""Independent masked attention using row softmax and central derivatives."""
import math
from st_oracle import derivative

def fixture(frames,tokens,radius,causal,d,dv):
    n=frames*tokens
    q=[(i%9-4)/3 for i in range(n*d)];k=[(i%7-3)/4 for i in range(n*d)]
    v=[(i%11-5)/8 for i in range(n*dv)];dy=[(i%5-2)/4 for i in range(n*dv)]
    mask=[[abs(i//tokens-j//tokens)<=radius and (not causal or j//tokens<=i//tokens) for j in range(n)] for i in range(n)]
    def calc(q,k,v):
        y=[];p=[]
        for i in range(n):
            allowed=[j for j in range(n) if mask[i][j]]
            s=[math.fsum(q[i*d+c]*k[j*d+c] for c in range(d))/math.sqrt(d) for j in allowed]
            e=[math.exp(a-max(s)) for a in s];total=math.fsum(e);row=[0.]*n
            for j,a in zip(allowed,e):row[j]=a/total
            p.extend(row)
            y.extend(math.fsum(row[j]*v[j*dv+c] for j in range(n)) for c in range(dv))
        return y,p
    def loss(q,k,v):return math.fsum(a*b for a,b in zip(calc(q,k,v)[0],dy))
    y,p=calc(q,k,v)
    return y+p+derivative(lambda a:loss(a,k,v),q)+derivative(lambda a:loss(q,a,v),k)+derivative(lambda a:loss(q,k,a),v),mask
