"""Independent scalar Adam reference with global L2 clipping and bias correction."""
import math
from ca_oracle import init

def fixture():
    w=init();m=[0.]*97;v=[0.]*97;norms=[]
    for step in range(1,4):
        g=[((i+3*step)%11-5)/8 for i in range(97)];norm=math.sqrt(math.fsum(x*x for x in g));norms.append(norm)
        g=[x*min(1,.7/norm) for x in g]
        m=[.9*x+.1*y for x,y in zip(m,g)];v=[.999*x+.001*y*y for x,y in zip(v,g)]
        w=[x-.02*(a/(1-.9**step))/(math.sqrt(b/(1-.999**step))+1e-8) for x,a,b in zip(w,m,v)]
    return norms+w+m+v
