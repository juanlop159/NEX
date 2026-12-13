"""Independent discrete-gradient hammer trajectory using the dense string oracle."""
from audio_string_contact_oracle import contact_model,potential,gradient,bisect_force
from audio_string_oracle import integers,energy,H
def trace(job):
    spec=job["hammer"];integers(spec,5);pos,mass,k,gap,c=spec
    assert 100<=mass<=100000 and 1000000<=k<=10000000000 and 0<=gap<=1000000 and 0<=c<=100000000
    p,a,b,sample,advance,response,loss=contact_model(job,pos);n=p[0]
    mass*=1e-6;gap*=1e-9;c*=1e-6;compliance=response+H**2/mass
    raw=job["hammer_initial"];integers(raw,2)
    assert abs(raw[0])<=1000000 and abs(raw[1])<=5000000
    y=raw[0]*1e-9;x=y-H*raw[1]*1e-6
    def pen(q,z):return z-sample(q)-gap
    assert pen(a,x)<=0 and pen(b,y)<=0
    def total(a,b,x,y):
        return energy(p,a,b)+mass*((y-x)/H)**2/2+(potential(k,pen(a,x))+potential(k,pen(b,y)))/2
    initial=total(a,b,x,y);assert 0<=initial<=.05
    count=job["steps"];assert type(count) is int and 1<=count<=1024 and count*n<=65536
    out=[initial];damping=heat=0.
    for _ in range(count):
        d0=pen(a,x);xfree=2*y-x;free=pen(advance(a,b,0.),xfree)
        def law(d):return max(0.,gradient(k,d0,d)+c*(max(0.,d)-max(0.,d0))/(2*H))
        f=bisect_force(law,free,compliance);assert 0<=f<=100
        next_=advance(a,b,f);z=xfree-H**2*f/mass;d1=pen(next_,z)
        q=(law(d1)-gradient(k,d0,d1))*(d1-d0)/2
        d=loss(a,next_);e=total(b,next_,y,z);damping+=d;heat+=q
        assert q>=0 and d>=0
        assert abs(e-initial+damping+heat)<=max(initial,damping,heat,1e-25)*1e-8
        out.extend(next_+[z,f,e,d,q]);a,b=b,next_;x,y=y,z
    return out
