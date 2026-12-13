"""Independent dense-string bow oracle, with monotone scalar root for compliance."""
from audio_string_contact_oracle import contact_model
from audio_string_oracle import integers,energy,H
def trace(job,bristle=False):
    p,a,b,sample,advance,response,loss=contact_model(job,job["position"]);n=p[0]
    count=job["steps"];assert type(count) is int and 2<=count<=1024 and count*n<=65536
    rows=job["bow"];assert isinstance(rows,list) and 1<=len(rows)<=32
    controls=[]
    for r in rows:
        integers(r,4);d,v,normal,mu=r
        assert 1<=d<=count and abs(v)<=5000000 and 0<=normal<=50000 and 0<=mu<=20000
        controls.extend([(v*1e-6,normal*mu/10000000)]*d)
    assert len(controls)==count
    k=job["bristle_N_m"] if bristle else 0
    if bristle:assert type(k) is int and 100<=k<=10000000
    initial=energy(p,a,b);z=work=heat=damping=numerical=0.;out=[initial]
    for vb,cap in controls:
        free=advance(a,b,0.);v0=(sample(free)-sample(a))/(2*H)
        alpha=response/(2*H)
        if bristle:
            def residual(f):return f/k-z-H*(vb-v0-alpha*f)
        else:
            def residual(f):return v0+alpha*f-vb
        if cap==0:f,stick=0.,0
        elif residual(cap)<0:f,stick=cap,0
        elif residual(-cap)>0:f,stick=-cap,0
        else:
            lo,hi=-cap,cap
            for _ in range(60):
                mid=(lo+hi)/2
                if residual(mid)<0:lo=mid
                else:hi=mid
            f,stick=(lo+hi)/2,1
        next_=advance(a,b,f);u=(sample(next_)-sample(a))/(2*H);d=loss(a,next_);w=H*f*vb
        if bristle:
            nz=f/k;dz=nz-z;q=0. if stick else f*(H*(vb-u)-dz);num=k*dz**2/2
            z=nz;e=energy(p,b,next_)+k*z*z/2;out.extend(next_+[z,f,stick,w,q,num,d,e])
        else:
            q=0. if stick else H*f*(vb-u);num=0.;e=energy(p,b,next_)
            out.extend(next_+[f,stick,w,q,d,vb-u,e])
        assert q>=-1e-18 and d>=0 and num>=0
        work+=w;heat+=q;damping+=d;numerical+=num
        assert abs(e-initial-work+heat+damping+numerical)<=max(initial,abs(work),heat,damping,numerical,1e-25)*1e-8
        a,b=b,next_
    return out
