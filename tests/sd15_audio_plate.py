"""Independent simply supported plate eigenfrequency and modal coupling oracle."""
import math
def rounded(x): return math.copysign(math.floor(abs(x)+.5),x).__int__()
def compile_plate(spec):
    assert isinstance(spec,list) and len(spec)==15 and all(type(v) is int for v in spec)
    a,b,h,rho,e,nu,nx,ny,sx,sy,rx,ry,t,gain,swap=spec
    assert 100000<=a<=3000000 and 100000<=b<=3000000
    assert 1000<=h<=50000 and 20*h<=min(a,b)
    assert 100<=rho<=22000 and 100<=e<=500000 and 0<=nu<=16000
    assert nx>=1 and ny>=1 and nx*ny<=8
    assert all(1<=v<=255 for v in (sx,sy,rx,ry))
    assert 10<=t<=10000 and 1<=gain<=16384 and swap in (0,1)
    a*=1e-6; b*=1e-6; h*=1e-6
    nu/=32767; e*=1e6
    d=e*h**3/(12*(1-nu**2)); mu=rho*h
    modes=[]; indices=[]; frequencies=[]
    for m in range(1,nx+1):
        for n in range(1,ny+1):
            k2=(math.pi*m/a)**2+(math.pi*n/b)**2
            hz=math.sqrt(d/mu)*k2/(2*math.pi)
            q=rounded(hz*1000)
            # Separate source and receiver projections of the eigenfunction.
            source=math.sin(math.pi*m*sx/256)*math.sin(math.pi*n*sy/256)
            receiver=math.sin(math.pi*m*rx/256)*math.sin(math.pi*n*ry/256)
            g=rounded(gain*source*receiver/(nx*ny))
            if 20000<=q<=21600000 and g:
                modes.append([q,t,g,swap]); indices.append([m,n]); frequencies.append(hz)
    assert modes
    return dict(audio_body_modes=modes,indices=indices,frequencies_hz=frequencies,
                flexural_rigidity_nm=d,surface_density_kg_m2=mu)
