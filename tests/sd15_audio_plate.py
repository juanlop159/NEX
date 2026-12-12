"""Independent ideal isotropic simply supported plate mode calculation."""
import math

def resolve(spec):
    assert isinstance(spec,list) and len(spec)==11 and all(type(v) is int for v in spec)
    a,b,h,rho,e,nu,m,n,decay,gain,exchange=spec
    assert 50000<=a<=3000000 and 50000<=b<=3000000
    assert 100<=h<=50000 and 20*h*m<=a and 20*h*n<=b
    assert 100<=rho<=22000 and 100<=e<=500000
    assert 0<=nu<=4900 and 1<=m<=16 and 1<=n<=16
    width,height,thickness=a*1e-6,b*1e-6,h*1e-6
    # omega = sqrt(D/(rho*h)) * squared angular spatial wavenumber.
    # Algebraically eliminate D/h and use angular spatial wavenumbers.
    c=thickness*math.sqrt(e*1e6/(12*rho*(1-(nu/10000)**2)))
    omega=c*((math.pi*m/width)**2+(math.pi*n/height)**2)
    mhz=math.floor(omega/(2*math.pi)*1000+.5)
    return [mhz,decay,gain,exchange]

def resolve_modes(specs):
    assert isinstance(specs,list) and 1<=len(specs)<=8
    return [resolve(s) for s in specs]
