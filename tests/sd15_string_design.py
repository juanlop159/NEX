"""Independent uniform wire, fixed-end stiffness and spring contact oracle."""
import math

def compile_event(spec):
    assert isinstance(spec,list) and len(spec)==15 and all(type(v) is int for v in spec)
    start,duration,length_um,diameter_um,rho,e_mpa,mn,target,mass,contact,amp,pan,decay,modes,position=spec
    assert 10000<=length_um<=3000000 and 50<=diameter_um<=5000
    assert 500<=rho<=22000 and 100<=e_mpa<=500000
    assert (mn>0 and target==0) or (mn==0 and 20000<=target<=12000000)
    assert 1<=mass<=100000 and 100<=contact<=10000000
    length=length_um*1e-6; diameter=diameter_um*1e-6
    area=math.pi*(diameter/2)**2
    inertia=math.pi*diameter**4/64
    mu=area*rho
    bend=math.pi**2*e_mpa*1e6*inertia/length**2
    if not mn:
        mn=math.floor((4*mu*length**2*(target/1000)**2-bend)*1000+.5)
    assert 1000<=mn<=2000000
    tension=mn/1000
    # Independent sum of tension and bending contributions to f^2.
    hz=math.sqrt(tension/(4*mu*length**2)+bend/(4*mu*length**2))
    b=bend/tension
    us=math.floor(math.pi*math.sqrt(mass*1e-6/contact)*1e6+.5)
    assert 50<=us<=10000
    event=[start,duration,math.floor(hz*1000+.5),amp,pan,math.floor(b*1e6+.5),decay,modes,position,us]
    return event,dict(tension_mn=mn,fundamental_hz=hz,stiffness_b=b,stress_pa=tension/area)

def compile_designs(designs):
    assert isinstance(designs,list) and len(designs)<=32
    resolved=[compile_event(spec) for spec in designs]
    return [r[0] for r in resolved],[r[1] for r in resolved]
