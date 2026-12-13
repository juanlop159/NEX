"""Independent complex-pole body response and closed-form impulse oracle."""
import cmath
import math

FIELDS=("audio_body_mode","audio_body_modes","audio_body_sample_pairs",
        "audio_body_source","audio_body_resolved_modes")

def validate(count,modes):
    assert type(count) is int and 2<=count<=480000
    assert isinstance(modes,list) and 1<=len(modes)<=8
    assert len(modes)*count<=2_000_000
    for m in modes:
        assert isinstance(m,list) and len(m)==4 and all(type(v) is int for v in m)
        f,decay,gain,exchange=m
        assert 20000<=f<=12000000 and 100<=decay<=100000
        assert 0<abs(gain)<=16384 and exchange in (0,1)
    assert sum(abs(m[2]) for m in modes)<=32767

def modes_for(job):
    sources = [k for k in ("audio_body_modes","audio_plate_modes","audio_orthotropic_modes") if k in job]
    assert len(sources)<=1
    if not sources: return None
    key=sources[0]
    values=job[key]
    assert isinstance(values,list) and 1<=len(values)<=8
    if key=="audio_plate_modes":
        from sd15_audio_plate import resolve_modes
        return resolve_modes(values)
    if key=="audio_orthotropic_modes":
        from audio_orthotropic_check import resolve
        return [resolve(s) for s in values]
    return values

def plan(count,job):
    modes=modes_for(job)
    if modes is None:
        assert "audio_body_modes" not in job
        return {}
    validate(count,modes)
    result=dict(audio_body_mode="modal-response/1",audio_body_modes=len(modes),
                audio_body_sample_pairs=len(modes)*count)
    if "audio_plate_modes" in job:
        result.update(audio_body_source="ideal-plate/1",audio_body_resolved_modes=modes)
    if "audio_orthotropic_modes" in job:
        result.update(audio_body_source="ideal-orthotropic-plate/1",audio_body_resolved_modes=modes)
    return result

def impulse(mode,count):
    f,d,g,_=mode
    radius=math.exp(-d/1000/48000)
    return [g/32767*(-math.expm1(-d/1000/48000))*radius**i
            *math.cos(math.tau*f/1000*i/48000) for i in range(count)]

def apply(dry,modes):
    assert len(dry)%2==0
    count=len(dry)//2
    validate(count,modes)
    out=list(dry)
    for f,d,g,exchange in modes:
        pole=cmath.exp(complex(-d/1000,math.tau*f/1000)/48000)
        injection=-math.expm1(-d/1000/48000)
        for ch in (0,1):
            z=0j
            for i in range(count):
                z=pole*z+injection*dry[2*i+(ch^exchange)]
                out[2*i+ch]+=g/32767*z.real
    return out
