"""Independent complex-state resonator oracle; no NEX recurrence copied."""
import cmath
import math

def plan(count,modes):
    assert type(count) is int and 2<=count<=480000
    assert isinstance(modes,list) and 1<=len(modes)<=8
    for mode in modes:
        assert isinstance(mode,list) and len(mode)==4 and all(type(x) is int for x in mode)
        f,t,g,swap=mode
        assert 20000<=f<=21600000 and 10<=t<=10000
        assert 0<abs(g)<=16384 and swap in (0,1)
    assert sum(abs(m[2]) for m in modes)<=32767
    work=count*len(modes); assert work<=2_000_000
    return dict(audio_body_mode="damped-resonators/1",audio_body_modes=len(modes),
                audio_body_max_t60_ms=max(m[1] for m in modes),audio_body_sample_pairs=work)

def impulse(mode,n):
    f,t,g,_=mode
    if not n: return 0.
    r=math.exp(-math.log(1000)/(48*t))
    return g/32767*(-math.expm1(-math.log(1000)/(48*t)))*r**(n-1)*math.sin(math.tau*f*n/48000000)

def apply(dry,modes):
    assert len(dry)%2==0
    count=len(dry)//2
    plan(count,modes)
    out=list(dry)
    for f,t,g,swap in modes:
        log_r=-math.log(1000)/(48*t)
        z=cmath.exp(complex(log_r,math.tau*f/48000000))
        # Impulse at delay 1 is (1-r) sin(theta), not r times it.
        drive=g/32767*(-math.expm1(log_r))*cmath.exp(complex(0,math.tau*f/48000000))
        for ch in (0,1):
            state=0j
            for i in range(1,count):
                state=z*state+drive*dry[2*(i-1)+(ch^swap)]
                out[2*i+ch]+=state.imag
    return out
