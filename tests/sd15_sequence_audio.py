"""Independent fixed-rate modal soundtrack admission and closed-form oracle.

The NEX implementation uses a damped recurrence; this oracle evaluates
the analytic sine/exponential directly. It never produces release audio.
"""
import math
import struct
import wave

RATE=48000
FIELDS=("audio_mode","audio_fps","audio_events","audio_modes","audio_mode_samples")

def sample_count(frames,fps):
    assert type(frames) is int and 2<=frames<=120
    assert type(fps) is int and 4<=fps<=60 and RATE%fps==0
    assert frames<=10*fps
    return frames*(RATE//fps)

def frequencies(event):
    f=event[2]/1000
    b=event[5]/1_000_000
    return [hz for k in range(1,event[7]+1)
            if (hz:=f*k*math.sqrt((1+b*k*k)/(1+b)))<21600]

def validate_event(e,count):
    assert isinstance(e,list) and len(e)==10 and all(type(v) is int for v in e)
    start,duration,f,amp,pan,b,decay,modes,position,contact=e
    assert 0<=start<count and 2<=duration<=count-start
    assert 20000<=f<=12000000 and 0<=amp<=32767 and -256<=pan<=256
    assert 0<=b<=20000 and 100<=decay<=100000 and 1<=modes<=32
    assert 1<=position<=255 and 50<=contact<=10000
    return len(frequencies(e))

def plan(job,fps=None):
    present="audio_events" in job
    assert present==("audio_fps" in job)
    if not present: return {}
    rate=job["audio_fps"]
    if fps is not None: assert rate==fps
    count=sample_count(job["frames"],rate)
    events=job["audio_events"]
    assert isinstance(events,list) and len(events)<=32
    modes=[validate_event(e,count) for e in events]
    work=sum(n*e[1] for n,e in zip(modes,events))
    assert work<=2_000_000
    return dict(audio_mode="modal-strike/1",audio_fps=rate,
                audio_events=len(events),audio_modes=sum(modes),audio_mode_samples=work)

def verify_manifest(job,manifest):
    expected=plan(job,manifest.get("fps"))
    for key in FIELDS:
        if key not in expected: assert key not in manifest,key
    for key,value in expected.items():
        got=manifest[key]
        assert type(got) is type(value) and got==value,key
    if "fps" in manifest:
        assert type(manifest["audio_samples_per_channel"]) is int
        assert manifest["audio_samples_per_channel"]==sample_count(job["frames"],manifest["fps"])
    return expected

def envelope(i,n):
    ramp=max(1,(n-1)//2)
    return min(1,i/min(96,ramp),(n-1-i)/min(480,ramp))

def reference(job):
    p=plan(job)
    assert p
    count=sample_count(job["frames"],job["audio_fps"])
    mix=[0.0]*(2*count)
    for e in job["audio_events"]:
        start,n,f,amp,pan,b,decay,modes,position,contact=e
        f/=1000; amp/=32767; pan/=256; decay/=1000
        position/=256; contact/=1_000_000
        left=math.sqrt((1-pan)/2); right=math.sqrt((1+pan)/2)
        for k,hz in enumerate(frequencies(e),1):
            weight=amp*math.sin(math.pi*k*position)*math.exp(-.5*(math.tau*hz*contact/4)**2)/k
            damping=decay+.16*(k-1)+.0007*(hz-f)
            for i in range(n):
                sample=weight*math.exp(-damping*i/RATE)*math.sin(math.tau*hz*i/RATE)*envelope(i,n)
                at=2*(start+i)
                mix[at]+=sample*left; mix[at+1]+=sample*right
    peak=max(map(abs,mix),default=0)
    if peak>.95: mix=[v*.95/peak for v in mix]
    return mix

def read_pcm(path,frames,fps):
    count=sample_count(frames,fps)
    with wave.open(str(path),"rb") as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(2,2,RATE,count)
        raw=f.readframes(count)
    assert len(raw)==4*count
    return raw

def verify_pcm(path,job,fps):
    raw=read_pcm(path,job["frames"],fps)
    p=plan(job,fps)
    if not p:
        assert raw==bytes(len(raw)), "legacy soundtrack must be silent"
    else:
        values=reference(job)
        actual=struct.iter_unpack("<h",raw)
        # WAV quantization may round or truncate; allow one signed PCM LSB.
        for i,((got,),v) in enumerate(zip(actual,values)):
            assert abs(got-v*32767)<=1.01,(i,got,v)
    return raw
