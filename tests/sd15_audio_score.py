"""Independent rational musical timeline and equal-tempered note compiler."""
from fractions import Fraction
import math
from sd15_string_design import compile_event

FIELDS=("audio_tempo_milli","audio_tempo_map","audio_ticks_per_beat","audio_tuning_mhz")

def grid(bpm,tpq):
    assert type(bpm) is type(tpq) is int
    assert 20000<=bpm<=400000 and 24<=tpq<=9600
    return Fraction(48000*60000,bpm*tpq)

def tempo_map(tpq,keys):
    assert type(tpq) is int and 24<=tpq<=9600
    assert isinstance(keys,list) and 1<=len(keys)<=32
    prev=-1
    for key in keys:
        assert isinstance(key,list) and len(key)==2 and all(type(v) is int for v in key)
        assert prev<key[0]<=480000 and 150000<=key[1]<=3000000
        prev=key[0]
    assert keys[0][0]==0
    return (tpq,keys)

def unrounded(g,tick):
    assert type(tick) is int and 0<=tick<=480000
    if isinstance(g,Fraction): return g*tick
    tpq,keys=g
    total=Fraction(0)
    for i,(start,us) in enumerate(keys):
        if start>=tick: break
        end=min(tick,keys[i+1][0]) if i+1<len(keys) else tick
        total+=Fraction((end-start)*us*48000,1000000*tpq)
    return total

def boundary(g,tick):
    assert type(tick) is int and 0<=tick<=480000
    s=unrounded(g,tick)
    return (2*s.numerator+s.denominator)//(2*s.denominator)

def span(g,start,duration):
    assert type(start) is type(duration) is int and duration>=1
    a,b=boundary(g,start),boundary(g,start+duration)
    assert b-a>=2
    return a,b-a

def pitch(note,cents,tuning):
    assert type(note) is type(cents) is type(tuning) is int
    assert 0<=note<=127 and -100<=cents<=100 and 400000<=tuning<=480000
    hz=math.floor(tuning*2**((note-69)/12+cents/1200)+.5)
    assert 20000<=hz<=12000000
    return hz

def score_fields(job):
    names=[k for k in ("audio_score","audio_string_score") if k in job]
    assert len(names)<=1
    if not names:
        assert not any(k in job for k in FIELDS)
        return None
    assert "audio_events" not in job and "audio_string_designs" not in job
    name=names[0]
    notes=job[name]
    assert isinstance(notes,list) and len(notes)<=32
    assert ("audio_tempo_milli" in job)!=("audio_tempo_map" in job)
    tpq=job["audio_ticks_per_beat"]
    clock_key="audio_tempo_milli" if "audio_tempo_milli" in job else "audio_tempo_map"
    clock=job[clock_key]
    tuning=job.get("audio_tuning_mhz",440000)
    g=grid(clock,tpq) if clock_key=="audio_tempo_milli" else tempo_map(tpq,clock)
    pitch(69,0,tuning)
    events=[]
    for note in notes:
        assert isinstance(note,list) and len(note)==(15 if name=="audio_string_score" else 11)
        assert all(type(v) is int for v in note)
        start,duration=span(g,note[0],note[1])
        frequency=pitch(note[2],note[3],tuning)
        if name=="audio_string_score":
            spec=[start,duration,*note[4:8],0,frequency,*note[8:]]
            events.append(compile_event(spec)[0])
        else: events.append([start,duration,frequency,*note[4:]])
    return dict(audio_source="physical-string-score/1" if name=="audio_string_score" else "note-score/1",
                audio_ticks_per_beat=tpq,audio_tuning_mhz=tuning,
                audio_resolved_events=events,**{clock_key:clock})
