"""Independent rational musical timeline and equal-tempered note compiler."""
from fractions import Fraction
import math
from sd15_string_design import compile_event

FIELDS=("audio_tempo_milli","audio_ticks_per_beat","audio_tuning_mhz")

def grid(bpm,tpq):
    assert type(bpm) is type(tpq) is int
    assert 20000<=bpm<=400000 and 24<=tpq<=9600
    return Fraction(48000*60000,bpm*tpq)

def boundary(g,tick):
    assert type(tick) is int and 0<=tick<=480000
    s=g*tick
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
    bpm=job["audio_tempo_milli"]; tpq=job["audio_ticks_per_beat"]
    tuning=job.get("audio_tuning_mhz",440000)
    g=grid(bpm,tpq); pitch(69,0,tuning)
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
                audio_tempo_milli=bpm,audio_ticks_per_beat=tpq,audio_tuning_mhz=tuning,
                audio_resolved_events=events)
