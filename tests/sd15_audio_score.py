"""Independent integer timing and equal-tempered score compiler."""
import math
from fractions import Fraction
def rounded(x): return (2*x.numerator+x.denominator)//(2*x.denominator)
def sample(tick,ppq,tempo):
    assert type(tick) is int and 0<=tick<=1000000
    assert type(ppq) is int and 24<=ppq<=960
    assert type(tempo) is int and 100000<=tempo<=3000000
    return rounded(Fraction(tick*tempo*48,ppq*1000))
def pitch(note,a4):
    assert type(note) is int and 0<=note<=127
    assert type(a4) is int and 400000<=a4<=480000
    return math.floor(a4*2**((note-69)/12)+.5)
def compile_score(score,frames,fps):
    from sd15_sequence_audio import sample_count,validate_event
    assert isinstance(score,list) and len(score) in (5,6)
    ppq,tempo,a4,voices,notes=score[:5]
    from sd15_audio_tempo import validate,sample as timed_sample
    keys=score[5] if len(score)==6 else [[0,tempo]]
    validate(ppq,tempo,keys)
    sample(0,ppq,tempo); pitch(69,a4)
    assert isinstance(voices,list) and 1<=len(voices)<=8
    assert isinstance(notes,list) and len(notes)<=32
    for voice in voices:
        assert isinstance(voice,list) and len(voice) in (7,11) and all(type(v) is int for v in voice)
        if len(voice)==7:
            amp,pan,b,decay,modes,pos,contact=voice
        else:
            length,diam,rho,e,mass,stiffness,amp,pan,decay,modes,pos=voice
            assert 10000<=length<=3000000 and 50<=diam<=5000
            assert 500<=rho<=22000 and 100<=e<=500000
            assert 1<=mass<=100000 and 100<=stiffness<=10000000
            contact=math.floor(math.pi*math.sqrt(mass*1e-6/stiffness)*1e6+.5)
            b=0
        validate_event([0,2,440000,amp,pan,b,decay,modes,pos,contact],48000)
    count=sample_count(frames,fps)
    result=[]
    for note in notes:
        assert isinstance(note,list) and len(note)==5 and all(type(v) is int for v in note)
        a,b,key,velocity,voice=note
        assert b>a and 1<=velocity<=127 and 0<=voice<len(voices)
        v=voices[voice]
        start=timed_sample(a,ppq,tempo,keys)
        end=timed_sample(b,ppq,tempo,keys)
        target=pitch(key,a4)
        if len(v)==7:
            amp,*rest=v
            event=[start,end-start,target,rounded(Fraction(amp*velocity**2,127**2)),*rest]
        else:
            from sd15_string_design import compile_event
            length,diam,rho,e,mass,stiffness,amp,pan,decay,modes,pos=v
            event,_=compile_event([start,end-start,length,diam,rho,e,0,target,mass,stiffness,
                                   rounded(Fraction(amp*velocity**2,127**2)),pan,decay,modes,pos])
        validate_event(event,count)
        result.append(event)
    return result
