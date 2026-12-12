"""Independent fractional integral of a piecewise constant musical tempo."""
from fractions import Fraction
def validate(ppq,tempo,keys):
    assert type(ppq) is int and 24<=ppq<=960
    assert type(tempo) is int and 100000<=tempo<=3000000
    assert isinstance(keys,list) and 1<=len(keys)<=32
    prev=-1
    for key in keys:
        assert isinstance(key,list) and len(key)==2 and all(type(v) is int for v in key)
        tick,t=key
        assert prev<tick<=1000000 and 100000<=t<=3000000
        prev=tick
    assert keys[0]==[0,tempo]
def sample(tick,ppq,tempo,keys):
    validate(ppq,tempo,keys)
    assert type(tick) is int and 0<=tick<=1000000
    total=Fraction(0)
    for i,(start,speed) in enumerate(keys):
        stop=min(tick,keys[i+1][0] if i+1<len(keys) else tick)
        if stop>start: total+=Fraction((stop-start)*speed*48,ppq*1000)
    return (2*total.numerator+total.denominator)//(2*total.denominator)
