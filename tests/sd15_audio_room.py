"""Independent feed-forward stereo room impulse response and work bounds."""
def plan(count,taps):
    assert type(count) is int and 2<=count<=480000
    assert isinstance(taps,list) and 1<=len(taps)<=8
    previous=0; total=0; work=0
    for tap in taps:
        assert isinstance(tap,list) and len(tap)==3 and all(type(v) is int for v in tap)
        delay,gain,exchange=tap
        assert previous<delay<count and delay<=24000
        assert 0<abs(gain)<=16384 and exchange in (0,1)
        previous=delay; total+=abs(gain); work+=count-delay
    assert total<=32767 and work<=2_000_000
    return dict(audio_room_mode="early-reflections/1",audio_room_taps=len(taps),
                audio_room_max_delay_samples=previous,audio_room_sample_pairs=work)

def apply(dry,taps):
    assert len(dry)%2==0
    plan(len(dry)//2,taps)
    # Use sample-major FIR sum, independent of the NEX tap-major traversal.
    out=[]
    for i in range(len(dry)//2):
        for channel in (0,1):
            value=dry[2*i+channel]
            for delay,gain,exchange in taps:
                if i>=delay: value+=gain/32767*dry[2*(i-delay)+(channel^exchange)]
            out.append(value)
    return out
