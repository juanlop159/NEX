"""A second 160-tick clock, mirrored framing and rain, compared to the original platform."""
import argparse
import hashlib
import json
from pathlib import Path

from acting_journey_projection import audit
from acting_journey_movie import blink_cuts,mae
from acting_platform_movie import decode,frame,metadata,verify
from wide_export import packets


def check(exe,night,square,platform,route):
    (take,h),(control,_),(variant,_)=map(metadata,(square,platform,route))
    assert take['plan']['beats']==[23,76,130] and take['rain'] and take['plan']['frames']==160
    assert take['plan']['turns']==[-15,12,0]
    n=160
    info=variant['request']
    assert info['film']==h and info['source']==take['source'] and info['unet']==0
    assert variant['camera']==control['camera'] and variant['camera']['x']==384
    assert info['platform']==control['request']['platform']
    cuts=blink_cuts(take,n)
    assert cuts==info['journey']['cuts']==[54,91]
    files,sound=verify(route,variant,n)
    assert sound==packets(square/'film.mp4',n,(512,512))
    assert len(files)==len(variant['frames'])==len(take['frames'])==n
    previous=[]
    jumps=[[],[]]
    rgb=hashlib.sha256()
    max_error=0.
    # Keep the three original fixed windows as diagnostics. Counts include
    # overlaps and even the platform contains background in these windows.
    guard=audit(exe,night,square,platform,route,
                diagnostics=((212,132,368,263),(199,146,287,207),(287,141,372,201)))
    with decode(route) as pipe:
        for k,f in enumerate(files):
            row=variant['frames'][k]
            assert row['input']==take['frames'][k]['sha256']==control['frames'][k]['input']
            png,video,error=frame(f,row,rgb,pipe)
            max_error=max(error,max_error)
            if k>=cuts[-1]:
                assert row['sha256']==control['frames'][k]['sha256'],k
            views=[png[:,:280],video[:,:280]]
            if previous:
                for i,(old,new) in enumerate(zip(previous,views,strict=True)):
                    if mae(old,new)>=6:
                        jumps[i].append(k)
            previous=views
    assert jumps==[cuts,cuts],jumps
    assert rgb.hexdigest()==variant['export']['rgb']
    assert variant['reused']==[0,53,54,90,91,159]
    print(json.dumps(dict(cuts=cuts,unchanged_faces=n,unchanged_eyes=2*n,exact_end=n-cuts[-1],
                          projection=guard,
                          samples=n*2400,aac=len(sound[1]),mae=max_error,mp4=variant['export']['mp4'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','night','square','platform','route'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    check(a.nex.resolve(),a.night.resolve(),a.square,a.platform,a.route)
