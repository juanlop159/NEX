"""Compare matched Inés turns through the complete decode, without retouching either output."""
import sys,argparse
from pathlib import Path
import numpy as np
import cv2
import hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'tests'))
import acting_movie
from acting_platform_movie import metadata,decode,frame,verify
from acting_ambient_movie import measure,gradient,regions
from wide_export import audio_hash
from panorama import View

if not __debug__:
    raise SystemExit('enable assertions')
parser=argparse.ArgumentParser(description=__doc__)
for name in ('nex','night','control','study'):
    parser.add_argument(name,type=Path)
args=parser.parse_args()
control,study=args.control,args.study
x,y=control/'metro',study/'metro'
a,ah=metadata(x)
z,zh=metadata(y)
u,uh=metadata(control/'i')
w,wh=metadata(study/'i')
for key in ('source','stages','timing','plan','alignment','rain','side','cue','gesture','iris','reflections'):
    assert u.get(key)==w.get(key),key
# Render cost and contrast of the moving matte are measurements.
# Check audio data and framing themselves, then report both diagnostics.
assert dict(u['audio'],seconds=w['audio']['seconds'])==w['audio']
for wav,checksum in u['audio']['stems'].items():
    for item in (control,study):
        assert hashlib.sha256((item/'i'/(wav+'.wav')).read_bytes()).hexdigest()==checksum
assert dict(a['camera'],contrast=z['camera']['contrast'])==z['camera']
for key in ('ambient','finish','fiber','cloth'):
    assert a['request'][key]==z['request'][key],key
assert a['request']['film']==uh and z['request']['film']==wh
old,t=verify(x,a,160)
new,t2=verify(y,z,160)
assert t==t2 and len(t[1])==376
v=View(args.nex.resolve(),args.night,control/'i',[0,0,0])
h,j=hashlib.sha256(),hashlib.sha256()
png,movie=[],[]
tipface={}
counts=[]
records=[]
def displacement(src,target,rect):
    x,y,r,s=rect
    # Match the same crop within a wide independent search window.
    a=gradient(src)[y:s,x:r]
    b=gradient(target)[y-10:s+10,x-72:r+72]
    score=cv2.matchTemplate(b,a,cv2.TM_CCORR_NORMED)
    row,col=map(int,np.unravel_index(score.argmax(),score.shape))
    return [col-72,row-10,float(score[row,col])]

with decode(x) as first,decode(y) as other:
    for k in range(160):
        p,q,_=frame(old[k],a['frames'][k],h,first)
        r,s,_=frame(new[k],z['frames'][k],j,other)
        uv=v.model.project(v.turns[k],v.motion[k])[0]
        assert u['frames'][k]['signal']==w['frames'][k]['signal']
        assert u['frames'][k]['controls']==w['frames'][k]['controls']
        for box in list(regions(uv,v.eyes,v.model.head.rig,0))[:3]:
            assert np.array_equal(p[box],r[box]),('face',k)
            png.append(measure(p[box],r[box]))
            movie.append(measure(q[box],s[box]))
        assert np.array_equal(p[:,584:],r[:,584:]),('wall',k)
        counts.append(int(np.any(p!=r,axis=2).sum()))
        if k in (28,76):
            tipface[k]=[i.copy() for i in [p,r,q,s]]
        records.append(displacement(p,r,(404,251,474,342)))
assert h.hexdigest()==a['export']['rgb'] and j.hexdigest()==z['export']['rgb']
def delta(box):
    return [displacement(before,after,box) for before,after in zip(tipface[28],tipface[76])]
hair,lip=delta((404,251,474,342)),delta((229,290,270,318))
def peak(scores):
    return [len(scores),max(r[0] for r in scores),min(r[1] for r in scores)]
out=dict(frames=160,original=a['export']['mp4'],experimental=z['export']['mp4'],
         elapsed_audio=[u['audio']['seconds'],w['audio']['seconds']],
         contrast=[a['camera']['contrast'],z['camera']['contrast']],order=['old_png','new_png','old_h264','new_h264'],hair=hair,lip=lip,
         png=peak(png),h264=peak(movie),changed=int(np.count_nonzero(counts)),max_pixels=max(counts),
         max_motion=int(np.abs(np.diff([r[0] for r in records])).max()),
         packets=len(t[1]),audio=audio_hash(t),min_step=w['minimum_step'])
print(json.dumps(out,allow_nan=False),flush=True)
assert 3<=-hair[1][0]<=6 and 3<=-hair[3][0]<=6 and hair[0][0]==hair[2][0]==0
assert lip[0][:2]==lip[1][:2] and peak(movie)[1]==0 and w['minimum_step']>.12
