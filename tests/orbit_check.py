"""Independent checks of material binding, occlusion, framing, motion and audio."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import wave

from film_test_io import read

if not __debug__:
    raise SystemExit('Run with Python assertions enabled')
kit=Path(sys.argv[1]).resolve()
es=('Un video de tres esferas, jade a la izquierda, cobre al centro y perla a la derecha, '
    'luz natural, primer plano, órbita hacia la derecha.')
en=('A video of three spheres, copper in the center, pearl on the right, jade on the left, '
    'natural light, close up, orbit right.')


def job(prompt, mode='plan', reject=False):
    p=subprocess.run(['sh','orbit.sh',mode,'256','731',prompt],cwd=kit,
                     text=True,capture_output=True,timeout=180)
    if reject:
        assert p.returncode and not p.stdout and 'nex:' in p.stderr, p.stderr
        return
    assert p.returncode==0, p.stderr
    result=json.loads(p.stdout)
    folder=kit/result['job']
    assert (folder/'prompt.txt').read_text()==prompt
    assert json.loads((folder/'plan.json').read_text())==result['plan']
    if mode=='plan':
        assert not list(folder.glob('*.png'))
        return result['plan']
    return folder


def positions(i,zoom):
    for j in [-1,0,1]:
        t=math.tau*(i/48+j/3)
        z=math.cos(t)
        x=128+256*zoom*.293*math.sin(t)*(1+.13*z)
        y=72+256*zoom*(-.066+.067*z+.022*math.sin(2*t+.8))
        radius=256*zoom*.121*(1+.13*z)
        yield x,y,radius,z


def material(data,x,y):
    k=(round(y)*256+round(x))*3
    r,g,b=data[k:k+3]
    if g>r+20 and b>r+10:
        return 'jade'
    if r>b+35 and r>g+20:
        return 'copper'
    assert min(r,g,b)>85, (r,g,b)
    return 'pearl'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


a=job(es)
assert a==job(en)
assert [a[k] for k in ('left','center','right')]==['jade','copper','pearl']
assert a['direction']=='right' and a['frames']==48
assert job(en.replace('close up','wide shot'))['zoom']<a['zoom']<a['requested_zoom']
for bad in [en.replace('jade','pearl'),en.replace('right, jade','left, jade'),
            en+' without shadows',es+' órbita hacia la izquierda',es.replace('video','foto'),
            en.replace('copper in the center,',''),es+' luz tenue',en+' $(id)']:
    job(bad,reject=True)
clip=job(es,'render')
other=job(en.replace('orbit right','orbit left'),'render')
assert len(list(clip.glob('frame_*.png')))==48
assert len(list(other.glob('frame_*.png')))==48
assert digest(clip/'requested.png')!=digest(clip/'before.png')
assert min(min(x,256-x,y,144-y)-r for x,y,r,z in positions(0,1.48))<0
zoom=a['zoom']
occlusions=0
for i in range(48):
    frame=clip/f'frame_{i:03}.png'
    rgb=read(frame,256,144)
    reverse=read(other/f'frame_{(-i)%48:03}.png',256,144)
    assert max(abs(x-y) for x,y in zip(rgb,reverse))<=1, i
    if i==0:
        y=sorted((54*r+183*g+19*b+128)//256 for r,g,b in zip(rgb[::3],rgb[1::3],rgb[2::3]))
        assert abs(y[27647]-72)<=3
    places=list(positions(i,zoom))
    for j,(x,y,r,z) in enumerate(places):
        assert min(x,256-x,y,144-y)-r >= 256*.04-1e-6
        if all(d<=z or math.hypot(x-u,y-v)>s+2 for u,v,s,d in places):
            assert material(rgb,x,y)==['jade','copper','pearl'][j], (j,i)
    if i in (12,28,44):
        x,y,_,_=min(places,key=lambda p:p[3])
        assert material(rgb,x,y)=={12:'jade',28:'pearl',44:'copper'}[i]
        occlusions+=1
assert occlusions==3
for path in (clip,other):
    with wave.open(str(path/'resonance.wav')) as pcm:
        assert (pcm.getnchannels(),pcm.getnframes(),pcm.getframerate())==(2,48000,24000)
        assert any(pcm.readframes(48000))
    print(digest(path/'scene.avi'))
still=job('Photo of three spheres, pearl on the left, jade in the center, copper on the right, wide shot, bright light','render')
image=read(still/'frame_000.png',256,144)
assert [material(image,x,y) for x,y,_,_ in positions(0,.78)]==['pearl','jade','copper']
assert not (still/'scene.avi').exists() and not (still/'requested.png').exists()
print('PASS 48 frames each way, occlusion, framing, material order, light and stereo')
