"""Independent beat, angle, light, failure and command-line checks for Dirige."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/acting'))
from performance import program,compile_take,geometry,HERE

LONG='izq18 duda der16 sonriex2 frente calma piano largo'
SHORT='der20 alerta izq20 duda frente sonrie cuerdas'


def test_score(nex):
    for name,other,angles,beats,voice in [
        (LONG,'left18 doubt right16 smilex2 front calm piano long',[-18,16,0],[28,98,238],5),
        (SHORT,'right20 alert left20 doubt front smile pluck',[20,-20,0],[23,76,130],1),
        ('frente calma pad','front calm pad',[0],[28],2)]:
        a=program(nex,name)
        assert a==program(nex,other,'interpret')==program(nex,name,'interpret')
        plan,spec,rows,signals,cue=compile_take(nex,name,1,33,False)
        # Independently apportion the duration by cumulative weights.
        weights=[1,2,1] if name==LONG else [1]*len(angles)
        bounds=[math.floor(plan['frames']*sum(weights[:j])/sum(weights)+.5) for j in range(len(weights)+1)]
        assert beats==[a+3+min(25,(b-a-6)*43//100) for a,b in zip(bounds,bounds[1:])]
        assert plan['turns']==angles and plan['beats']==beats and plan['voice']==voice,(name,plan)
        n=280 if name==LONG else 160
        assert plan['frames']==n and plan['samples']==n*2400 and len(signals)==len(rows)==n+1
        assert plan['accent']==(91 if n==280 else 52) and not rows[[0,n]].any()
        assert np.all(np.abs(signals[:,4])<=20) and np.all((signals[:,3]>=.30)&(signals[:,3]<=.53))
        assert [i for i,r in enumerate(rows) if r[8]==1]==spec['blinks']
        for (beat,angle),pose,note in zip(zip(beats,angles,strict=True),spec['cues'],a[2],strict=True):
            assert abs(signals[beat,4]-angle)<1e-10
            assert note[0]==beat and note[-1]==voice and note[4]==angle/32 and note in cue['notes']
            assert abs(rows[beat,2]-pose[6])<1e-12 and abs(rows[beat,3]-pose[7])<1e-12
            if angle:
                start=round(20*pose[0])
                assert rows[start+1,0]*angle>0 and signals[start+1,4]==0
        if name==LONG:
            assert [r[1] for r in a[2]]==[58,69,62]
            assert [round(v[0]*20) for v in a[0]['cues']]==[3,73,213]
            assert sum(1 for v in signals if abs(v[4]-16)<1e-12)>60
    bad=['izq21 duda piano','izq0 calma pad','left02 smile piano','front smile bass',
         'left3 calm','frente canta pad','izq18x duda piano','izq5 alertaX2 pad',
         'right9 doubtx4 pad','front calm pad long long','front x3 pad',
         'front smilex3 front alert front alert front alert pad','front smile '*8+'pad long',
         'front calm pad plus','front calmx pad','frente alerta\npiano','front smilex2x2 pad']
    for mode in ('run','interpret'):
        for line in bad:
            try:
                program(nex,line,mode)
            except ValueError:
                pass
            else:
                raise AssertionError(line)
    return len(bad)


def test_rays(nex):
    lights=np.array([[x,y,w,.46,z] for x in [-1.4,-.35,0,.4,1.4] for y in [-.48,-.18]
                     for w in [0,.5,1] for z in [-20,-9,0,11,20]])
    result=geometry(nex,lights)
    assert np.array_equal(result,geometry(nex,lights,'interpret'))
    worst=0.
    for light,packet in zip(lights,result,strict=True):
        x,y,_,_,yaw=light
        for k,sign in enumerate((-1,1)):
            angle=math.radians(yaw)
            axis=np.array([math.cos(angle),0.,-math.sin(angle)])
            for j,pos in enumerate(([5*x,5*y,5*.87],[-1.63*7,-.66*7,.54*7])):
                offset=np.array(pos)-axis*sign/2
                direction=offset/np.linalg.norm(offset)
                h=direction+[0,0,1]
                h/=np.linalg.norm(h)
                u=np.clip((-sign*(axis@direction)-.08)/.78,0,1)
                flux=(1-.51*(u*u*u+3*u*u*(1-u)))*min(1,np.dot(pos,pos)/(offset@offset))
                expected=[1.43*h[0],1.43*h[1],flux,h[2]]
                worst=max(worst,float(np.max(np.abs(packet[k,j]-expected))))
    assert worst<1e-12,worst
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ('run','interpret'):
            for wrong in [[],[[0.,0.,1.,.4,21]],[[1.41,0.,0.,.4,0]],[[1,0,0,.29,0]],[[0,0,0,.4]]]:
                (Path(tmp)/'rays.json').write_text(json.dumps(wrong))
                proc=subprocess.run([nex,mode,HERE/'light.nex'],cwd=tmp,timeout=20,capture_output=True)
                assert proc.returncode and not proc.stdout
    return dict(samples=len(lights),max_error=worst,invalid_per_engine=5)


def cli(nex):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        source=folder/'source'
        source.mkdir()
        link=folder/'linked'
        link.symlink_to(source,target_is_directory=True)
        def invoke(*args):
            return subprocess.run([ROOT/'dirige','--nex',nex,*args],cwd=folder,capture_output=True,timeout=20)
        plan=invoke(LONG)
        assert plan.returncode==0 and json.loads(plan.stdout)['beats']==[28,98,238]
        out=folder/'dest'
        invalid=[(SHORT,'--iris'),(SHORT,'--cine'),(SHORT,'--iris','--audio','-o',out),
                 (SHORT,'--cine','--audio','-o',out),(SHORT,'--parpado'),(SHORT,'--audio','--parpado','-o',out),
                 (SHORT,'--foto','5'),('izq42 duda piano',),(source,SHORT),
                 (SHORT,'--audio','--reflejos','-o',out),(source,SHORT,'--foto','2,2','-o',out),
                 (link,SHORT,'--weights',source,'-o',out),
                 (source,SHORT,'--weights',source,'--cache',source,'-o',out),
                 (source,SHORT,'--weights',source,'--cache',out,'-o',out),
                 (source,SHORT,'--weights',source,'-o',out),(source,SHORT,'-o',source)]
        for args in invalid:
            p=invoke(*args)
            assert p.returncode!=0 and b'Traceback' not in p.stderr and not out.exists(),p
        return len(invalid)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    nex=parser.parse_args().nex.resolve()
    print(json.dumps(dict(engines=2,rejected_per_engine=test_score(nex),light=test_rays(nex),cli=cli(nex))))
