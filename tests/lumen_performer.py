"""Audit the reverse angle of the Iria/Eli demo against decoded source RGB."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from lumen_eyes import Geometry,HERE,ROOT,audio,clock,content,control,digest,m
from lumen_moment import audit
from lumen_rgb import raw,read,receipt
from chart import full,orbit,paths
from continuity import ENV,vector
from creator_rgb import decode


def test_views(exe):
    # Keep the first complete shot, including when a later shot is longer.
    a,b=[0,0,0],[1,0,0]
    fourth=[b,[1,-4.99,.04],[1,5,0],[1,0,.041],[1,-5,0],b,b]
    good=[([b,b,a,a,a]+fourth+[a]+[b]*10,1,[5,10,11]),
          ([b]+[a]*3+[b]*4,0,[1,2,3]),
          ([a,b,b,b,a]+[b]*7,1,[1,2,3])]
    bad=[([b,b,a,b,b],1),([b,a,a,a,b],1),([a]*3,1),
         ([b,b,[1,0,.041]],1),([a,a,[0,-5,0]],0),([a,a,[0,5,0]],0),
         ([a]*3,2),([a]*2,0),([a]*281,0),([a]*3,False),([[0,None,0]]*3,0)]
    # Invalid tails are still invalid even if the first shot could be used.
    bad.extend(([a]*3+[end],0) for end in ([1,40,0],[1,0,1.01],[2,0,0],[1,0,-.01],[0,1]))
    with tempfile.TemporaryDirectory() as t:
        for mode in ('run','interpret'):
            def run(rows,role):
                (Path(t)/'front.json').write_text(json.dumps([rows,role]))
                return subprocess.run([exe,mode,HERE/'front.nex'],cwd=t,env=ENV,
                                      capture_output=True,timeout=30)
            for rows,role,expected in good:
                result=run(rows,role)
                assert result.returncode==0,result.stderr
                assert vector(result.stdout.strip(),3).tolist()==expected
            for rows,role in bad:
                result=run(rows,role)
                assert result.returncode!=0 and not result.stdout,(mode,rows,role)
    print(json.dumps(dict(engines=2,accepted=2*len(good),rejected=2*len(bad))))


def check_eyes(chart,row,changed):
    # Evaluate membership only at changed pixels. Invert the original Eli
    # rig's axes independently of the renderer. Each eye must be active.
    where=full(chart.sample(row)[...,:2])[changed]
    covered=np.zeros(len(where),bool)
    for x,y,r,h,t in chart.rig['eyes']:
        dx,dy=(where-[x,y]).T
        u=(dx*np.cos(t)+dy*np.sin(t))/r
        v=(dy*np.cos(t)-dx*np.sin(t))/h
        if row[11]>.04:
            mask=(abs(u)<1.17)&(v> -1.99)&(v<2.45)
        else:
            mask=(abs(u)<1.05)&(v> -1.17)&(v<1.92)
        assert mask.any()
        covered|=mask
    assert covered.all()


def check(exe,scene,cast,pairs,job):
    ctrl=scene/'scene/control'
    base,specs,rows,_=control(exe,ctrl)
    source=receipt(scene/'turn')
    turn=job/'turn'
    doc=receipt(turn)
    proof=doc['identity']['continuity']
    assert source['identity']['lumen']['actor']=='iria'
    assert doc['identity']==dict(source['identity'],continuity=proof)
    assert base['identity']['take']['job']['pair']==['iria','eli']
    assert base['identity']['rows']==doc['identity']['rows']
    assert proof['control']==digest(ctrl/'result.json') and proof['parent']==digest(scene/'turn/result.json')
    assert proof['input']=='decoded-h264' and proof['driver']==digest(ROOT/'ojos')
    assert proof['version']=='nex-eyes/1' and proof['nex']==digest(exe)
    assert proof['cornea'] and proof['pestanas'] and proof['wet']
    assert not proof['lids_only'] and not proof['skin']
    assert doc['lens']['fixation']['cue']==proof['fixation']==dict(start=-1,stop=-1,reflection=100)
    for name in ('front.nex','ocular.py','cap.py','eyelid.py','lash.nex','lashes.py'):
        assert proof['programs'][name]==digest(HERE/name)
    assert all(run['unet']==0 for run in doc['runs']) and sum(run['count'] for run in doc['runs'])==280

    spec,request=specs[1]
    plate_path=paths(cast,spec)[0]/'plate.json'
    plate=m.manifest(plate_path)
    side=m.manifest(orbit.keypath(cast,spec,request)/'side.json')
    assert content(side)==base['identity']['inputs'][1]
    assert side['identity']['plate']==digest(plate_path)
    fit=plate['info']['fit']
    assert fit['subject']!=source['identity']['lumen']['subject']
    assert proof['performer']==dict(actor='eli',role=1,subject=fit['subject'],plate=digest(plate_path))

    views=doc['lens']['views']
    assert views==[82,93,104] and np.all(rows[82:105,0]==1)
    assert all(abs(rows[k,1])<5 and rows[k,11]<=.04 for k in views)
    centers=[126,226,270]
    ticks={k for k,row in enumerate(rows) if row[0]==1 and row[11]>.04}
    assert ticks=={k for c in centers for k in range(c-1,c+4)}
    assert all(rows[k,11]==1 for k in centers)
    assert rows[126,1]<-30 and rows[226,1]<-30 and rows[270,1]==0

    movie=scene/'kit/film.mp4'
    assert digest(movie)==source['exports']['film.mp4']
    hashes=[]
    protected=edited=pixels=0
    chart=Geometry(exe,cast,base['identity'],specs,1,fit['subject'])
    try:
        assert chart.rig==fit['rig'] and chart.style==fit['style']
        with tempfile.TemporaryDirectory() as t:
            inputs=decode(movie,t)
            for k,(row,item,old) in enumerate(zip(rows,doc['frames'],source['frames'])):
                path=Path(t)/f'frame_{k:03d}.png'
                hashes.append(digest(path))
                delta=(raw(turn,doc,k)!=read(path)).any(-1)
                count=int(delta.sum())
                eyes=dict(changed=count,input=hashes[-1],original=old['sha256'])
                assert item==dict(old,sha256=item['sha256'],eyes=eyes)
                assert (item['tick'],item['role'],item['yaw'])==(k,row[0],row[1])
                if row[0]==0:
                    assert count==0 and item['sha256']==hashes[-1]
                    protected+=1
                else:
                    check_eyes(chart,row,delta)
                    edited+=1
                    pixels+=count
        assert (protected,edited)==(147,133)
        assert content(hashes)==proof['frames']
    finally:
        chart.close()

    stems=doc['audio']['stems']
    assert len(stems)==4 and stems==source['audio']['stems']==base['audio']['stems']
    for folder in (scene/'kit',turn,job/'kit'):
        for stem,sha in stems.items():
            assert digest(folder/(stem+'.wav'))==sha
    assert audio(movie)==audio(job/'kit/film.mp4')
    assert digest(job/'kit/film.mp4')==digest(turn/'film.mp4')==doc['exports']['film.mp4']
    clock(job/'kit/film.mp4',True)
    for center in centers:
        folder=pairs/str(center)/'pestanas'
        preview=m.manifest(folder/'receipt.json')
        expected=set(views)|set(range(center-10,center+10))
        assert preview['inputs']=={str(k):inputs[str(k)][1] for k in expected}
        assert preview['method']==dict(proof,frames=content(preview['inputs']))
        audit(exe,folder,turn,ctrl,str(center),20)
    print(json.dumps(dict(actor='eli',views=views,centers=centers,protected=protected,
                          edited=edited,pixels=pixels,stems=len(stems),aac=True,pcm=True,unet=0)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--job',nargs=4,type=Path,metavar=('SCENE','CAST','PAIRS','FULL'))
    args=parser.parse_args()
    if args.job:
        check(args.nex.resolve(),*args.job)
    else:
        test_views(args.nex.resolve())
