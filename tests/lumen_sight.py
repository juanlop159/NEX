"""Audit stage directions and paired glint / camera interventions on actual NEX movies."""
import argparse
from pathlib import Path
import json
import tempfile

import numpy as np

from lumen_eyes import HERE, Geometry, Image, control, digest, m
from lumen_aim import point, obs
from lumen_disk import X,Y,detect,frames
from lumen_transport import inverse,sample
from lumen_fixation import rotate
from cap import chief
from chart import full,content
from fixation import setup
from ocular import packets


def angular(a,b):
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b)))


def directions(exe,tmp,chart,rows,doc):
    config=doc['identity']['continuity']
    cue=config['fixation']
    aimed,lamps,angles,w=setup(exe,tmp,rows,chart.rig,chart.role,cue)
    rays=chief(exe,tmp,chart.rig,aimed,angles=angles)
    original=chief(exe,tmp,chart.rig,rows)
    proof=doc['lens']['fixation']
    assert proof==dict(version='nex-fixation/1',cue=cue,angles=angles,
                       axes=content(rays.tolist()),lights=content(lamps.tolist()),
                       envelope=content(w.tolist()))
    # Forward projection via Body.project and Mesh.screen. Use the mesh's
    # actual basis here instead of reading a roll from the program output.
    c,s=chart.body.mesh.c,chart.body.mesh.s
    basis=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    view=np.array([0.,0.,1.])
    before,after,light,aim=[],[],[],[]
    for k,r in enumerate(rows):
        if r[0]!=chart.role or r[11]>.04:
            continue
        yaw,pitch,roll=np.deg2rad(r[[1,34,35]])
        base=basis@rotate(0,1,roll)@rotate(2,1,pitch)@rotate(2,0,yaw)
        for j,eye in enumerate(chart.rig['eyes']):
            axes=base@basis.T@rotate(0,1,eye[4])
            ref=base@r[44+j*3:47+j*3]
            goal=ref*(1-w[k])+w[k]*view
            before.append(angular(axes@original[k,j,3:6],view))
            after.append(angular(axes@rays[k,j,3:6],view))
            aim.append(angular(axes@rays[k,j,:3],goal))
        for j,v in enumerate(([r[16],r[17],.87],[1.63,-.66,.54])):
            light.append(angular(base@lamps[k,j,:3],np.array(v)))
    assert len(before)==264 and max(after+light+aim)<1.e-9
    return dict(before_max=max(before),before_mean=float(np.mean(before)),camera_max=max(after),
                lamp_max=max(light),target_max=max(aim)),aimed,w


def measure(chart,rows,paths,docs,records,aimed,weights,delivery):
    media='decoded.jsonl' if delivery else 'obs.jsonl'
    markers=[obs(p/media) for p in paths]
    assert all(sorted(t)==list(range(280)) for t in markers)
    active=(rows[:,0]==chart.role)&(rows[:,11]<=.04)
    movies=[frames(p,d,active,delivery) for p,d in zip(paths,docs)]
    observations=[]
    for shots in zip(*movies,strict=True):
        k=shots[0][0]
        assert all(t==k for t,_ in shots)
        uv=full(chart.sample(rows[k])[...,:2])
        for j,(x,y,width,height,t) in enumerate(chart.rig['eyes']):
            c,s=np.cos(t),np.sin(t)
            mesh=np.stack([x+c*X-s*Y,y+s*X+c*Y],-1).astype('f')
            q,valid=inverse(uv,mesh)
            radius=chart.style['eyes'][j][2]
            pupil='leftPupil' if not j else 'rightPupil'
            disks=[detect(sample(frame,q),valid,width,height,radius) for _,frame in shots]
            seen=[]
            for tset in markers:
                face=tset[k]
                if not face or not face.get(pupil):
                    seen.append(None)
                else:
                    a,b=point(uv,face[pupil])-[x,y]
                    seen.append(np.array([a*c+b*s,b*c-a*s]))
            goals=[1.14*width*track[k,44+3*j:46+3*j] for track in aimed]
            def error(v,target):
                return None if v is None else float(np.linalg.norm(v-target))
            def displacement(a,b):
                return None if b is None else error(a,b)
            def report(data):
                return dict(error=[error(v,t) for v,t in zip(data,goals)],
                            shift=displacement(data[0],data[1]),
                            contact=displacement(data[0],data[2]),
                            residual=None if data[0] is None or data[2] is None else
                            float(np.linalg.norm((data[2]-data[0])-(goals[2]-goals[0]))))
            observations.append(dict(tick=int(k),eye=j,angle=float(rows[k,1]),cue=float(weights[k]),
                                 travel=displacement(goals[0],goals[2]),
                                 edge=report(disks),vision=report(seen)))
    def summary(data):
        result={'n':len(data)}
        for method in ('edge','vision'):
            error=[r[method]['error'] for r in data]
            pair=[r[:2] for r in error if None not in r[:2]]
            match=[(r[0],r[2]) for r in error if r[0] is not None and r[2] is not None]
            d=result[method]=dict(detected=[sum(v is not None for v in col) for col in zip(*error)],
                    paired=len(pair),mean=np.mean(pair,0).tolist() if pair else None,
                    camera_paired=len(match),camera_mean=np.mean(match,0).tolist() if match else None)
            for field in ('shift','contact','residual'):
                values=[r[method][field] for r in data if r[method][field] is not None]
                d[field]=float(np.mean(values)) if values else None
        result['target_travel']=float(np.mean([r['travel'] for r in data]))
        return result
    assert len(observations)==264
    medium='mp4' if delivery else 'png'
    records[medium]=observations
    return dict(all=summary(observations),hold=summary([r for r in observations if r['cue']==1]),
                sources=[digest(p/media) for p in paths])


def audit(exe,control_dir,cache,paths,tmp,observe):
    docs=[m.manifest(p/'result.json') for p in paths]
    base,specs,rows,_=control(exe,control_dir)
    d=docs[0]
    cfg=d['identity']['continuity']
    assert cfg['control']==digest(control_dir/'result.json') and cfg['nex']==digest(exe)
    assert cfg['wet'] and cfg['cornea'] and not cfg['skin']
    for filename in ('fixation.py','fixation.nex','cap.py','ocular.py','tear.py'):
        assert cfg['programs'][filename]==digest(HERE/filename)
    assert cfg['fixation']==dict(start=-1,stop=-1,reflection=100)
    assert docs[1]['identity']['continuity']['fixation']==dict(start=-1,stop=-1,reflection=0)
    cue=docs[2]['identity']['continuity']['fixation']
    assert 0<=cue['start']<cue['stop']<=279 and cue['reflection']==100
    actor=d['identity']['lumen']
    for folder,current in zip(paths,docs):
        link=current['identity']['continuity']
        assert current['identity']==dict(d['identity'],continuity=dict(cfg,fixation=link['fixation']))
        assert current['lens']==dict(d['lens'],fixation=current['lens']['fixation'])
        assert len(current['frames'])==len(rows)==280 and current['audio']==d['audio']
        assert digest(folder/'film.mp4')==current['exports']['film.mp4']
        assert current['audio']['aac']==content(packets(folder/'film.mp4'))
        assert all(digest(folder/(name+'.wav'))==h for name,h in d['audio']['stems'].items())
    assert docs[1]['lens']['fixation']==dict(d['lens']['fixation'],cue=docs[1]['identity']['continuity']['fixation'])
    chart=Geometry(exe,cache,base['identity'],specs,0,actor['subject'])
    try:
        angles,aimed,weights=zip(*(directions(exe,tmp,chart,rows,doc) for doc in docs))
        assert np.array_equal(aimed[0],aimed[1])
        changed=glints=0
        for k,row in enumerate(rows):
            group=[doc['frames'][k] for doc in docs]
            files=[p/f'frame_{k:03d}.png' for p in paths]
            for f,path in zip(group,files):
                assert f['tick']==k and f['role']==row[0] and f['sha256']==digest(path)
                assert f['eyes']['input']==group[0]['eyes']['input']
            active=row[0]==0 and row[11]<=.04
            if group[0]['sha256']!=group[1]['sha256']:
                assert active
                with Image.open(files[0]) as a,Image.open(files[1]) as b:
                    assert np.all(np.asarray(a)>=np.asarray(b))
                glints+=1
            if active and weights[2][k]>0:
                assert group[0]['sha256']!=group[2]['sha256']
                changed+=1
            else:
                assert group[0]==group[2]
        assert glints>0 and changed>0
        report=dict(actor=actor['actor'],source=[digest(p/'result.json') for p in paths],
                    geometry=angles,reflection_frames=glints,cue_frames=changed,unchanged=280-changed)
        if observe:
            records={}
            for video in (False,True):
                report['mp4' if video else 'png']=measure(chart,rows,paths,docs,records,aimed,weights[2],video)
            with observe.open('x') as f:
                json.dump(records,f,allow_nan=False,separators=(',',':'))
        return report
    finally:
        chart.close()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('control',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('turns',type=Path,nargs=3,metavar='TURN',help='scene, scene without reflection, camera')
    p.add_argument('--observations',type=Path,help='read both Vision tracks and write per-eye diagnostics')
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        result=audit(a.nex.resolve(),a.control,a.cache,a.turns,Path(folder),a.observations)
    print(json.dumps(result,allow_nan=False,separators=(',',':')))
