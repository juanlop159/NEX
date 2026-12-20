"""Independent checks for NEX closure, gaze projection and an actual ojos revision."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'tools/lumen'
sys.path.insert(0,str(HERE))
from chart import Chart,Image,content,control,digest,m
from eyelid import schedule,disks
from ocular import Geometry
from print_audio import clock


def audio(path):
    streams=[]
    for codec,fmt in [('copy','adts'),('pcm_s16le','s16le')]:
        streams.append(subprocess.check_output([
            'ffmpeg','-nostdin','-v','error','-xerror','-protocol_whitelist','file','-f','mov',
            '-i',path,'-map','0:a:0','-c:a',codec,'-f',fmt,'pipe:1'],timeout=60))
    assert streams[0] and len(streams[1])>=672000*4
    return streams


def reject(fn,*args):
    try:
        fn(*args)
    except subprocess.CalledProcessError:
        return
    raise AssertionError('invalid control was accepted')


def motion(nex,rows):
    plan=schedule(nex,rows)
    assert np.array_equal(plan,schedule(nex,rows,'interpret'))
    # Search only within the continuous shot. An adjacent cut invalidates
    # even a perfectly closed or open neighbouring reference.
    for k,(rest,peak,phase,top,bottom) in enumerate(plan):
        blink,smile=rows[k,[11,14]]
        u=np.clip((blink-.04)/.86,0,1)
        assert abs(phase-(3*u*u-2*u**3))<1e-12
        assert top<=bottom
        assert abs((bottom-top)-(2-.76*smile)*(1-phase))<1e-12
        if blink<=.04 or blink>=.9:
            assert rest==peak==-1 and phase in (0,1)
            continue
        candidates=sorted((j for j in range(max(0,k-5),min(len(rows),k+6))
                           if np.all(rows[min(k,j):max(k,j)+1,0]==rows[k,0])),
                          key=lambda j:(abs(k-j),j))
        assert rest==next(j for j in candidates if rows[j,11]<=.04)
        assert peak==next(j for j in candidates if rows[j,11]>=.90)
    bad=rows[:3].copy()
    bad[:,11]=[0,.5,1]
    bad[:,0]=0
    assert schedule(nex,bad)[1,:2].tolist()==[0,2]
    bad[2,0]=1
    reject(schedule,nex,bad)
    bad[1,11]=1.1
    reject(schedule,nex,bad)
    return plan


def oracle(nex,rows,chart):
    plan=motion(nex,rows)
    maps=disks(nex,chart.rig,chart.style,rows)
    assert np.array_equal(maps,disks(nex,chart.rig,chart.style,rows,'interpret'))
    error=0.
    # Intersect the orthographic viewing line with the tilted disk plane,
    # then compare the 3D distance to the length of NEX's 2D coordinates.
    grid=np.array([[0.,0.],[-.7,.1],[.23,-.93],[.83,.48],[-.58,-.65]])
    for k,row in enumerate(rows):
        for j,(x,y,r,h,t) in enumerate(chart.rig['eyes']):
            a=maps[k,j]
            assert 0<=a[-1]<=.94
            ray=row[44+3*j:47+3*j]
            radius=chart.style['eyes'][j][2]
            origin=ray[:2]*1.14*r
            pts=np.vstack((grid*[r,h],origin))
            v=pts-origin
            spatial=np.column_stack((v,-(v@ray[:2])/ray[2]))
            target=np.linalg.norm(spatial,axis=1)/radius
            uv=np.column_stack((pts/[r,h],np.ones(len(pts))))@a[:6].reshape(2,3).T
            error=max(error,float(abs(np.linalg.norm(uv,axis=1)-target).max()))
    assert error<1e-10,error
    bad=rows[:1].copy()
    bad[0,46]=0.
    reject(disks,nex,chart.rig,chart.style,bad)
    print('PASS',len(plan),'ticks,',len(rows)*12,'ray-plane distances, max error',error)
    return plan


def fixture(nex):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        shutil.copyfile(HERE/'study/nai/control.json',folder/'result.json')
        base,specs,rows,_=control(nex,folder)
        src=HERE/'fixture'
        chart=Chart(nex,src,base['identity'],specs,0)
        try:
            oracle(nex,rows,chart)
            # The geometry-only path must produce the very same UV field
            # without using the subject image or the neural checkpoint.
            other=Geometry(nex,src,base['identity'],specs,0,digest(chart.path))
            try:
                for k in (0,61,158,169,170,172,194):
                    assert np.array_equal(chart.sample(rows[k]),other.sample(rows[k]))
            finally:
                other.close()
        finally:
            chart.close()
        print('PASS seven complete projection fields with and without actor RGB')


def audit(nex,job,parent,source,checkpoint):
    src=source/'result.json'
    before=m.manifest(src)
    turn=job/'turn'
    kit=job/'kit'
    doc=m.manifest(turn/'result.json')
    link=doc['identity']['continuity']
    assert link['version']=='nex-eyes/1' and link['parent']==digest(src)
    assert link['nex']==digest(nex) and link['driver']==digest(ROOT/'ojos')
    media=source if link['input']=='rgb' else source.parent/'kit'
    assert digest(media/'film.mp4')==before['exports']['film.mp4']
    assert audio(kit/'film.mp4')==audio(media/'film.mp4')
    assert dict(before['identity'],continuity=link)==doc['identity']
    assert link['control']==digest(parent/'result.json')
    for name in ('eyelid.py','ocular.py','lid.nex','globe.nex'):
        assert link['programs'][name]==digest(HERE/name)
    for name in ('ojos','entrega'):
        assert link['programs'][name]==digest(ROOT/name)
    base,specs,rows,_=control(nex,parent)
    assert doc['identity']['rows']==base['identity']['rows']
    role=doc['identity']['take']['job']['pair'].index(doc['identity']['lumen']['actor'])
    plan=motion(nex,rows)
    if checkpoint:
        cp=m.manifest(checkpoint)
        assert cp['identity']==doc['identity'] and cp['frames']==doc['frames'][:43]
        assert cp['runs']==doc['runs'][:1]
        assert [(r['first'],r['count']) for r in doc['runs']]==[(0,43),(43,237)]
    assert len(before['frames'])==len(doc['frames'])==280
    assert sum(r['count'] for r in doc['runs'])==280 and all(r['unet']==0 for r in doc['runs'])
    inputs=[]
    count=dict(other=0,closed=0,partial=0,open=0)
    edits=0
    for k,(item,old) in enumerate(zip(doc['frames'],before['frames'])):
        info=item['eyes']
        assert item['tick']==k and item['role']==rows[k,0] and item['yaw']==rows[k,1]
        name=f'frame_{k:03d}.png'
        assert digest(turn/name)==item['sha256'] and old['sha256']==info['original']
        assert (item['sha256']==info['input'])==(info['changed']==0)
        inputs.append(info['input'])
        if link['input']=='rgb':
            assert info['input']==digest(source/name)==old['sha256']
            if info['changed']:
                with Image.open(source/name) as x,Image.open(turn/name) as y:
                    change=np.any(np.asarray(x)!=np.asarray(y),axis=-1)
                assert info['changed']==int(change.sum())
        else:
            assert link['input']=='decoded-h264'
        key=('other' if item['role']!=role else 'closed' if rows[k,11]>=.90 else
             'partial' if plan[k,1]>=0 else 'open')
        if key in ('other','closed') or (key=='open' and link['lids_only']):
            assert not info['changed']
        elif key=='partial':
            assert info['changed']>0
        count[key]+=1
        edits+=int(info['changed']!=0)
    assert content(inputs)==link['frames']
    if link['input']=='decoded-h264':
        from creator_rgb import decode
        with tempfile.TemporaryDirectory() as td:
            # Separate yuv4mpegpipe reader, including the original RGB hash
            # and frame count check, independent of ojos's rawvideo pipe.
            decode(media/'film.mp4',td)
            assert inputs==[digest(Path(td)/f'frame_{k:03d}.png') for k in range(280)]
    assert before['audio']['stems']==doc['audio']['stems']==base['audio']['stems']
    manifest=m.manifest(kit/'manifest.json')
    assert manifest['receipt']==digest(turn/'result.json')
    assert manifest['render_nex']==digest(nex)
    assert manifest['sha256']['film.mp4']==doc['exports']['film.mp4']==digest(turn/'film.mp4')
    for stem,sha in doc['audio']['stems'].items():
        assert sha==digest(turn/(stem+'.wav'))==manifest['sha256'][stem+'.wav']
    for photo in manifest['photos']:
        assert doc['frames'][photo['tick']]['sha256']==manifest['sha256'][photo['file']]
    assert len(manifest['photos'])==4 and len(manifest['sha256'])==9+int(link['master'])
    for file,sha in manifest['sha256'].items():
        assert Path(file).name==file and digest(kit/file)==sha
    clock(kit/'film.mp4',True)
    print('PASS',link['input'],count,edits,'edits,',len(manifest['sha256']),'files')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--job',type=Path,nargs=3,metavar=('REVISION','CONTROL','NIGHT'))
    parser.add_argument('--checkpoint',type=Path)
    args=parser.parse_args()
    if args.job:
        audit(args.nex.resolve(),*args.job,args.checkpoint)
    else:
        fixture(args.nex.resolve())
