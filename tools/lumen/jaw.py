"""Re-render one actor's lower face on the original Faro control, using its verified cache."""
import argparse
import contextlib
import copy
import json
import fcntl
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

from chart import HERE,Mesh,beacon,content,control,cv2,digest,m,np,orbit,require
from casting import cast_for
from continuity import ENV,vector
from finish import export,validate


def weights(exe,lip,original,amount,engine='run'):
    command=[exe,engine,HERE/'jaw.nex',str(float(lip)),str(amount)]
    raw=subprocess.check_output(command,env=ENV,timeout=30)
    blend=np.stack([vector(line,2) for line in raw.splitlines()])
    require(original.shape==(193,) and blend.shape==(193,2) and
            np.isfinite(blend).all() and ((blend>=0)&(blend<=1)).all(),'invalid lower rings')
    w,target=blend.T
    gain=(1-w)*original+w*target
    require((gain>=original).all() and (gain<=1).all(),'rotation outside the head')
    return gain


class JawMesh(Mesh):
    """Share the measured UV chart, rotate the jaw without turning the scarf into skin."""
    def __init__(self,mesh,gain):
        self.__dict__.update(vars(mesh))
        self.rotation=copy.copy(mesh)
        self.rotation.gain=gain

    def rotate(self,yaw):
        return self.rotation.rotate(yaw)


def influence(exe,engine='run'):
    raw=subprocess.check_output([exe,engine,HERE/'collar.nex'],env=ENV,timeout=30)
    arc=np.asarray(vector(raw.strip(),321))
    require(arc.shape==(321,) and np.all((arc>=0)&(arc<=1)),'invalid jaw support')
    return arc


class CenteredJaw(JawMesh):
    """Turn the chin without transferring the entire angle to the lateral neckline."""
    def __init__(self,mesh,gain,arc):
        super().__init__(mesh,gain)
        self.turn=mesh.gain[:,None]+(gain-mesh.gain)[:,None]*arc

    def rotate(self,yaw):
        require(np.isfinite(yaw) and abs(yaw)<=39,'pose out of range')
        a=np.deg2rad(yaw)*self.turn
        c,s=np.cos(a),np.sin(a)
        return self.x*c+self.z*s,self.z*c-self.x*s,c,s


def lower_face(chart,row,base,lit):
    # Do not introduce decoder rounding or exposure changes in the upper face.
    # The support starts at the measured lip, before the first moving ring.
    from chart import full,smooth
    uv=full(chart.sample(row)[...,:2])
    body=chart.body
    _,v=body.mesh.local(uv[...,0]+body.offset,uv[...,1])
    support=smooth((v-body.lip)/.20)[...,None]
    return np.rint(base+support*(lit.astype(float)-base)).astype('uint8')


def inputs(a):
    root=a.scene/'scene/control'
    doc,specs,rows,cue=control(a.nex,root)
    origin=doc['identity']
    require(origin['nex']==digest(a.nex) and origin['backend'] in ('metal','cpu','cuda'),
            'use the take compiler and original backend')
    for k,frame in enumerate(doc['frames']):
        validate(root/f'frame_{k:03d}.png',frame['sha256'])
    for stem in ('music','accent','air','resonance'):
        validate(root/(stem+'.wav'),doc['audio']['stems'][stem])
    names=origin['take']['job']['pair']
    name=a.actor or names[0]
    require(names.count(name)==1,'unknown or ambiguous role')
    role=names.index(name)
    a.backend=origin['backend']
    a.replay=True
    a.steps=0
    person=origin.get('casting',{}).get('person')
    with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(sys.stderr):
        a.cast=Path(folder)/'cast.json'
        a.cast.write_text(orbit.packed(cast_for(person)))
        receipt,actor,cost=orbit.actor_data(a,origin['take']['job'],*specs[role])
    require(cost==0 and content(receipt)==origin['inputs'][role],'different actor cache')
    require(cue['accent']*2400==doc['audio']['accent_sample'],'unexpected accent')
    return root,doc,rows,role,actor


def programs():
    return {file:digest(HERE/file) for file in ('jaw.py','jaw.nex','collar.nex','chart.py','casting.py','finish.py')}


def render(a):
    start=time.monotonic()
    cv2.setNumThreads(1)
    root,doc,rows,role,actor=inputs(a)
    original=doc['identity']
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    player=beacon.Player(a.nex,*actor,prepare)
    try:
        mesh=actor[0]
        gain=weights(a.nex,player.mesh.lip,mesh.gain,a.amount)
        identity=dict(version='nex-jaw/1',source=digest(root/'result.json'),programs=programs(),
                      original=original,role=role,amount=a.amount,rings=content(gain.tolist()))
        if a.solapa:
            arc=influence(a.nex)
            identity['arc']=content(arc.tolist())
            player.mesh.mesh=CenteredJaw(mesh,gain,arc)
        else:
            player.mesh.mesh=JawMesh(mesh,gain)
        state=m.checkpoint(a,identity,list(range(280)))
        frames=state['frames']
        first=len(frames)
        run=dict(first=first,count=0,unet=0)
        state['runs'].append(run)
        for k in range(first,280):
            if rows[k,0]==role:
                item=orbit.save_frame(a.out,k,{role:player},rows,'live',tail)
            else:
                item=doc['frames'][k]
                name=f'frame_{k:03d}.png'
                m.seal(a.out/name,(root/name).read_bytes())
                validate(a.out/name,item['sha256'])
            frames.append(item)
            run.update(count=len(frames)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
            m.publish(a.out/'progress.json',state)
            if len(frames)==a.pause:
                return dict(paused=len(frames),unet=0)
    finally:
        player.mesh.raster.close()
    media=export(a,root,doc['audio'])
    for name,sha in doc['audio']['stems'].items():
        validate(a.out/(name+'.wav'),sha)
    require(beacon.sources()==original['sources'] and programs()==identity['programs'] and
            digest(a.nex)==original['nex'] and digest(root/'result.json')==identity['source'],
            'changed render inputs')
    run.update(seconds=time.monotonic()-start,rss_bytes=m.rss())
    m.publish(a.out/'result.json',dict(state,**media))
    return dict(frames=len(frames),role=role,changed=sum(x['sha256']!=y['sha256']
                for x,y in zip(frames,doc['frames'])),unet=0)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('scene',type=Path)
    p.add_argument('--cache',type=Path,default=Path('reparto'))
    p.add_argument('--weights',type=Path,default=Path.home()/'nex-sd15-pesos')
    cpu={'x86_64':'amd64','aarch64':'arm64'}.get(platform.machine(),platform.machine())
    p.add_argument('--nex',type=Path,default=HERE.parents[1]/'bin'/('nex-'+platform.system().lower()+'-'+cpu))
    p.add_argument('--actor')
    p.add_argument('--solapa',action='store_true',help='taper the extra rotation at the collar')
    p.add_argument('--amount',type=int,default=100,help='rotation support, 0 to 100')
    p.add_argument('--pause',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('-o','--out',type=Path,required=True)
    a=p.parse_args()
    if not __debug__ or not 0<=a.amount<=100 or a.pause is not None and not 0<a.pause<280:
        p.error('enable assertions, use --amount 0..100 and --pause 1..279')
    if a.out.exists()!=a.resume or not a.out.parent.is_dir() or a.resume and not a.out.is_dir():
        p.error('new folder required or use --resume')
    if not a.nex.is_file() or a.nex.is_symlink():
        p.error('expected a local NEX executable')
    a.nex=a.nex.resolve()
    for path in (a.out,a.scene/'scene/control',a.cache,a.weights):
        if any(d.is_symlink() for d in [path.absolute(),*path.absolute().parents]
               if not (sys.platform=='darwin' and str(d) in ('/tmp','/var'))):
            p.error('linked directories')
    a.out=a.out.resolve()
    for source in (a.scene,a.cache,a.weights):
        if not source.is_dir() or source.resolve().is_relative_to(a.out) or a.out.is_relative_to(source.resolve()):
            p.error('use separate input and output paths')
    lock=os.open(a.out.parent,os.O_RDONLY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(render(a),separators=(',',':')))
    finally:
        os.close(lock)


if __name__=='__main__':
    try:
        main()
    except (ValueError,KeyError,OSError,subprocess.SubprocessError) as error:
        raise SystemExit('jaw render failed: '+str(error))
