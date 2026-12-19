"""Lock the lighting and pupil cue of one frame across a shot. Preserve the original score."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from direct import m,orbit,require,sources,timeline,Performer,digest,content,validated


def apply(rows,shot,lamp):
    require(1<=shot<=4 and 0<=lamp<len(rows),'shot or lighting frame')
    active=np.flatnonzero(rows[:,26]==shot-1)
    require(len(active)>0 and rows[active[0],0]==rows[lamp,0],'choose a light for the same actor')
    result=rows.copy()
    result[active,16:21]=rows[lamp,16:21]
    return result


def run(a):
    start=time.monotonic()
    os.environ['NEX_NO_UPDATE']='1'
    a.nex=a.nex.resolve()
    require(shutil.which('ffmpeg') and not a.out.exists() and not a.out.is_symlink(),'ffmpeg and fresh folder')
    for p in (a.source,a.cache,a.weights):
        require(not p.is_symlink() and p.resolve() not in a.out.resolve().parents,'separate inputs')
    doc=m.manifest(a.source/'result.json')
    ident=doc['identity']
    require(ident['sources']==sources() and ident['nex']==digest(a.nex) and ident['preview'] is None
            and ident['mp4'] and len(doc['frames'])==280,'different build or source')
    a.replay,a.mp4,a.backend=True,True,ident['backend']
    specs,rows,cue=timeline(a.nex,ident['job'],ident['performance'])
    updated=apply(rows,a.shot,a.lamp)
    changed=np.flatnonzero(np.any(rows!=updated,axis=1)).tolist()
    require(changed,'empty edit')
    role=int(rows[changed[0],0])
    receipt,fields,steps=orbit.actor_data(a,ident['job'],*specs[role])
    require(steps==0 and content(receipt)==ident['inputs'][role],'different subject')
    paths=[validated(a.source,f,k) for k,f in enumerate(doc['frames'])]
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    actor=Performer(a.nex,*fields,prepare)
    frames=[]
    try:
        a.out.mkdir(parents=True,exist_ok=False)
        for k,src in enumerate(paths):
            if k in changed:
                rec=orbit.save_frame(a.out,k,{role:actor},updated,'live',tail)
            else:
                rec=doc['frames'][k]
                dest=a.out/src.name
                m.seal(dest,src.read_bytes())
                require(digest(dest)==rec['sha256'],'copy mismatch')
            frames.append(rec)
    finally:
        actor.mesh.raster.close()
    media=m.finish(a,cue)
    require(media['audio']['stems']==doc['audio']['stems'],'changed soundtrack')
    info=dict(parent=digest(a.source/'result.json'),source=digest(Path(__file__)),shot=a.shot,
              lamp=a.lamp,changed=changed,frames=frames,seconds=time.monotonic()-start,
              rss_bytes=m.rss(),unet=steps,**media)
    m.publish(a.out/'lamp.json',info)
    print(orbit.packed(dict(changed=len(changed),seconds=round(info['seconds'],2))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for key in ('source','out','weights','cache','nex'):
        p.add_argument('--'+key,required=True,type=Path)
    for key in ('shot','lamp'):
        p.add_argument('--'+key,required=True,type=int)
    run(p.parse_args())
