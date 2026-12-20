"""Projection, provenance and lossless delivery of an edited Lumen performance."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import wave

from chart import HERE,Image,control,digest,m,np,require
from continuity import ENV,vector
from finish import validate
from master import verify

SELECT=HERE/'premiere.nex'
STEMS={'resonance','music','accent','air'}


def select(nex,rows,accent,changes,folder,engine='run'):
    data=rows[:,[26,11,1,14,18,43]].tolist()
    for f,delta in zip(data,changes,strict=True):
        f.append(delta)
    (folder/'premiere.json').write_text(json.dumps(dict(frames=data,accent=accent),allow_nan=False))
    raw=subprocess.check_output([nex,engine,SELECT],env=ENV,cwd=folder,timeout=30)
    picked=vector(raw.strip(),4)
    require(len(picked)==4 and all(3<=k<277 and k==int(k) for k in picked),'invalid selection')
    ticks=list(map(int,picked))
    require(all(rows[k-3,26]==j==rows[k+3,26] and max(rows[k-1:k+2,11])<.05
                for j,k in enumerate(ticks)),'wrong shot or eyelid transition')
    return ticks


def read(folder):
    path=folder/'result.json'
    require(not folder.is_symlink() and not path.is_symlink() and path.is_file() and
            path.stat().st_size<2**20,'expected completed passes')
    receipt=digest(path)
    return m.manifest(path),receipt


def chain(a):
    scene=Path(a.source)
    paths=[scene/'scene/control',scene/'turn',a.performance/'final']
    if a.opening:
        paths.append(a.opening)
    require(not (scene/'scene').is_symlink(),'linked control directory')
    docs,hashes=zip(*(read(d) for d in paths))
    base,night,show=docs[:3]
    ref,_,rows,cue=control(a.nex,paths[0])
    h=base['identity']
    require(ref==base and h['nex']==digest(a.nex),'different compiler or source')
    t=night['identity']
    q=t['continuity']
    require(t==dict(h,lumen=t['lumen'],continuity=q) and q['version']=='nex-night/1'
            and q['control']==hashes[0]==t['lumen']['source'] and q['nex']==h['nex']
            and t['lumen']['actor']==h['take']['job']['pair'][0],'different night')
    cast=show['identity']
    require(cast['version']=='nex-ensemble/1' and type(cast['directed']) is bool and
            cast['original']==hashes[0] and cast['compiler']==h['nex'] and
            show['audit']['unet']==0 and all(re.fullmatch('[a-f0-9]{64}',cast[k])
            for k in ('script','jaw','eyes')),'different performance')
    require((cast['eyes']!=hashes[1])==cast['directed'],'inconsistent gaze')
    links=dict(control=hashes[0],night=hashes[1],performance=hashes[2])
    if a.opening:
        last=docs[-1]
        r=last['identity']
        require(cast['directed'] and last['unet']==0 and r['version']=='nex-reopen/1' and
                r['compiler']==h['nex'] and r['programs']['actuar']==cast['script'] and
                all(r[k]==v for k,v in links.items()),'different reopening')
        edits=[c['tick'] for c in last['changes']]
        require(edits and edits==[k for k,(f,g) in enumerate(zip(show['frames'],last['frames']))
                                  if f['sha256']!=g['sha256']],'inconsistent reopening frames')
    stems=base['audio']['stems']
    require(set(stems)==STEMS,'unexpected audio')
    for doc in docs:
        require(len(doc['frames'])==280 and doc['audio']['stems']==stems and
                doc['audio']['accent_sample']==cue['accent']*2400,'different audio or clock')
        for k,(f,row) in enumerate(zip(doc['frames'],rows)):
            require(type(f['tick']) is int and f['tick']==k and f['role']==row[0]
                    and f['yaw']==row[1],'different pose or frame order')
    return paths,hashes,docs,rows,cue,links


def read_rgb(path):
    with Image.open(path,formats=['PNG']) as im:
        require(im.mode=='RGB' and im.size==(704,396),'invalid still')
        return np.asarray(im,dtype=np.int16)


def changes(paths,docs):
    # Use the strength of the final edit, not container or PNG byte differences.
    # Cap the contribution of outliers and saturate the signal at a small
    # fraction of the frame so a larger costume doesn't dictate the print.
    scores=[]
    for k in range(280):
        name=f'frame_{k:03d}.png'
        inputs=[validate(paths[i]/name,docs[i]['frames'][k]['sha256']) for i in (1,-1)]
        a,b=map(read_rgb,inputs)
        diff=np.abs(a-b).max(axis=2)
        scores.append(float(np.minimum(diff,32).sum()/(32*diff.size*.01)))
    return [min(1.,s) for s in scores]


def deliver(a,folder,verify_movie):
    start=time.monotonic()
    programs=[SELECT,Path(__file__),HERE.parents[1]/'estreno',HERE.parents[1]/'entrega']
    join=getattr(a,'iris',None)
    if join:
        programs.extend(HERE/name for name in ('join.nex','join.py','finish.py','master.py'))
    if getattr(a,'foco',False):
        require(join,'focus needs the directed movie')
        programs.extend(HERE/name for name in ('focus_cap.nex','focus_pass.py','focus_layer.py','jaw.py'))
    tools={path.name:digest(path) for path in programs}
    paths,hashes,docs,rows,cue,links=chain(a)
    src,doc=paths[-1],docs[-1]
    if join:
        from join import combine
        src,doc=combine(a,folder,paths,docs,rows,links)
    binary=docs[0]['identity']['nex']
    frames=doc['frames']
    sound=doc['audio']
    ticks=a.frames or select(a.nex,rows,cue['accent'],changes([*paths,src],[*docs,doc]),folder)
    chosen={f'frame_{k:03d}.png':frames[k]['sha256'] for k in ticks}
    chosen.update({s+'.wav':sound['stems'][s] for s in STEMS})
    chosen['film.mp4']=doc['exports']['film.mp4']
    master=validate(src/'master.mkv',doc['master']['sha256'])
    if a.master:
        chosen['master.mkv']=doc['master']['sha256']
    stage=folder/'media'
    stage.mkdir()
    for name,sha in chosen.items():
        target=stage/name
        if name.endswith('.wav'):
            validate(paths[0]/name,sha)
        shutil.copyfile(validate(src/name,sha),target)
        validate(target,sha)
        if name.endswith('.wav'):
            with wave.open(str(target),'rb') as f:
                require(f.getparams()[:4]==(2,2,48000,672000) and
                        len(f.readframes(672000))==2688000,'invalid stereo sound')
        elif name.endswith('.png'):
            read_rgb(target)
    verify_movie(stage/'film.mp4')
    proof=verify(stage/'master.mkv' if a.master else master,src,frames,stage/'resonance.wav')
    require(doc['master']==dict(proof,sha256=doc['master']['sha256']),'different master')
    for path,sha in zip(paths,hashes):
        validate(path/'result.json',sha)
    if join:
        validate(join/'result.json',links['iris'])
    for path in programs:
        validate(path,tools[path.name])
    validate(a.nex,binary)
    photos=[dict(tick=k,file=f'frame_{k:03d}.png',ms=k*50,sample=k*2400) for k in ticks]
    version='nex-premiere/2' if join else 'nex-premiere/1'
    if 'focus' in links:
        version='nex-premiere/3'
    m.publish(stage/'manifest.json',dict(version=version,**links,receipt=hashes[-1],
              programs=tools,nex=binary,rows=docs[0]['identity']['rows'],sha256=chosen,
              photos=photos,selection='frames' if a.frames else 'performance',
              fps=20,frames=280,sample_rate=48000,accent_sample=sound['accent_sample'],
              unet=0,seconds=time.monotonic()-start,**(dict(master=proof) if a.master else {})))
    return dict(files=len(chosen),photos=ticks)
