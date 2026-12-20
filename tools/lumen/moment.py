"""Short local previews using the original performance and the actual eye shaders."""
from fractions import Fraction
import hashlib
import json
import os
import shutil
import subprocess
from types import SimpleNamespace
import wave

from chart import HERE,Image,content,digest,np,require
from continuity import ENV,vector
from creator_rgb import rgb420
from eyelid import Eyelids
from finish import validate
from listen import extract
from ocular import Geometry,inspect_take,stamp
from print_audio import clock,media

COMMAND=HERE.parents[1]/'muestra'
FF=['ffmpeg','-nostdin','-v','error','-xerror','-n']


def plan(nex,tmp,rows,role,cue,label,count,mode='run',paired=False):
    task={'giro':1,'parpadeo':2,'acento':3,'perfil':5,'lateral':5}.get(label,0)
    tick=-1 if task else int(label)
    if paired:
        task=4
    values=[rows[:,[0,1,11]].tolist(),role,cue,task,tick,count]
    (tmp/'moment.json').write_text(json.dumps(values,allow_nan=False))
    raw=subprocess.check_output([nex,mode,HERE/'moment.nex'],cwd=tmp,env=ENV,timeout=30)
    result=vector(raw.strip(),3)
    start,focus,stop=map(int,result)
    require(list(result)==[start,focus,stop] and 0<=start<=focus<stop<=280
            and stop-start==count,'invalid preview interval')
    return start,focus,stop


def needed(a,ticks,rows,index,painter,tmp):
    keys=set(ticks)
    for k in ticks:
        if rows[k,0]==index:
            keys.update(int(i) for i in painter.motion[k,:2] if i>=0)
    if a.cornea:
        from cap import anchors
        keys.update(anchors(a.nex,tmp,rows,index))
    if a.skin:
        from surface_detail import poses
        keys.update(poses(a.nex,tmp,rows,index))
    return sorted(keys)


def fill(a,keys,record,images):
    if not a.video:
        for k in keys:
            path=validate(a.source/f'frame_{k:03d}.png',record['frames'][k]['sha256'])
            with Image.open(path,formats=['PNG']) as image:
                require(image.mode=='RGB' and image.size==(704,396),'invalid source')
                images[k]=np.asarray(image)
        return
    # Decode with the same integer YUV conversion as the full render.
    # Only selected frames cross the pipe. No intermediate image sequence.
    selection='+'.join(f'eq(n\\,{k})' for k in keys)
    args=clock(a.media/'film.mp4',True)
    stream=subprocess.check_output([*FF,'-threads','2','-c:v','h264',*args,
        '-map','0:v:0','-vf','select='+selection,'-fps_mode','passthrough',
        '-pix_fmt','+yuv420p','-threads','1','-f','rawvideo','pipe:1'],timeout=60)
    size=704*396*3//2
    require(len(stream)==len(keys)*size,'missing preview frame')
    for i,k in enumerate(keys):
        images[k]=rgb420(stream[i*size:(i+1)*size])


def encode(stage,count):
    # Re-encode the short H.264 preview. Carry the exact stereo edit as
    # ALAC so there is no AAC boundary or priming ambiguity on this clip.
    movie=stage/'clip.mp4'
    subprocess.run([*FF,'-framerate','20','-f','image2','-i','part_%03d.png',
        '-f','wav','-i','mix.wav','-map','0:v:0','-map','1:a:0','-c:v','libx264',
        '-threads','3','-pix_fmt','yuv420p','-crf','14','-c:a','alac',
        '-movflags','+faststart','clip.mp4'],cwd=stage,check=True,timeout=90)
    args=media(movie,'mov')
    raw=subprocess.check_output(['ffprobe','-v','error',*args,'-show_frames','-show_streams',
        '-show_entries','stream=codec_name,width,height,time_base,sample_rate,channels:frame=pts,stream_index,nb_samples,duration,pkt_duration',
        '-of','json'],timeout=60)
    doc=json.loads(raw)
    video,audio=doc['streams']
    require((video['codec_name'],video['width'],video['height'])==('h264',704,396)
        and (audio['codec_name'],audio['sample_rate'],audio['channels'])==('alac','48000',2),
        'invalid preview tracks')
    vt,at=Fraction(video['time_base']),Fraction(audio['time_base'])
    frames=samples=0
    for entry in doc['frames']:
        if entry['stream_index']==0:
            require(entry['pts']*vt*20==frames and entry.get('duration',entry.get('pkt_duration',0))*vt*20==1,
                    'preview frame drift')
            frames+=1
        else:
            require(entry['pts']*at*48000==samples,'preview sound drift')
            samples+=entry['nb_samples']
    require(frames==count and samples==count*2400,'invalid preview length')
    decoded=subprocess.check_output([*FF,*args,'-map','0:a:0','-f','s16le','pipe:1'],timeout=30)
    with wave.open(str(stage/'mix.wav'),'rb') as f:
        require(len(decoded)==samples*4 and f.readframes(samples)==decoded,'changed preview PCM')


def accent(nex,original,record):
    from casting import compile_scene
    person=original.get('casting',{}).get('person')
    _,_,cue=compile_scene(nex,original['take'],person)
    sample=record['audio']['accent_sample']
    require(content(cue)==original['audio'] and type(sample) is int and
            sample==cue['accent']*2400,'changed score accent')
    return sample


def windows(a,tmp,rows,idx,sample,track=None):
    if a.moment=='cierres':
        centers=sorted({int(peak) for k,peak in enumerate(track[:,1])
                        if rows[k,0]==idx and peak>=0})
        require(0<len(centers)<=12,'expected one to twelve complete blinks')
        return [plan(a.nex,tmp,rows,idx,sample,str(k),20) for k in centers]
    if a.moment in ('perfil','lateral'):
        try:
            return [plan(a.nex,tmp,rows,idx,sample,a.moment,a.frames)]
        except subprocess.CalledProcessError as exc:
            raise ValueError('need an open turn of at least 15 degrees with enough frames in its shot') from exc
    if a.moment!='partitura':
        return [plan(a.nex,tmp,rows,idx,sample,a.moment,a.frames)]
    cue=a.mirada
    ranges=cue['score'] if 'score' in cue else [[cue['start'],cue['stop']]]
    result=[]
    for left,right,*_ in ranges:
        n=right-left+1
        require(9<=n<=60,'paired preview accepts at most 60 frames per cue')
        block=plan(a.nex,tmp,rows,idx,sample,str(left),n,paired=True)
        require(block[0]==left and block[2]==right+1 and rows[block[1],11]<=.04,
                'different preview interval')
        result.append(block)
    return result


def produce(a,tmp,*,create=False):
    manifest=a.source/'result.json'
    require(not manifest.is_symlink() and manifest.is_file() and
            manifest.stat().st_size<2**20,'invalid source manifest')
    source=digest(manifest)
    record,original,specs,rows,idx=inspect_take(a)
    sample=accent(a.nex,original,record)
    blinks=a.moment=='cierres'
    paired=blinks or a.moment=='partitura'
    variants=[('gesto',a)]
    if blinks:
        variants=[('base',SimpleNamespace(**dict(vars(a),pestanas=False))),('pestanas',a)]
    elif paired:
        neutral=dict(start=-1,stop=-1,reflection=a.mirada['reflection'])
        variants.insert(0,('escena',SimpleNamespace(**dict(vars(a),mirada=neutral))))
    performer=getattr(a,'performer',record['identity']['lumen'])
    chart=Geometry(a.nex,a.cache,original,specs,idx,performer['subject'])
    images={}
    receipts={}
    try:
        painter=Eyelids(a.nex,chart,rows,images.__getitem__,lashes=getattr(a,'pestanas',False))
        blocks=windows(a,tmp,rows,idx,sample,painter.motion)
        if getattr(a,'actor',None) is not None:
            require(all(rows[k,0]==idx for _,k,_ in blocks),'actor is off screen at focus')
        groups=[needed(a,range(i,j),rows,idx,painter,tmp) for i,_,j in blocks]
        if blinks:
            # The legacy partial pose can reference the following open
            # frame. Decode the union once so both previews sign the same keys.
            baseline=Eyelids(a.nex,chart,rows,images.__getitem__)
            for group,(i,_,j) in zip(groups,blocks):
                group[:]=sorted(set(group).union(needed(a,range(i,j),rows,idx,baseline,tmp)))
        fill(a,sorted(set().union(*groups)),record,images)
        hashes={k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in images.items()}
        scripts={p.name:digest(p) for p in [COMMAND,HERE/'moment.py',HERE/'moment.nex',
                                            HERE/'listen.py',HERE/'listen.nex']}
        surface=None
        if a.skin:
            from surface_detail import Detail
            surface=Detail(a.nex,tmp,chart,rows,images.__getitem__)
        lens=None
        for tag,job in variants:
            replay=blinks and job is a
            proofs=[stamp(job,{str(k):hashes[k] for k in group}) for group in groups]
            if job.cornea and not replay:
                from cap import Cornea
                lens=Cornea(job.nex,tmp,chart,rows,images.__getitem__,wet=proofs[0].get('wet',False),
                            cue=proofs[0].get('fixation'))
            for block,group,proof in zip(blocks,groups,proofs):
                focus=block[1]
                stage=tmp/str(focus)/tag
                stage.mkdir(parents=True)
                inputs={str(k):hashes[k] for k in group}
                shared=None
                if replay:
                    label=variants[0][0]
                    shared=(stage.parent/label,receipts[focus,label])
                lids=baseline if blinks and not replay else painter
                receipts[focus,tag]=render(job,stage,record,source,rows,idx,block,images,
                                           inputs,proof,scripts,lids,lens,surface,shared)
    finally:
        chart.close()
    changed=[]
    changes=[]
    for first,focus,stop in blocks:
        if paired:
            base=receipts[focus,variants[0][0]]
            shot=receipts[focus,variants[1][0]]
            require(base['files']['mix.wav']==shot['files']['mix.wav'] and
                    base['inputs']==shot['inputs'],'different audio or frames')
            delta=[k for k in range(first,stop) if base['rgb'][str(k)]!=shot['rgb'][str(k)]]
            if blinks:
                require(focus in delta and all(rows[k,0]==idx and rows[k,11]>.04 for k in delta),
                        'unchanged closure or changed an open eye or another actor')
            else:
                require(all(first<k<stop-1 and rows[k,0]==idx and rows[k,11]<=.04 for k in delta),
                        'changed an endpoint, blink or another actor')
            changed.append(len(delta))
            changes.append((focus,delta))
    if blinks:
        from blink_sheet import sheet
        sheet(a.nex,tmp,[tag for tag,_ in variants],receipts,changes)
    if create:
        a.out.mkdir()
    if blinks:
        for name in ('ojos.png','ojos.json'):
            os.link(tmp/name,a.out/name)
    for (focus,tag),receipt in receipts.items():
        dest=a.out/str(focus)/tag if paired else a.out
        if paired:
            dest.mkdir(parents=True)
        for name in [*receipt['files'],'receipt.json']:
            os.link(tmp/str(focus)/tag/name,dest/name)
    if paired:
        return dict(at=[b[1] for b in blocks],changed=changed,unet=0)
    return dict(at=focus,frames=a.frames,samples=a.frames*2400,unet=0)


def common(method):
    # The same decoded inputs and score (including per-cue reflectance)
    # must drive both variants. Only the closed-lid method may differ.
    result=dict(method)
    result.pop('pestanas',None)
    programs=dict(result.pop('programs'))
    for name in ('lash.nex','lashes.py'):
        programs.pop(name,None)
    if not result['skin'] and not result['cornea']:
        for name in ('light.py','chart.py'):
            programs.pop(name,None)
    return dict(result,programs=programs)


def render(a,tmp,record,source,rows,idx,block,images,inputs,proof,scripts,painter,lens,surface,shared=None):
    first,focus,stop=block
    if shared:
        folder,ref=shared
        require(a.moment=='cierres' and (ref['first'],ref['focus'],ref['stop'])==block and
                ref['source']==source and ref['inputs']==inputs and ref['programs']==scripts and
                common(ref['method'])==common(proof),'different blink controls')
    if 'profile' in proof:
        from flag import schedule,revise as profile
        require(a.moment=='perfil' and (rows[first:stop,0]==idx).all(),'profile crosses a cut')
        lights=schedule(a.nex,rows,proof['profile'])
    if 'lateral' in proof:
        from flank import Flank
        require(a.moment=='lateral' and (rows[first:stop,0]==idx).all(),'lateral crosses a cut')
        flank=Flank(a.nex,tmp,*a.views[idx],a.lateral)
    rgb={}
    for k in range(first,stop):
        path=tmp/f'part_{k-first:03d}.png'
        if shared and (rows[k,0]!=idx or rows[k,11]<=.04):
            # Reuse the finished raster, never the mutable lamp or head fields.
            # Verify the decoded RGB against the first pass before encoding.
            prior=folder/path.name
            require(not prior.is_symlink() and prior.is_file() and k!=focus,'invalid shared frame')
            os.link(prior,path)
            with Image.open(path,formats=['PNG']) as image:
                require(image.mode=='RGB' and image.size==(704,396),'invalid shared image')
                rgb[str(k)]=hashlib.sha256(image.tobytes()).hexdigest()
            require(rgb[str(k)]==ref['rgb'][str(k)],'changed shared frame')
            continue
        pixels=images[k]
        if rows[k,0]==idx and (not a.lids_only or painter.motion[k,1]>=0):
            if a.cornea and rows[k,11]<=.04:
                pixels,_=lens.frame(k,pixels,painter.disks[k])
            else:
                pixels,_=painter.frame(k,pixels)
            if a.skin:
                pixels,_=surface.frame(k,pixels)
            if 'profile' in proof:
                pixels,_=profile(painter.chart,rows[k],lights[k],pixels)
            if 'lateral' in proof:
                pixels,_=flank.frame(painter.chart,rows[k],pixels)
        rgb[str(k)]=hashlib.sha256(pixels.tobytes()).hexdigest()
        Image.fromarray(pixels).save(path,compress_level=2)
        if k==focus:
            os.link(path,tmp/'focus.png')
    path=validate(a.media/'resonance.wav',record['audio']['stems']['resonance'])
    if shared:
        # The published mixes remain independently editable files.
        shutil.copyfile(validate(folder/'mix.wav',ref['files']['mix.wav']),tmp/'mix.wav')
        validate(tmp/'mix.wav',ref['files']['mix.wav'])
    else:
        extract(a.nex,path,tmp/'mix.wav',first,stop)
    encode(tmp,stop-first)
    validate(path,record['audio']['stems']['resonance'])
    if a.video:
        validate(a.media/'film.mp4',record['exports']['film.mp4'])
    validate(a.source/'result.json',source)
    require(stamp(a,inputs)==proof,'changed preview source')
    files={f:digest(tmp/f) for f in ('focus.png','clip.mp4','mix.wav')}
    record=dict(version='nex-moment/1',source=source,method=proof,programs=scripts,
                first=first,focus=focus,stop=stop,inputs=inputs,rgb=rgb,files=files,unet=0)
    (tmp/'receipt.json').write_text(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n')
    return record
