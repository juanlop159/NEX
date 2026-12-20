"""Reconstruct only the geometry needed to revise a completed night pass."""
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

from chart import (Chart,HERE,Image,Mesh,Torso,WEIGHTS,content,control,cv2,digest,
                   fingerprint,full,m,matte,np,orbit,pad,paths,require,versions)
from eyelid import Eyelids
from finish import sources,validate
from softlight import programs
from print_audio import clock

ROOT=HERE.parents[1]


class Geometry(Chart):
    """A chart without the source portrait. The lighting is already baked."""
    def __init__(self,nex,cache,base,specs,index,subject):
        cv2.setNumThreads(1)
        spec,request=specs[index]
        folder,_=paths(cache,spec)
        side=orbit.keypath(cache,spec,request)
        require(not side.is_symlink() and not folder.is_symlink(),'linked plate')
        proof=m.manifest(side/'side.json')
        stamp=proof['identity']
        plate=m.manifest(folder/'plate.json')
        require(content(proof)==base['inputs'][index] and stamp['request']==request and
                stamp['plate']==digest(folder/'plate.json') and plate['spec']==spec and
                stamp['nex']==plate['nex']==base['nex'] and plate['weights']==stamp['weights']==WEIGHTS and
                plate['backend']==stamp['backend']==base['backend'] and plate['source']==versions(),
                'incompatible cast')
        info=plate['info']
        require(info['fit']['subject']==subject,'changed subject')
        alpha=pad(matte(nex,info['support']),info['offset'])
        require(plate['mask']==fingerprint(alpha),'changed matte')
        self.role=index
        self.rig=info['fit']['rig']
        self.style=info['fit']['style']
        self.endpoint=request['yaw']
        self.body=Torso(nex,Mesh(nex,info))
        soft=cv2.GaussianBlur(full(full(alpha))[...,0],(0,0),6.)
        self.body.matte=np.stack([soft,np.gradient(soft,axis=1)*.5],axis=-1)


def inspect_take(a):
    base,specs,rows,score_clock=control(a.nex,a.control)
    record=m.manifest(a.source/'result.json')
    identity=record['identity']
    original=base['identity']
    film=identity['lumen']
    previous=identity['continuity']
    require(film['version']=='nex-lumen/1' and film['programs']==sources() and
            film['source']==previous['control']==digest(a.control/'result.json') and
            previous['version']=='nex-night/1' and previous['programs']==programs() and
            previous['driver']==digest(ROOT/'noche') and previous['optics']=={
                name:digest(HERE/name) for name in ('scatter.nex','night.py','socket.nex','continuity.py')},
            'expected original NEX night pass')
    restored={k:v for k,v in identity.items() if k not in ('lumen','continuity','softlight')}
    require(dict(restored,nex=film['base'])==original,'changed film')
    require(record['audio']['stems']==base['audio']['stems'] and
            set(record['audio']['stems'])=={'music','accent','air','resonance'},'changed audio')
    for name,sha in record['audio']['stems'].items():
        validate(a.media/(name+'.wav'),sha)
    validate(a.media/'film.mp4',record['exports']['film.mp4'])
    pair=identity['take']['job']['pair']
    require(len(pair)==2 and pair[0]!=pair[1],'expected two distinct actors')
    primary=pair.index(film['actor'])

    a.actor_files={}
    def performer(actor):
        require(pair.count(actor)==1,'unknown or ambiguous actor')
        index=pair.index(actor)
        spec,request=specs[index]
        require(spec['role']['name']==actor,'cast mismatch')
        folder,_=paths(a.cache,spec)
        path=folder/'plate.json'
        require(not folder.is_symlink() and not path.is_symlink() and path.is_file(),
                'missing actor plate')
        side=orbit.keypath(a.cache,spec,request)/'side.json'
        require(not side.parent.is_symlink() and side.is_file() and not side.is_symlink(),
                'missing actor view')
        a.actor_files[path]=digest(path)
        a.actor_files[side]=digest(side)
        plate=m.manifest(path)
        subject=plate['info']['fit']['subject']
        require(plate['spec']==spec and (index!=primary or subject==film['subject']),
                'changed actor plate')
        # Geometry independently binds this plate to the recorded source inputs.
        return dict(actor=actor,role=index,subject=subject,plate=a.actor_files[path])

    actor=getattr(a,'actor',None)
    if getattr(a,'respuesta',None) is not None and actor is None:
        actor=film['actor']
        a.actor=actor
    index=primary
    if actor is not None:
        a.performer=performer(actor)
        index=a.performer['role']

    def resolve_score(role,score):
        if not score or 'events' not in score:
            return score
        from fixation import resolve
        sample=record['audio']['accent_sample']
        require(type(sample) is int and sample==score_clock['accent']*2400 and
                sample==base['audio']['accent_sample'],'changed score accent')
        with tempfile.TemporaryDirectory() as scratch:
            return resolve(a.nex,Path(scratch),rows,role,sample,score)

    a.mirada=resolve_score(index,getattr(a,'mirada',None))
    if getattr(a,'respuesta',None) is not None:
        role=1-index
        a.partner=performer(pair[role])
        a.respuesta=resolve_score(role,a.respuesta)
    if getattr(a,'lateral',None) is not None:
        from flank import plate
        roles=[index,1-index] if getattr(a,'respuesta',None) is not None else [index]
        a.views={}
        for role in roles:
            path,sha=plate(a.cache,specs,role,original)
            a.views[role]=(path,sha)
            a.actor_files[path]=sha
    require(len(record['frames'])==280,'incomplete scene')
    for k,(item,row) in enumerate(zip(record['frames'],rows)):
        require(item['tick']==k and item['role']==row[0] and item['yaw']==row[1] and
                (item['role']==primary or item==base['frames'][k]),'different shot')
        if not a.video:
            validate(a.source/f'frame_{k:03d}.png',item['sha256'])
    return record,original,specs,rows,index


def frames(a,record,decoded):
    original=record['frames']
    if a.video:
        # Use the original archived RGB conversion, with a forced local
        # container/codec and validated stream layout before decoding.
        from creator_rgb import rgb420
        decoded.mkdir()
        media=clock(a.media/'film.mp4',True)
        cmd=['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-c:v','h264',
             *media,'-map','0:v:0','-fps_mode','passthrough','-pix_fmt','+yuv420p',
             '-threads','1','-f','rawvideo','pipe:1']
        with subprocess.Popen(cmd,stdout=subprocess.PIPE) as stream:
            try:
                for k in range(280):
                    rgb=rgb420(stream.stdout.read(704*396*3//2))
                    Image.fromarray(rgb).save(decoded/f'frame_{k:03d}.png',compress_level=1)
                require(not stream.stdout.read(1) and stream.wait(timeout=30)==0,'unexpected video length')
            except BaseException:
                stream.kill()
                raise
        directory=decoded
        hashes=[digest(decoded/f'frame_{k:03d}.png') for k in range(280)]
    else:
        directory=a.source
        hashes=[f['sha256'] for f in original]
    def path(k):
        return validate(directory/f'frame_{k:03d}.png',hashes[k])
    def load(k):
        with Image.open(path(k),formats=['PNG']) as photo:
            require(photo.size==(704,396) and photo.mode=='RGB','invalid input frame')
            return np.asarray(photo)
    return path,load,hashes


def stamp(a,hashes):
    for path,expected in getattr(a,'actor_files',{}).items():
        require(not path.parent.is_symlink(),'linked actor input')
        validate(path,expected)
    files=[HERE/f for f in ('lid.nex','globe.nex','eyelid.py','ocular.py')]
    files.extend([ROOT/'ojos',ROOT/'entrega',HERE/'print_audio.py'])
    lashes=getattr(a,'pestanas',False)
    if lashes:
        files.extend(HERE/f for f in ('lash.nex','lashes.py','chart.py','light.py'))
    if a.video:
        files.append(ROOT/'tests/creator_rgb.py')
    if a.skin:
        files.extend(HERE/f for f in ('baseline.nex','deposit.nex','band.nex','surface_detail.py',
                                     'chart.py','surface.nex','light.py','night.py','scatter.nex'))
    if a.cornea:
        files.extend(HERE/f for f in ('front.nex','chief.nex','dome.nex','cap.py','chart.py',
                                     'light.py','night.py','scatter.nex'))
    wet=getattr(a,'wet',False)
    if wet:
        require(a.cornea,'wet pass needs corneal rays')
        files.extend([HERE/'tear.nex',HERE/'tear.py',HERE.parent/'beacon/lighting.py'])
    cue=getattr(a,'mirada',None)
    if cue:
        require(wet,'directed gaze requires a wet surface')
        files.extend([HERE/'fixation.nex',HERE/'fixation.py'])
        if 'score' in cue:
            files.append(HERE/'cues.nex')
    if any(score and 'points' in score for score in (cue,getattr(a,'respuesta',None))):
        files.append(HERE/'accommodation.nex')
    reuse={}
    if getattr(a,'lateral',None) is not None:
        require(type(a.lateral) is int and 1<=a.lateral<=100 and not (a.skin or a.lids_only or
                getattr(a,'base',None) or getattr(a,'perfil',None)),'incompatible lateral pass')
        files.extend(HERE/f for f in ('flank.py','regrain.nex','chart.py','light.py','surface_detail.py'))
        reuse['lateral']=dict(level=a.lateral,plates={str(i):sha for i,(_,sha) in a.views.items()})
    if getattr(a,'perfil',None) is not None:
        require(not (a.base or a.skin or a.lids_only) and
                type(a.perfil) is int and 1<=a.perfil<=100,'invalid profile revision')
        files.extend(HERE/f for f in ('flag.nex','flag.py','chart.py','light.py'))
        reuse['profile']=a.perfil
    if getattr(a,'respuesta',None) is not None:
        require(cue and not getattr(a,'base',None),'invalid reverse angle')
        reuse['response']=dict(performer=a.partner,fixation=a.respuesta)
        if 'score' in a.respuesta:
            files.append(HERE/'cues.nex')
    if getattr(a,'base',None):
        manifest=a.base/'result.json'
        require(not manifest.is_symlink() and manifest.is_file() and
                manifest.stat().st_size<2**20,'invalid base manifest')
        reuse['reuse']=digest(manifest)
    return dict(version='nex-eyes/1',nex=digest(a.nex),parent=digest(a.source/'result.json'),
                control=digest(a.control/'result.json'),driver=digest(ROOT/'ojos'),
                input='decoded-h264' if a.video else 'rgb',frames=content(hashes),
                lids_only=a.lids_only,master=a.master,skin=a.skin,cornea=a.cornea,
                **({'performer':a.performer} if getattr(a,'actor',None) is not None else {}),
                programs={p.name:digest(p) for p in files},**({'wet':True} if wet else {}),
                **({'pestanas':True} if lashes else {}),**({'fixation':cue} if cue else {}),**reuse)


def unchanged(a,record,hashes,rows,index,sha):
    """Only skip work outside the open-eye interior of a directed gesture."""
    prior=m.manifest(validate(a.base/'result.json',sha))
    cue=a.mirada
    neutral=dict(start=-1,stop=-1,reflection=cue['reflection'])
    source=SimpleNamespace(**dict(vars(a),base=None,mirada=neutral))
    expected=dict(record['identity'],continuity=stamp(source,hashes))
    require(prior['identity']==expected and len(prior['frames'])==len(rows) and
            prior['lens']['fixation']['cue']==neutral,'different scene base')
    ranges=cue['score'] if 'score' in cue else [[cue['start'],cue['stop']]]
    reuse={}
    for k,item in enumerate(prior['frames']):
        original=record['frames'][k]
        changed=item['eyes']['changed']
        eyes=dict(input=hashes[k],original=original['sha256'],changed=changed)
        require(type(changed) is int and 0<=changed<=704*396 and
                (item['sha256']==hashes[k])==(changed==0) and
                (rows[k,0]==index or changed==0) and
                item==dict(original,eyes=eyes,sha256=item['sha256']),'different base frame')
        if rows[k,0]==index and rows[k,11]<=.04 and any(c[0]<k<c[1] for c in ranges):
            continue
        reuse[k]=item
    return reuse


def packets(movie):
    fields='packet=pts,dts,duration,size,data_hash:stream=time_base,extradata_hash'
    args=clock(movie,True)
    raw=subprocess.check_output(['ffprobe','-v','error',*args,'-select_streams','a:0',
        '-show_packets','-show_streams','-show_data_hash','sha256','-show_entries',fields,
        '-of','json'],timeout=60)
    doc=json.loads(raw)
    require(doc['packets'] and all('data_hash' in p for p in doc['packets']),'missing audio')
    return doc


def export(a,source,audio):
    # This is a visual revision. Preserve the actual source AAC packets.
    # Encoding the WAV again on another host can change the preview mix.
    movie=source/'film.mp4'
    original=packets(movie)
    stems=audio['stems']
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        folder=Path(tmp)
        for k in range(280):
            name=f'frame_{k:03d}.png'
            os.link(a.out/name,folder/name)
        for stem,sha in stems.items():
            name=stem+'.wav'
            m.seal(folder/name,validate(source/name,sha).read_bytes())
            validate(folder/name,sha)
        exports=m.write_movie(SimpleNamespace(nex=a.nex,out=folder,mp4=False),280)
        subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-n','-framerate','20',
            '-i','frame_%03d.png','-protocol_whitelist','file','-f','mov','-i',movie.resolve(),
            '-map','0:v:0','-map','1:a:0','-c:v','libx264','-pix_fmt','yuv420p','-crf','14',
            '-preset','medium','-threads','3','-c:a','copy','-movflags','+faststart',
            'film.mp4'],cwd=folder,check=True,timeout=300)
        require(packets(folder/'film.mp4')==original,'source AAC or timing changed')
        exports['film.mp4']=digest(folder/'film.mp4')
        for name in [*(s+'.wav' for s in stems),*exports]:
            dst=a.out/name
            if dst.exists():
                validate(dst,digest(folder/name))
            else:
                os.link(folder/name,dst)
    return dict(audio=dict(stems=stems,lufs=audio['lufs'],accent_sample=audio['accent_sample'],
                           copied=True,aac=content(original)),exports=exports)


def revise(a,temp):
    start=time.monotonic()
    record,original,specs,rows,index=inspect_take(a)
    path,load,hashes=frames(a,record,temp/'decoded')
    proof=stamp(a,hashes)
    reuse=unchanged(a,record,hashes,rows,index,proof['reuse']) if 'reuse' in proof else {}
    identity=dict(record['identity'],continuity=proof)
    charts=[]
    try:
        ticks=list(range(280))
        work=m.checkpoint(a,identity,ticks)
        items=work['frames']
        first=len(items)
        require(not a.pause or a.pause<280-first,'pause beyond end')
        # One decoded timeline, separate material, calibration and temporary
        # ray files per actor. At a cut select the matching rig, never a blend.
        assignments={index:(proof.get('performer',identity['lumen']),proof.get('fixation'),'lens')}
        if 'response' in proof:
            other=proof['response']
            assignments[1-index]=(other['performer'],other['fixation'],'response_lens')
        players={}
        for role,(subject,score,label) in assignments.items():
            chart=Geometry(a.nex,a.cache,original,specs,role,subject['subject'])
            charts.append(chart)
            painter=Eyelids(a.nex,chart,rows,load,lashes=proof.get('pestanas',False))
            lens=None
            if a.cornea:
                from cap import Cornea
                slot=temp/label
                slot.mkdir()
                lens=Cornea(a.nex,slot,chart,rows,load,wet=proof.get('wet',False),cue=score)
                if first:
                    require(work.get(label)==lens.proof,'different cornea on resume')
                work[label]=lens.proof
            players[role]=(painter,lens)
        if a.skin:
            from surface_detail import Detail
            surface=Detail(a.nex,temp,chart,rows,load)
            info=dict(views=surface.views,covered=surface.covered,atlas=digest(temp/'surface.f32'))
            if first:
                require(work.get('material')==info,'different material on resume')
            work['material']=info
        if 'profile' in proof:
            from flag import schedule,revise as profile
            lights=schedule(a.nex,rows,proof['profile'])
        if 'lateral' in proof:
            from flank import Flank
            flanks={i:Flank(a.nex,temp,*a.views[i],a.lateral) for i in players}
        for k,f in enumerate(items):
            require(f['role']==rows[k,0] and f['yaw']==rows[k,1] and
                    f['eyes']['input']==hashes[k],'different checkpoint frame')
            if k in reuse:
                require(f==reuse[k],'different base on resume')
        if first<280:
            run=dict(first=first,count=0,unet=0)
            work['runs'].append(run)
        for k in ticks[first:]:
            player=players.get(int(rows[k,0]))
            active=player is not None and (not a.lids_only or player[0].motion[k,1]>=0)
            change=detail=0
            if active and k not in reuse:
                painter,lens=player
                original=load(k)
                # Use a single iris solution. The contact and release of the
                # two eyelids retain the exact same material as the control.
                if a.cornea and rows[k,11]<=.04:
                    pixels,change=lens.frame(k,original,painter.disks[k])
                else:
                    pixels,change=painter.frame(k,original)
                if a.skin:
                    pixels,detail=surface.frame(k,pixels)
                    require(change+detail==int((pixels!=original).any(-1).sum()),'skin overlaps eyes')
                if 'profile' in proof:
                    pixels,detail=profile(painter.chart,rows[k],lights[k],pixels)
                    require(change+detail==int((pixels!=original).any(-1).sum()),'profile overlaps eyes')
                if 'lateral' in proof:
                    pixels,detail=flanks[int(rows[k,0])].frame(painter.chart,rows[k],pixels)
                    require(change+detail==int((pixels!=original).any(-1).sum()),'lateral overlaps eyes')
            target=a.out/f'frame_{k:03d}.png'
            if k in reuse:
                f=reuse[k]
                cached=validate(a.base/target.name,f['sha256'])
                m.seal(target,cached.read_bytes())
                validate(target,f['sha256'])
                run['reused']=run.get('reused',0)+1
            elif change or detail:
                buf=io.BytesIO()
                Image.fromarray(pixels).save(buf,format='PNG',compress_level=2)
                m.seal(target,buf.getvalue())
            else:
                m.seal(target,path(k).read_bytes())
                validate(target,hashes[k])
            if k not in reuse:
                f=dict(record['frames'][k],sha256=digest(target),
                       eyes=dict(input=hashes[k],changed=change,original=record['frames'][k]['sha256']))
            if a.skin:
                f['skin_pixels']=detail
            if 'profile' in proof:
                f['profile_pixels']=detail
            if 'lateral' in proof:
                f['lateral_pixels']=detail
            items.append(f)
            run.update(count=len(items)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
            m.publish(a.out/'progress.json',work)
            if run['count']==a.pause:
                return dict(paused=len(items),unet=0)
        media=export(a,a.media,record['audio'])
        require(stamp(a,hashes)==proof,'inputs changed')
        m.publish(a.out/'result.json',dict(work,**media))
    finally:
        for chart in charts:
            chart.close()
    return None


def deliver(a):
    cmd=[ROOT/'entrega',a.out,'--nex',a.nex,'-o',a.out.parent/'kit']
    result=json.loads(subprocess.check_output(cmd+(['--master'] if a.master else [])))
    require(result==dict(files=9+int(a.master),unet=0),'wrong delivery')
    return result
