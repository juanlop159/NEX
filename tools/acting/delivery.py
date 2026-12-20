"""A small deliverable. Retain the exact pictures and audio of the verified wide export."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import wave

import numpy as np
from PIL import Image

from panorama import View, digest, manifest, regular, require
from shutter import choose, select, windows, PROGRAM
from wide_export import packets, movie, audio_hash, FFMPEG, SIZE

VERSION='nex-action/1'


def clock(path,n):
    # ffprobe releases add different stream tags and dispositions. The strict
    # original comparison in wide_export is still mandatory at creation time.
    stream,rows=packets(path,n,SIZE)
    config=('codec_name','sample_rate','channels','time_base','start_pts',
            'nb_frames','duration_ts','extradata_hash')
    fields=('stream_index','pts','dts','size','duration','data_hash')
    stable=audio_hash([[stream[k] for k in config],[[row[k] for k in fields] for row in rows]])
    return stable,len(rows),audio_hash((stream,rows))


def listen(folder,n):
    with wave.open(str(folder/'mix.wav'),'rb') as f:
        count=n*2400
        require(f.getparams()[:4]==(2,2,48000,count),'wrong mix format')
        pcm=f.readframes(count)
        require(len(pcm)==count*4,'incomplete mix')
    data=subprocess.check_output([*FFMPEG,*movie(folder/'film.mp4'),'-map','0:a:0','-f','s16le','-'],
                                 timeout=60)
    require(len(pcm)<=len(data)<len(pcm)+4096 and len(data)%4==0,'wrong AAC length')
    x,y=[np.frombuffer(a,dtype='<i2').astype('f').reshape(-1,2) for a in (pcm,data[:len(pcm)])]
    rms=np.sqrt(np.mean(x*x,axis=0,dtype=np.float64))
    residual=np.sqrt(np.mean((x-y)**2,axis=0,dtype=np.float64))
    require(np.all((rms>0)&(residual<.1*rms)),'AAC differs from mix')
    return (residual/rms).tolist()


def pictures(folder,ticks):
    # Match selected lossless stills against their actual display positions.
    expression='+'.join(f'eq(n\\,{k})' for k in ticks)
    data=subprocess.check_output([*FFMPEG,*movie(folder/'film.mp4'),'-map','0:v:0',
          '-vf','select='+expression,'-fps_mode','passthrough','-pix_fmt','rgb24',
          '-threads','1','-f','rawvideo','-'],timeout=60)
    require(len(data)==len(ticks)*SIZE[0]*SIZE[1]*3,'missing selected frame')
    output=np.frombuffer(data,dtype=np.uint8).reshape(len(ticks),SIZE[1],SIZE[0],3)
    errors=[]
    for k,row in zip(ticks,output,strict=True):
        with Image.open(folder/f'{k}.png',formats=['PNG']) as image:
            require(image.mode=='RGB' and image.size==SIZE and image.n_frames==1,'wrong photo format')
            mae=float(np.abs(np.asarray(image,dtype=np.int16)-row).mean())
            require(mae<5,'photo does not match movie')
            errors.append(mae)
    return errors


def low_contrast(group,j):
    # Advisory, in 8-bit gray levels. Darkness can be intentional.
    small,large=sorted((group[j][5],group[j][8]))
    return small<55 and (large<55 or small<.65*large)


def check(exe,folder,expected=None):
    file=regular(folder/'result.json',expected)
    pinned=digest(file)
    require(file.stat().st_size<=131072,'invalid receipt size')
    d=manifest(file)
    n=d['frames']
    require(d['version']==VERSION and type(n) is int and n in (160,280)
            and d['selector']==digest(PROGRAM) and d['samples']==n*2400 and d['unet']==0,
            'different selector or clock')
    def valid(value):
        return type(value) is str and re.fullmatch('[0-9a-f]{64}',value)
    require(all(k in d for k in ('program','export','files','origin','cascade','beats','cuts','photos')),
            'incomplete delivery receipt')
    program=d['program']
    export=d['export']
    cells=d['cascade']['cells']
    require(d['cascade']['version']=='nex-cascade/1' and type(cells) is list and len(cells)==2
            and all(type(c) is int and 0<=c<=512**2 for c in cells),'invalid hair receipt')
    require(type(program) is dict and set(program)=={'accion','shutter.py','delivery.py'}
            and all(valid(v) for v in program.values()) and (d['origin'] is None or valid(d['origin']))
            and all(valid(d[k]) for k in ('engine','source','take','wide','aac')),'invalid provenance')
    require(export['frames']==n and export['samples']==n*2400 and valid(export['rgb'])
            and valid(export['aac_packets_sha256']) and export['mp4']==d['files']['film.mp4']
            and 0<=export['last_frame_mae']<=export['max_frame_mae']<5,'invalid wide export')
    if 'bounce' in d:
        light=d['bounce']
        require(light['version']=='nex-bounce/1' and light['frames']==n and valid(light['clock'])
                and light['solver']==digest(PROGRAM.with_name('bounce.nex')),'different eye renderer')
    beats=d['beats']
    cuts=d['cuts']
    require(all(type(seq) is list and all(type(k) is int and 0<=k<n for k in seq)
                and seq==sorted(set(seq)) for seq in (beats,cuts))
            and 1<=len(beats)<=n//40 and len(cuts)<len(beats),'invalid time marks')
    if cuts:
        require(all(a<cut<b for a,cut,b in zip(beats[-len(cuts)-1:-1],cuts,
                    beats[-len(cuts):],strict=True)),'cut outside beat interval')
    picks=d['photos']
    require(len(picks)==len(beats),'missing photos')
    rows=[]
    for b,entry,candidates in zip(beats,picks,windows(n,beats,cuts),strict=True):
        group=entry['rows']
        require(b==entry['beat'] and type(entry['tick']) is int and entry['tick'] in candidates
                and all(type(row) is list and len(row)==10 and all(type(x) in (int,float) for x in row)
                        for row in group) and [b+row[0] for row in group]==candidates,'invalid candidates')
        rows.append(group)
    contrast=[]
    for entry,group,j in zip(picks,rows,select(exe,rows),strict=True):
        if low_contrast(group,j):
            contrast.append(entry['tick'])
        row=group[j]
        require(entry['beat']+row[0]==entry['tick'] and entry['review'] is (row[1]>.18 or row[2]>2.5),
                'different photo decision')
    ticks=[item['tick'] for item in picks]
    names={f'{k}.png' for k in ticks}|{'mix.wav','film.mp4'}
    require(set(d['files'])==names and {p.name for p in folder.iterdir()}==names|{'result.json'},
            'unexpected file inventory')
    for name in names:
        stamp=d['files'][name]
        require(re.fullmatch('[0-9a-f]{64}',stamp),'invalid digest')
        regular(folder/name,stamp)
    stable,count,_=clock(folder/'film.mp4',n)
    require(stable==d['aac'] and count==export['packets'],'different AAC clock or packets')
    residual=listen(folder,n)
    errors=pictures(folder,ticks)
    regular(file,pinned)
    for name in names:
        regular(folder/name,d['files'][name])
    return dict(frames=n,photos=ticks,mae=errors,audio=residual,unet=0,
                review=[item['tick'] for item in picks if item['review']],contrast=contrast)


def bundle(exe,night,take,wide,stage,prior,*,bounce=False):
    view=View(exe,night,take,[0,0,0])
    t=view.doc
    token=digest(regular(wide/'result.json'))
    w=manifest(wide/'result.json')
    req=w['request']
    plan=t['plan']
    if prior:
        require(prior['plan']==plan and prior['stems']==t['audio']['stems'],'different replay')
    require(t['gesture']['version']=='nex-gesture/1' and t['volume']['cascade']['version']=='nex-cascade/1'
            and w['version']=='nex-panorama/1' and w['preview'] is False
            and req['version']=='nex-wide-plan/1' and req['source']==view.source and req['film']==view.movie
            and req['camera']==w['camera']==view.camera and w['unet']==plan['unet']==0
            and len(w['frames'])==w['export']['frames']==req['frames']==view.n
            and all(req[k]['version']=='nex-'+k+'/1' for k in ('finish','ambient','fiber','cloth')),
            'different camera or performance')
    for k,row in enumerate(w['frames']):
        require(row['tick']==k and row['input']==view.records[k]['sha256'],'different frame source')
    picks=choose(view,wide,w)
    stage.mkdir()
    def copy(src,name,sha):
        shutil.copyfile(regular(src,sha),stage/name)
        regular(stage/name,sha)
        return sha
    files={'film.mp4':copy(wide/'film.mp4','film.mp4',w['export']['mp4']),
           'mix.wav':copy(take/'resonance.wav','mix.wav',t['audio']['stems']['resonance'])}
    for item in picks:
        k=item['tick']
        files[f'{k}.png']=copy(wide/f'frame_{k:03d}.png',f'{k}.png',w['frames'][k]['sha256'])
    stable,_,raw=clock(stage/'film.mp4',view.n)
    require(raw==w['export']['aac_packets_sha256'],'different export probe or audio')
    doc=dict(version=VERSION,selector=digest(PROGRAM),engine=digest(exe),files=files,
             frames=view.n,samples=plan['samples'],unet=0,beats=plan['beats'],photos=picks,
             cuts=req.get('journey',{}).get('cuts',[]),aac=stable,
             source=view.source,take=view.movie,wide=token,origin=prior and prior['source'],
             program={p.name:digest(p) for p in (Path(__file__),PROGRAM.with_suffix('.py'),
                       PROGRAM.parents[2]/'accion')},export=w['export'],cascade=t['volume']['cascade'])
    require(('bounce' in req)==bounce,'different eye treatment')
    if bounce:
        solver=digest(PROGRAM.with_name('bounce.nex'))
        require(req['programs']['tools']['bounce.nex']==solver,'different eye renderer')
        doc['bounce']=dict(req['bounce'],solver=solver)
    with (stage/'result.json').open('x') as handle:
        print(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False),file=handle)
    result=check(exe,stage)
    regular(take/'result.json',view.movie)
    regular(night/'result.json',view.source)
    regular(wide/'result.json',token)
    return result
