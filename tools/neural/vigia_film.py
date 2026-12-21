"""Run the common NEX score and decode a performance without U-Net."""
import subprocess
import time

import numpy as np
from PIL import Image

from dupla import HERE, digest, require, publish, rgb8, rss, vector
from portrait_take import decoder
from vigia_motion import Stage
from vigia_replay import load_bank

SOURCES = ('vigia_clock.nex','vigia_jaw.nex','vigia_motion.py','vigia_replay.py','vigia_film.py',
           'head.nex','head_turn.py','attention.py','portrait_take.py','articulation.py',
           'orilla_neck.py','../../lib/score_render.nex')


def clock(a, tmp, audio=False):
    lines = subprocess.check_output([a.nex,'run',HERE/'vigia_clock.nex',str(a.yaw),str(a.cue),
                                     str(int(audio))],cwd=tmp,timeout=120).splitlines()
    require(len(lines)==1+int(audio),'unexpected score')
    track = vector(lines[0],400).reshape(80,5)
    require(np.max(abs(track[:,0]))<=12 and track[a.cue+6,2]==1.,'out of range score')
    return track, float(lines[1]) if audio else None


def film(a, tmp, bank):
    start = time.monotonic()
    meta,rig,keys = load_bank(bank,a.nex,a.backend)
    weight = a.weights/'taesd_decoder.safetensors'
    if a.detail:
        from faceta_detail import Surface
        prepare,expand,readout = decoder(weight,a.backend,split=True)
    else:
        prepare,tail = decoder(weight,a.backend)
    stage = Stage(a,tmp,meta,rig,[prepare(z.copy()) for z in keys])
    if a.detail:
        surface = Surface(stage,expand,readout)
    if a.bank:
        a.out.mkdir(exist_ok=False)
    track,loudness = clock(a,a.out,not a.frames)
    doc = dict(version='nex-vigia/1',fps=20,count=80,unet=a.budget,backend=a.backend,
               yaw=a.yaw,cue=a.cue,control=a.control,preview=bool(a.frames),eye=meta['eye'],
               bank=digest(bank/'bank.json'),nex=digest(a.nex),lids=stage.lids,
               sources={name:digest(HERE/name) for name in SOURCES},records=[])
    if a.detail:
        doc.update(detail=True)
        for name in ('faceta_detail.py','faceta.nex','faceta_plate.nex'):
            doc['sources'][name]=digest(HERE/name)
    if a.penumbra:
        from penumbra import locate
        stage.fold=locate(stage,surface)
        doc.update(penumbra=stage.fold)
        for name in ('penumbra.py','penumbra_fold.nex'):
            doc['sources'][name]=digest(HERE/name)
    for i in a.frames or range(80):
        dest = a.out/f'frame_{i:03}.png'
        field,row = stage.frame(track[i])
        photo = rgb8(surface.render(field,row) if a.detail else tail(field))
        if not i:
            with Image.open(bank/'scene.png') as first:
                require(np.array_equal(photo,np.asarray(first)),'opening diverged from sampling')
        Image.fromarray(photo).save(dest,compress_level=2)
        row.update(tick=i,sample=2400*i,event=track[i].tolist(),png=digest(dest))
        doc['records'].append(row)
    if not a.frames:
        subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-framerate','20','-i','frame_%03d.png',
                        '-i','mix.wav','-map','0:v','-map','1:a','-c:v','libx264','-threads','2',
                        '-preset','fast','-crf','15','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k',
                        '-movflags','+faststart','film.mp4'],cwd=a.out,check=True,timeout=180)
        doc.update(movie=digest(a.out/'film.mp4'),wav=digest(a.out/'mix.wav'),lufs=loudness)
    doc.update(seconds=time.monotonic()-start,rss_bytes=rss())
    publish(a.out/'take.json',doc)
    return doc
