"""Portable short ES/EN requests, editable timing and sound with no sampler dependency."""
import os
from pathlib import Path
import subprocess
import tempfile
import unicodedata

import numpy as np

from plate import HERE, m, specification, integer, require, vector
from direction import packed, phrase


def run(nex,program,files):
    with tempfile.TemporaryDirectory() as tmp:
        for name,value in files.items():
            (Path(tmp)/name).write_text(value)
        result=subprocess.run([str(nex.resolve()),'run',str(HERE/program)],cwd=tmp,
                              env=dict(os.environ,NEX_NO_UPDATE='1'),capture_output=True,timeout=30)
        require(result.returncode==0,'invalid direction or timeline')
        return result.stdout.splitlines()


def parse(nex,line,cast=m.DEFAULT):
    require(type(line) is str and 5<=len(line)<=160 and line.isprintable(),'one brief line')
    text=unicodedata.normalize('NFC',line.lower()).strip().removesuffix('.')
    text=text.translate(str.maketrans('áéíóú','aeiou'))
    require(text.isascii(),'ES/EN text')
    require(type(cast) is list and 2<=len(cast)<=64 and all(type(r) is list and len(r)==5
            and type(r[0]) is str for r in cast),'cast entries')
    names=[r[0] for r in cast]
    require(len(set(names))==len(names),'duplicate handle')
    result=run(nex,'read.nex',{'request.txt':text,'cast.json':packed(names)})
    a,b,club,doubt,voice=map(int,vector(result[0],5))
    return dict(version='nex-duet/1',pair=[names[a],names[b]],room=['taxi','jazz'][club],
                doubt=doubt,variant=0,spacing=188,hit=36,wait=17,voice=voice,
                angle=15.4,gain=1.,blinks=[[13,75,137],[28,94,149]])


def score(nex,job,cast=m.DEFAULT):
    require(type(job) is dict and set(job)=={'version','pair','room','doubt','variant','spacing',
            'hit','wait','voice','angle','gain','blinks'} and job['version']=='nex-duet/1','job fields')
    require(integer(job['doubt'],0,1) and integer(job['hit'],32,40) and integer(job['wait'],13,21)
            and type(job['voice']) is int and job['voice'] in (1,2,5),'clock or instrument')
    for field,limit in (('angle',18),('gain',1)):
        require(type(job[field]) in (float,int) and 0<=job[field]<=limit,'performance range')
    peaks=job['blinks']
    require(type(peaks) is list and len(peaks)==2 and all(type(t) is list and len(t)<=8 and
        all(integer(h,4,154) for h in t) and all(b-a>=10 for a,b in zip(t,t[1:])) for t in peaks),
        'blink timing')
    spec=specification(job['pair'],job['room'],job['variant'],job['spacing'],cast)
    act={k:job[k] for k in ('hit','wait','angle','gain','doubt','blinks')}
    act['club']=int(job['room']=='jazz')
    lines=run(nex,'beat.nex',{'act.json':packed(act)})
    require(len(lines)==480,'short timeline')
    cam,l,r=[np.stack([vector(x,size) for x in lines[i::3]]) for i,size in enumerate((12,16,16))]
    require(np.array_equal(cam[:,11],np.arange(160)) and np.all(np.isfinite(cam)) and
            np.all((cam[:,3]>=.27)&(cam[:,3]<=.55)) and np.all(abs(cam[:,0])<1.4),'camera range')
    for row in (l,r):
        require(np.all(np.isfinite(row)) and np.max(abs(row[:,7]))<=19 and
                np.all((row[:,8]>=0)&(row[:,8]<=1)),'actor range')
    cue=dict(voice=job['voice'],rain=1-act['club'],rail=0,frames=160,fps=20,seed=9743,
             pan=(cam[:,0]/1.4).tolist(),power=cam[:,2].tolist(),accent=job['hit'])
    notes=phrase(8)
    if act['club']:
        for note in notes:
            note[1]+=3
            if note[0]%40==18:
                note[0]+=1
    # A call and answer on opposite sides. Hold the score for the acting comparison.
    for start,side,pitches in [(job['hit']+4,-.59,[69,74]),(job['hit']+4+job['wait'],.59,[76,72])]:
        for j,pitch in enumerate(pitches):
            notes.append([start+6*j,pitch+3*act['club'],9,.104,side,-1])
    cue['notes']=notes
    return spec,(cam,l,r),cue
