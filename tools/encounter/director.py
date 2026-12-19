"""Compile a brief line to an editable score, synchronized camera and two performances."""
from pathlib import Path
import os
import subprocess
import tempfile
import unicodedata

import numpy as np

from wide import DEFAULT, HERE
from sets import STATION, QUAY, plate
from direction import packed, phrase
from worker import require, parse_job, integer
from render import vector


def invoke(nex,name,files):
    with tempfile.TemporaryDirectory() as temp:
        for key,value in files.items():
            (Path(temp)/key).write_text(value)
        proc = subprocess.run([str(nex.resolve()),'run',str(HERE/name)],env=dict(os.environ,NEX_NO_UPDATE='1'),
                              capture_output=True,cwd=temp,timeout=30)
        require(proc.returncode==0,'invalid direction or timeline: '+proc.stderr.decode()[:160])
        return proc.stdout.splitlines()


def program(nex,line,cast=DEFAULT):
    require(type(line) is str and 3<=len(line)<=180 and line.isprintable(),'one short direction')
    text = unicodedata.normalize('NFC',line.lower().strip().removesuffix('.'))
    words = text.translate(str.maketrans('áéíóú','aeiou'))
    require(words.isascii(),'ES or EN direction')
    names = [r[0] for r in cast]
    require(2<=len(names)<=64 and all(type(s) is str and s.isascii() and s.isalnum()
            and s.islower() and len(s)<=24 for s in names) and len(set(names))==len(names),'cast handles')
    raw = invoke(nex,'line.nex',{'direction.txt':words,'cast.json':packed(names)})
    left,right,bye,quay,rain,voice = map(int,vector(raw[0],6))
    scene = QUAY if quay else STATION
    return dict(version='nex-encounter/1',cut=[0,38,94,146,207,248,280],
                first=names[left],second=names[right],place=scene,variant=[0,0,0],
                farewell=bye,hit=54,strength=1.,rain=rain,voice=voice,
                blinks=[[47,84,158,199,266],[110,139,226]])


def compose(job,cast=DEFAULT):
    require(type(job) is dict and set(job)=={'version','cut','first','second','place','variant',
            'farewell','hit','strength','rain','voice','blinks'} and
            job['version']=='nex-encounter/1','unexpected shot fields')
    require(job['first']!=job['second'],'two distinct roles')
    for key in ('first','second'):
        name=job[key]
        require(type(name) is str and name.isascii() and name.isalnum() and len(name)<=24,'invalid name')
    cuts,hit = job['cut'],job['hit']
    require(type(cuts) is list and len(cuts)==7 and cuts[0]==0 and cuts[-1]==280 and
            all(integer(v,0,280) for v in cuts) and all(b-a>=20 for a,b in zip(cuts,cuts[1:])),
            'six nonempty shots')
    require(integer(hit,48,61) and cuts[1]+6<=hit and hit+26<cuts[2]<hit+46 and
            cuts[3]>hit+77,'cut across reaction')
    require(type(job['strength']) in (float,int) and 0<=job['strength']<=1.1,'expression strength')
    require(integer(job['farewell'],0,1) and integer(job['rain'],0,1)
            and type(job['voice']) is int and job['voice'] in (1,2,5),'intent or instrument')
    order=[0,1,2,1,2,1]
    require(type(job['blinks']) is list and len(job['blinks'])==2,'two blink tracks')
    for who,peaks in enumerate(job['blinks'],1):
        require(type(peaks) is list and 1<=len(peaks)<=12 and all(integer(k,0,279) and
                any(start+4<=k<end-5 and a==who for a,start,end in zip(order,cuts,cuts[1:]))
                for k in peaks) and all(y-x>=10 for x,y in zip(peaks,peaks[1:])), 'blink timing')
    variants=job['variant']
    require(type(variants) is list and len(variants)==3,'three set variants')
    specs=[plate(name,side,job['place'],v,cast) for name,side,v in
           zip((None,job['first'],job['second']),(0,1,-1),variants)]
    for spec in specs:
        parse_job(spec['job'])
        role=spec['role']
        if role:
            from casting_prompt import candidate
            require(integer(role['attempts'],1,4) and integer(role['blink'],1,4),'cast budget')
            for i in range(role['attempts']):
                parse_job(candidate(role['text'],role['seed'],i))
    script=dict(cuts=cuts,order=order,**{k:job[k] for k in ('farewell','strength','hit','blinks')})
    return specs,script


def compile_score(nex,job,cast=DEFAULT):
    specs,script=compose(job,cast)
    lines=invoke(nex,'block.nex',{'plan.json':packed(script)})
    require(len(lines)==840,'timeline length')
    cam,left,right=[np.stack([vector(r,n) for r in lines[i::3]]) for i,n in enumerate((9,16,16))]
    require(np.all(abs(cam[:,7])<=1) and np.all((cam[:,6]>=.30)&(cam[:,6]<=.54)), 'light controls')
    for row in (left,right):
        require(np.all(abs(row[:,7])<=18) and np.all(abs(row[:,0])<=18)
                and np.all((row[:,8]>=0)&(row[:,8]<=1)), 'performance range')
    notes=phrase(14)
    if job['farewell']:
        for note in notes:
            if note[0]>=120:
                note[1]-=5
                note[3]*=.72
    # Answer the station chime with one short phrase in the opposite ear.
    for k,pitch in enumerate([74,76,81] if not job['farewell'] else [74,72,69]):
        notes.append([job['hit']+43+7*k,pitch,9,.084,-.46+.16*k,1])
    cue = dict(frames=280,fps=20,rail=int(job['place']==STATION),rain=job['rain'],
               voice=job['voice'],notes=notes,seed=3791,accent=job['hit'],
               pan=cam[:,7].tolist(),power=cam[:,5].tolist())
    return specs,cam,left,right,cue
