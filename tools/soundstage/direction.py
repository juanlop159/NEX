"""Small NEX directions, exact editable jobs and a shared frame/sample clock."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

STAGE = Path(__file__).resolve().parent
NEURAL = STAGE.parent/'neural'
sys.path.insert(0,str(NEURAL))
from attention import score
from nocturne import lighting
from portrait_cast import manifest
from recast import matte
from render import vector
from worker import require


def packed(data):
    return json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def content(data):
    return hashlib.sha256(packed(data).encode()).hexdigest()


def program(nex,text):
    require(type(text) is str and text.isprintable() and 1<=len(text)<=480,'one printable direction')
    words,sep,custom = unicodedata.normalize('NFC',text).partition('|')
    require(not sep or (custom.strip() and '|' not in custom),'one custom scene prompt')
    with tempfile.TemporaryDirectory() as temp:
        (Path(temp)/'direction.txt').write_text(words.lower().strip().removesuffix('.'),encoding='utf-8')
        result = subprocess.run([str(nex.resolve()),'run',str(STAGE/'direct.nex')],cwd=temp,
                                env=dict(os.environ,NEX_NO_UPDATE='1'),capture_output=True,timeout=15)
    require(result.returncode==0,'expected Sol train piano rain [left] [short], or Sol tren piano lluvia')
    rail,voice,rain,side,seconds = map(int,vector(result.stdout.strip(),5))
    scene = manifest(STAGE/'train.json' if rail else NEURAL/'scenes/sol-midnight.json')
    if sep:
        scene['job']['prompt'] = custom.strip()
    motion = 'passage' if seconds==14 else 'arrival'
    return dict(version='nex-av/1',picture=dict(actor='sol',scene=scene,opening=manifest(STAGE/'platform.json') if rail and not sep else None,
                wind=-.41,turn=2.5,side=side,
                score=manifest(NEURAL/'performances'/(motion+'.json'))),
                sound=dict(voice=voice,rail=rail,rain=rain,seed=3791,notes=phrase(seconds)))


def phrase(seconds):
    # Five tones per voicing. Each note specifies start tick, MIDI pitch,
    # length, amplitude, stereo pan and voice (-1 inherits the lead).
    chords = [(38,53,57,64,72),(34,53,60,62,69),(41,52,57,60,67),(36,55,58,62,64)]
    if seconds==14:
        chords.extend([(34,50,57,60,65),(33,52,55,60,64),(38,53,57,64,69)])
    notes=[]
    for j,(bass,a,b,c,d) in enumerate(chords):
        t=j*40
        notes.extend([[t,bass,33,.14,-.04,4],[t+1,a,35,.061,-.42,2],
                      [t+3,b,31,.052,.38,2],[t+4,c,23,.22,-.19,-1]])
        if j!=len(chords)-1:
            notes.extend([[t+18,d,12,.15,.23,-1],[t+29,b,10,.094,-.12,-1]])
    return notes


def compile_job(nex,job):
    require(set(job)=={'version','picture','sound'} and job['version']=='nex-av/1','job schema')
    v,a = job['picture'],job['sound']
    require(set(v)=={'actor','scene','opening','wind','turn','side','score'} and v['actor']=='sol','one calibrated actor')
    require(type(v['side']) is int and v['side'] in (-1,1)
            and type(v['wind']) in (int,float) and -1<=v['wind']<=1
            and type(v['turn']) in (int,float) and 0<=v['turn']<=2.5,'wind, side or turn')
    require(set(a)=={'voice','rain','rail','notes','seed'} and type(a['notes']) is list
            and 1<=len(a['notes'])<=96,'sound fields')
    for key,values in dict(voice=(1,2,5),rain=(0,1),rail=(0,1),seed=range(1,1000001)).items():
        require(type(a[key]) is int and a[key] in values,'bad '+key)
    require(v['scene']['shift']==[0,0],'fixed registration')
    require(v['opening'] is None or v['opening']==manifest(STAGE/'platform.json'),'opening calibration')
    mask=matte(nex,v['scene'])
    rig=manifest(NEURAL/'portraits/sol-rig.json')
    for x,y,r,*_ in rig['eyes']+[rig['mouth']]:
        require(all(mask[int(y//8),int(u//8),0]==1 for u in (x-r,x,x+r)),'unprotected landmark')
    timing=v['score']
    rows=score(nex,timing)
    n=len(rows)-1
    require(timing['fps']==20 and n in (160,280) and timing['blinks'],'expected 8 or 14 seconds with blinks')
    for note in a['notes']:
        require(type(note) is list and len(note)==6,'note fields')
        k,midi,duration,gain,pan,kind=note
        require(all(type(x) is int for x in (k,midi,duration,kind)) and
                0<=k<n and 24<=midi<=100 and 1<=duration<=min(n-k,80) and -1<=kind<=5 and
                type(gain) in (float,int) and 0<=gain<=1 and type(pan) in (float,int) and -1<=pan<=1,
                'invalid note')
    signals=lighting(nex,rows,20,v['side'],v['turn'])
    return rows,signals,dict(**a,frames=n,fps=20,accent=int(signals[:-1,2].argmax()),
                             pan=(signals[:-1,0]/1.4).tolist(),power=signals[:-1,2].tolist())
