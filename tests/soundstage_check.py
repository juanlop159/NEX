"""Run without weights. Pass --tokens only with the local o200k_base vocabulary."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/soundstage'))
from direction import STAGE, NEURAL, compile_job, packed, program
from camera import rigged_head, shower
from film import picture_id, sources, reuse
from portrait_cast import manifest
from recast import matte

CASES=[
    ('Sol tren piano lluvia','Sol at train with piano and rain'),
    ('Sol en calle con pad y viento izquierda corto','Sol street pad wind left short'),
    ('Sol calle cuerdas lluvia corto','Sol street pluck rain short'),
    ('Sol tren piano viento | warm lanterns over the street',
     'Sol train piano wind | warm lanterns over the street')
]


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('accepted invalid data')


def tokens(nex):
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    def cost(s):
        return len(enc.encode_ordinary(s))
    summary=[]
    for es,en in CASES:
        job=program(nex,es)
        assert packed(job)==packed(program(nex,en))
        # A second baseline has access to the same presets and communicates
        # only the editable choices, without repeating the embedded tables.
        p,a=job['picture'],job['sound']
        simple={'actor':'sol','place':'train' if a['rail'] else 'street',
                'voice':{1:'pluck',2:'pad',5:'piano'}[a['voice']],
                'weather':'rain' if a['rain'] else 'wind'}
        if p['score']['intervals']==160:
            simple['duration']=8
        if p['side']==-1:
            simple['side']='left'
        if '|' in es:
            simple['prompt']=p['scene']['job']['prompt']
        short=cost(es)
        full=cost(packed(job))
        structured=cost(packed(simple))
        assert short<structured<full
        summary.append(dict(line=es,brief=short,compact_fields=structured,full=full,
                            structured=packed(simple),command=cost('python3 tools/soundstage/film.py '+repr(es)+' --nex "$NEX"')))
    return dict(encoding='o200k_base',examples=summary)


def test(nex):
    src=sources()
    for es,en in CASES:
        a,b=program(nex,es),program(nex,en)
        assert packed(a)==packed(b)
        r,s,cue=compile_job(nex,a)
        assert len(r)==len(s)==cue['frames']+1 and cue['accent']==int(np.argmax(s[:,2]))
        assert all(0<=e[0]<len(r)-1 for e in cue['notes'])
    job=program(nex,CASES[0][0])
    other=program(nex,'Sol train pluck rain')
    assert picture_id(job,src)==picture_id(other,src)
    for line in ('Sol train piano wind','Sol train piano rain short','Sol train piano rain left'):
        assert picture_id(job,src)!=picture_id(program(nex,line),src)
    for text in ('','Sol','Sol train piano','Sol train piano rain unknown','Sol train piano rain | ',
                 'Sol train rain piano','Sol\ntrain piano rain','Sol puerto piano lluvia'):
        reject(program,nex,text)
    for key,value in [('side',0),('wind',2),('turn',True),('turn',float('nan')),('actor','another')]:
        bad=copy.deepcopy(job)
        bad['picture'][key]=value
        reject(compile_job,nex,bad)
    for key,value in [('voice',3),('notes',[[281,69,1,.4,0,1]]),('seed',0),('rain',None)]:
        bad=copy.deepcopy(job)
        bad['sound'][key]=value
        reject(compile_job,nex,bad)
    a=shower(nex,8,-.41)
    assert np.array_equal(a,shower(nex,8,-.41))
    assert np.all(a[:,:,3]>0) and np.all(a[:,:,2]<0)
    assert np.allclose((a[1:,:,1]-a[:-1,:,1])%600,a[:-1,:,3]*4,atol=.0001,rtol=0)
    rig=manifest(NEURAL/'portraits/sol-rig.json')
    head,mat=rigged_head(rig,matte(nex,job['picture']['scene']))
    for yaw in (-20,-14,0,19,20):
        uv,_,step=head.project(yaw)
        assert step>.12 and np.all(np.diff(uv[...,0],axis=1)>0)
        assert np.array_equal(uv[:,:20,0],head.x[:,:20])
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        out=root/'output'
        command=[sys.executable,'-B',str(STAGE/'film.py'),'--nex',str(nex),'--out',str(out)]
        expanded=root/'expanded.json'
        plan=json.loads(subprocess.check_output(command+[CASES[0][0],'--expand',str(expanded)]))
        assert plan['unet_steps']==78 and plan['frames']==280 and plan['audio_samples']==672000
        assert json.loads(subprocess.check_output(command+['--job',str(expanded)]))==plan
        assert manifest(expanded)==job and not out.exists()
        for flags in (['--render'],['--mode','sound','--mp4'],['--tick','10'],['--expand',str(expanded)]):
            r=subprocess.run(command+[CASES[0][0],*flags],capture_output=True)
            assert r.returncode and b'error:' in r.stderr and not out.exists()
        (root/'result.json').write_text(json.dumps(dict(version='nex-soundstage/1',mode='film',
             picture_id='abc',images=[dict(tick=0,sha256='a'*64)])))
        (root/'frame_000.png').write_bytes(b'changed')
        reject(reuse,root,'abc',1)
        reject(reuse,root,'different',1)
    print('PASS equivalent directions, exact export, clock, rain, turns, cache refusal and no implicit render')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--tokens',action='store_true')
    args=p.parse_args()
    test(args.nex.resolve())
    if args.tokens:
        print(json.dumps(tokens(args.nex.resolve()),ensure_ascii=False))
