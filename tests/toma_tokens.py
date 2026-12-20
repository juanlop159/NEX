"""Execute both full paths on one warm cast. Charge the commands and their replies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def proof(root,master,warm=True):
    def read(path):
        return json.loads(path.read_bytes())
    kit=root/'kit'
    delivery=read(kit/'manifest.json')
    assert delivery['receipt']==sha(root/'turn/result.json')
    # print.mkv is created after the signed-off delivery. Validate it
    # independently without changing the original nine/ten-file contract.
    extra=kit/'print.mkv'
    if os.path.lexists(extra):
        sys.path.insert(0,str(ROOT/'tools/lumen'))
        from print_audio import verify
        verified=verify(kit,extra)
        assert verified['frames']==280 and verified['samples']==672000
    assert all(p.is_file() and not p.is_symlink() for p in kit.iterdir())
    files={p.name:sha(p) for p in kit.iterdir() if p.name not in ('manifest.json','print.mkv')}
    assert len(files)==9+int(master) and files==delivery['sha256']
    counts=[]
    for folder in (root/'scene/control',root/'scene/final',root/'turn'):
        data=read(folder/'result.json')
        assert len(data['frames'])==280 and sum(r['count'] for r in data['runs'])==280
        if warm:
            assert all(r['unet']==0 for r in data['runs'])
        frame_sha=hashlib.sha256()
        for k,f in enumerate(data['frames']):
            assert f['tick']==k and f['sha256']==sha(folder/f'frame_{k:03d}.png')
            frame_sha.update(bytes.fromhex(f['sha256']))
        for name in ('film.mp4','film.avi'):
            assert data['exports'][name]==sha(folder/name)
        assert data['audio']['stems']=={p:files[p+'.wav'] for p in ('accent','air','music','resonance')}
        for p in data['audio']['stems']:
            assert sha(folder/(p+'.wav'))==files[p+'.wav']
        counts.append(frame_sha.hexdigest())
    return dict(media=files,frame_sets=counts,photos=delivery['photos'],nex=delivery['render_nex'])


def compare(a):
    import tiktoken
    codec=tiktoken.get_encoding('o200k_base')
    # Give both callers the same short environment aliases. Never interpolate
    # raw actor text, supplied paths or identifiers into a shell command.
    env=dict(os.environ,NEX_NO_UPDATE='1',C=str(a.cache.resolve()))
    tools=''
    if a.nex:
        env['N']=str(a.nex.resolve())
        tools=' --nex "$N"'
    weights=''
    if a.weights:
        env['W']=str(a.weights.resolve())
        weights=' --weights "$W"'
    cast=' --cache "$C"'+tools
    line=shlex.quote(a.line)
    if a.new is not None:
        line+=' --new '+shlex.quote(a.new)
    if a.seed is not None:
        line+=' --seed '+str(a.seed)
    master=' --master' if a.master else ''
    render=weights+' --'+a.backend+' 0 -o '
    a.out.mkdir()
    results={}
    for key in ('stages','toma'):
        cwd=a.out/key
        cwd.mkdir()
        for name in ('lumen','noche','entrega','toma'):
            (cwd/name).symlink_to(ROOT/name)
        plan=('./lumen ' if key=='stages' else './toma ')+line+cast
        commands=[plan,plan+render+'set'+master]
        if key=='stages':
            # Short single-letter jobs keep the manual baseline competitive.
            commands=[plan,plan+render+'s','./noche s'+cast+' -o t',
                      './entrega t'+tools+' -o k'+master]
        messages=[]
        start=time.monotonic()
        for i,cmd in enumerate(commands):
            r=subprocess.run(['bash','--noprofile','--norc','-c',cmd],cwd=cwd,env=env,
                             capture_output=True,text=True,timeout=3600)
            assert r.returncode==0,(cmd,r.stderr)
            # The warm renderer reports rejected cast candidates on stderr.
            # Bill that output as a separate text stream on both routes.
            diagnostics=r.stderr.rstrip('\n')
            reply=r.stdout.rstrip('\n')
            d=json.loads(reply)
            if i==0:
                assert d['max_unet']==0 and d['frames']==280,'warm cast required'
            else:
                assert d['unet']==0
            if i==len(commands)-1:
                assert d['files']==9+int(a.master)
            messages.append(dict(command=cmd,reply=reply,
                diagnostics=diagnostics,input=len(codec.encode_ordinary(cmd)),
                output=len(codec.encode_ordinary(reply)),stderr=len(codec.encode_ordinary(diagnostics))))
        if key=='stages':
            root=cwd/'set'
            root.mkdir()
            for src,dst in [('s','scene'),('t','turn'),('k','kit')]:
                (cwd/src).rename(root/dst)
        result=proof(cwd/'set',a.master)
        if key=='stages':
            expected=result
        assert result==expected,'different frames or delivered media'
        def total(seq):
            return sum(x['input']+x['output']+x['stderr'] for x in seq)
        results[key]=dict(messages=messages,with_plan=total(messages),render=total(messages[1:]),
                          seconds=time.monotonic()-start)
    assert results['stages']['messages'][0]['reply']==results['toma']['messages'][0]['reply']
    return dict(encoding=codec.name,backend=a.backend,comparison='two warm renders, 0 U-Net',
                results=results,**expected)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('line')
    p.add_argument('--new')
    p.add_argument('--seed',type=int)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--nex',type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--master',action='store_true')
    p.add_argument('-o','--out',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    for key in ('cpu','metal','cuda'):
        group.add_argument('--'+key,type=int,choices=[0])
    a=p.parse_args()
    a.backend=next(k for k in ('cpu','metal','cuda') if getattr(a,k) is not None)
    if (a.out.exists() or not a.cache.is_dir() or
            any(f and f.is_symlink() for f in (a.out,a.cache,a.weights,a.nex)) or
            any(f and f.resolve() in a.out.resolve().parents for f in (a.cache,a.weights))):
        p.error('separate warm inputs and new output required')
    print(json.dumps(compare(a),indent=2))
