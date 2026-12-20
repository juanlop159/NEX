"""Print a paired A/B dialogue with independent H.264 shots and unchanged AAC."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile

from continuity import vector
from ocular import packets
from print_audio import FFMPEG,FRAMES,digest,media,require

SCRIPT=Path(__file__).with_suffix('.nex').resolve()


def plan(exe,tmp,rows,mode='run'):
    (tmp/'frames.json').write_text(json.dumps(rows,separators=(',',':'),allow_nan=False))
    raw=subprocess.check_output([exe.resolve(),mode,SCRIPT],cwd=tmp,timeout=30,
                                env=dict(os.environ,NEX_NO_UPDATE='1'))
    result=[list(vector(line,4)) for line in raw.splitlines()]
    expected=[]
    for role,group in itertools.groupby(rows,key=lambda r:r[1]):
        group=list(group)
        expected.append([group[0][0],group[-1][0]+1,role,sum(r[2] for r in group)])
    require(result==expected,'shot schedule mismatch')
    return expected


def read(turn):
    path=turn/'result.json'
    receipt=digest(path)
    doc=json.loads(path.read_bytes())
    require(len(doc['frames'])==FRAMES and doc['identity']['continuity']['version']=='nex-eyes/1',
            'expected a completed eye revision')
    require(digest(turn/'film.mp4')==doc['exports']['film.mp4'],'changed movie')
    for k,f in enumerate(doc['frames']):
        require(f['tick']==k and f['role'] in (0,1),'invalid frame')
        require(digest(turn/f'frame_{k:03d}.png')==f['sha256'],'changed frame')
    require(digest(path)==receipt,'changed receipt')
    return receipt,doc


def pixels(path,count):
    # Hash decoded Y, U and V. A reused file alone is not evidence that
    # decoder references were reset at both sides of an edit.
    raw=subprocess.check_output([*FFMPEG,*media(path,'mov'),'-map','0:v:0',
        '-fps_mode','passthrough','-threads','1','-pix_fmt','+yuv420p',
        '-f','framehash','-hash','sha256','pipe:1'],timeout=60)
    entries=[line.split(',') for line in raw.decode().splitlines() if not line.startswith('#')]
    require(len(entries)==count and all(int(r[4])==704*396*3//2 for r in entries),'frame count or size')
    hashes=[r[5].strip() for r in entries]
    require(all(len(s)==64 for s in hashes),'missing frame hashes')
    return hashes


def encode(turn,frames,start,stop,file):
    # Supply exactly one shot. Neither look-ahead nor rate control may
    # inspect an adjacent shot. Keep the settings of the normal preview.
    def source(k):
        data=(turn/f'frame_{k:03d}.png').read_bytes()
        require(hashlib.sha256(data).hexdigest()==frames[k]['sha256'],'input changed')
        return data
    subprocess.run([*FFMPEG,'-f','image2pipe','-framerate','20','-c:v','png','-i','pipe:0',
        '-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','14','-preset','medium','-threads','3',
        file],input=b''.join(source(k) for k in range(start,stop)),check=True,timeout=120)


def compare(exe,old,new,out):
    roots=[old,new]
    saved=[read(turn) for turn in roots]
    a,b=[doc for _,doc in saved]
    x,y=[doc['identity']['continuity'] for doc in (a,b)]
    require(a['identity']==dict(b['identity'],continuity=x) and
            all(x[k]==y[k] for k in ('parent','control','input','frames')),'unrelated revisions')
    audio=packets(old/'film.mp4')
    require(audio==packets(new/'film.mp4'),'different audio')
    rows=[]
    for k,(p,q) in enumerate(zip(a['frames'],b['frames'])):
        require(p['role']==q['role'],'different edit')
        rows.append([k,p['role'],int(p['sha256']!=q['sha256'])])
    require(not os.path.lexists(out) and out.parent.is_dir(),'choose a new directory')
    for root in roots:
        require(not out.resolve().is_relative_to(root.resolve()),'output inside a source')
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        tmp=Path(td)
        cuts=plan(exe,tmp,rows)
        require([(s,t,r) for s,t,r,_ in cuts]==[(0,82,0),(82,146,1),(146,211,0),(211,280,1)],
                'unsupported dialogue')
        assembly=[[],[]]
        hashes=[[],[]]
        for start,stop,_,changes in cuts:
            for side,root in enumerate(roots):
                if not side or changes:
                    path=tmp/f'shot-{start}-{side}.mp4'
                    encode(root,saved[side][1]['frames'],start,stop,path)
                    decoded=pixels(path,stop-start)
                assembly[side].append(path.name)
                hashes[side].extend(decoded)
        stage=tmp/'paired'
        stage.mkdir()
        outputs={}
        for side,label in enumerate(('before','after')):
            playlist=tmp/'concat.txt'
            playlist.write_text(''.join(f'file {name}\n' for name in assembly[side]))
            film=stage/(label+'.mp4')
            subprocess.run([*FFMPEG,'-protocol_whitelist','file','-f','concat','-safe','1',
                '-i',playlist,*media(roots[side]/'film.mp4','mov'),'-map','0:v:0','-map','1:a:0',
                '-c','copy','-movflags','+faststart',film],check=True,timeout=60)
            require(packets(film)==audio,'audio packet or clock mismatch')
            require(pixels(film,FRAMES)==hashes[side],'decoded image changed across cuts')
            require(read(roots[side])[0]==saved[side][0],'source changed')
            outputs[label]=dict(sha256=digest(film),frames=hashes[side],source=saved[side][0])
        reused=[k for s,t,_,n in cuts if not n for k in range(s,t)]
        require(all(hashes[0][k]==hashes[1][k] for k in reused),'changed reused frame')
        data=dict(version='nex-shots/1',program=digest(SCRIPT),nex=digest(exe),cuts=cuts,
                  outputs=outputs,reused=len(reused),aac=len(audio['packets']))
        (stage/'receipt.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
        require(not os.path.lexists(out),'output exists')
        stage.rename(out)
    return dict(shots=len(cuts),reused=len(reused),aac=data['aac'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','before','after'):
        p.add_argument(name,type=Path)
    p.add_argument('-o',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(compare(args.nex,args.before,args.after,args.o),separators=(',',':')))
