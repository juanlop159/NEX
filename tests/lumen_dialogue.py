"""Compare the joint Iria/Eli take to two separately directed films at every cut."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np

from lumen_eyes import ROOT, audio, clock, control, digest, m
from lumen_moment import audit
from lumen_rgb import raw, receipt
from chart import paths


def compare(exe,scene,cast,duo,first,second,checkpoint):
    ctrl=scene/'scene/control'
    source=receipt(scene/'turn')
    base,specs,rows,_=control(exe,ctrl)
    copies=[duo,first,second]
    merged,a,b=docs=[receipt(folder/'turn') for folder in copies]
    dual,x,y=[d['identity']['continuity'] for d in docs]
    for doc,proof in zip(docs,(dual,x,y)):
        assert doc['identity']==dict(source['identity'],continuity=proof)
        assert proof['parent']==digest(scene/'turn/result.json') and proof['control']==digest(ctrl/'result.json')
        assert proof['driver']==digest(ROOT/'ojos') and proof['nex']==digest(exe)
        assert proof['input']=='decoded-h264' and proof['wet'] and proof['pestanas']
        assert proof['frames']==dual['frames']
        assert sum(r['count'] for r in doc['runs'])==280 and all(r['unet']==0 for r in doc['runs'])
    assert source['identity']['take']['job']['pair']==['iria','eli']
    for i,actor in enumerate(('iria','eli')):
        plate=paths(cast,specs[i][0])[0]/'plate.json'
        spec=m.manifest(plate)
        role=dual if i==0 else dual['response']
        assert role['performer']==dict(actor=actor,role=i,subject=spec['info']['fit']['subject'],plate=digest(plate))
        score=[[211,231,1,65]] if i else [[47,67,1,100],[146,166,1,65]]
        assert role['fixation']==(x,y)[i]['fixation'] and role['fixation']['score']==score
    assert y['performer']==dual['response']['performer']
    assert dual['performer']['subject']!=dual['response']['performer']['subject']
    assert merged['lens']==a['lens'] and merged['response_lens']==b['lens']
    assert merged['lens']['views']!=merged['response_lens']['views']
    assert all(int(rows[k,0])==i for i,key in enumerate(('lens','response_lens')) for k in merged[key]['views'])
    if checkpoint:
        pause=m.manifest(checkpoint)
        assert pause['identity']==merged['identity']
        assert pause['frames']==merged['frames'][:127] and pause['runs']==merged['runs'][:1]
        assert [(r['first'],r['count']) for r in merged['runs']]==[(0,127),(127,153)]
    counts=[0,0]
    for k,row in enumerate(rows):
        i=int(row[0])
        item=merged['frames'][k]
        assert item==docs[1+i]['frames'][k]
        assert item['role']==i and item['yaw']==row[1]
        assert item['eyes']['changed']>0
        untouched=docs[2-i]['frames'][k]
        assert untouched['eyes']['changed']==0
        assert untouched['sha256']==item['eyes']['input']
        target=raw(duo/'turn',merged,k)
        assert np.array_equal(target,raw(copies[1+i]/'turn',docs[1+i],k))
        counts[i]+=1
    assert counts==[147,133]
    stems=base['audio']['stems']
    assert merged['audio']['stems']==stems==source['audio']['stems']
    for name,sha in stems.items():
        assert digest(duo/'kit'/(name+'.wav'))==sha
    film=duo/'kit/film.mp4'
    assert digest(film)==merged['exports']['film.mp4']
    assert audio(film)==audio(scene/'kit/film.mp4')
    clock(film,True)
    print(json.dumps(dict(role_frames=counts,rgb=280,pause=127 if checkpoint else None,
                          stems=len(stems),aac=True,pcm=True,unet=0)))


def directed(exe,scene,base,second,reused,previews):
    neutral,shot,saved=[receipt(p/'turn') for p in (base,second,reused)]
    assert shot['frames']==saved['frames']
    assert shot['lens']==saved['lens']
    assert saved['identity']['continuity']['reuse']==digest(base/'turn/result.json')
    assert digest(second/'kit/film.mp4')==digest(reused/'kit/film.mp4')
    used=sum(r.get('reused',0) for r in saved['runs'])
    changed=[k for k in range(280) if shot['frames'][k]!=neutral['frames'][k]]
    assert used==266 and changed==[*range(212,225),230]
    for label,job in (('escena',base),('gesto',second)):
        audit(exe,previews/'221'/label,job/'turn',scene/'scene/control','221',21)
    print(json.dumps(dict(reused=used,changed=changed,identical_to_direct=280)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','scene','cast','duo','first','second'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--return-shot',type=Path,nargs=3,metavar=('BASE','REUSED','PREVIEWS'))
    parser.add_argument('--previews',type=Path,nargs=2,metavar=('IRIA','ELI'))
    args=parser.parse_args()
    exe=args.nex.resolve()
    compare(exe,args.scene,args.cast,args.duo,args.first,args.second,args.checkpoint)
    if args.return_shot:
        base,saved,views=args.return_shot
        directed(exe,args.scene,base,args.second,saved,views)
    if args.previews:
        merged=receipt(args.duo/'turn')
        for folder,job,centers in zip(args.previews,(args.first,args.second),((19,70,170),(126,226,270))):
            for center in centers:
                view=folder/str(center)/'pestanas'
                audit(exe,view,job/'turn',args.scene/'scene/control',str(center),20)
                doc=m.manifest(view/'receipt.json')
                for k in range(doc['first'],doc['stop']):
                    pixels=raw(args.duo/'turn',merged,k)
                    assert hashlib.sha256(pixels.tobytes()).hexdigest()==doc['rgb'][str(k)],k
        print(json.dumps(dict(previews=6,rgb=120,stereo=True)))
