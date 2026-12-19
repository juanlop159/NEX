"""Duet language, timing, geometry, continuity, edit scope and published evidence."""
import argparse
import json
import tempfile
from pathlib import Path
import sys

import numpy as np

from duet_measure import FILMS, SAMPLES, measure, picture, media, split
from duet_cold import probe, verify_sample
from duet_tokens import cases, BATCH
import scene as s
from takes import compile_list
from plate import m, w, digest, content, HERE, sources, place, insert


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('unexpected acceptance')


def sample_contract():
    # Unit fixture for the witness verifier only. The real CPU job must
    # separately generate the actors, PNGs and 39 + 121 film from scratch.
    ticks=[0,38,39,159]
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td)
        frames=[dict(tick=k) for k in range(160)]
        for k in ticks:
            f=folder/f'frame_{k:03d}.png'
            f.write_bytes(bytes([k]))
            frames[k]['sha256']=digest(f)
        film=dict(identity=dict(inputs='set',preview=None,mp4=True),frames=frames,
                  runs=[dict(unet=0,copied=[]) for _ in range(2)])
        run=dict(count=4,first=0,unet=6,copied=[])
        sample=dict(identity=dict(film['identity'],preview=ticks,mp4=False),
                    runs=[run],frames=[frames[k] for k in ticks])
        path=folder/'result.json'
        path.write_text(json.dumps(sample))
        assert verify_sample(folder,film)==6
        for patch in ({'unet':0},{'copied':[0]},{'count':3},{'first':1}):
            path.write_text(json.dumps(dict(sample,runs=[dict(run,**patch)])))
            reject(verify_sample,folder,film)
        path.write_text(json.dumps(sample))
        reject(verify_sample,folder,dict(film,identity=dict(film['identity'],inputs='other')))
        for r in film['runs']:
            r['unet']=1
            reject(verify_sample,folder,film)
            r['unet']=0
        for k in ticks:
            f=folder/f'frame_{k:03d}.png'
            f.write_bytes(b'changed')
            reject(verify_sample,folder,film)
            f.write_bytes(bytes([k]))
    print('PASS four witnesses, sample provenance, resumed sampling and byte drift refusals')


def contracts(nex):
    job=s.parse(nex,'Nai Eli taxi')
    assert job==s.parse(nex,'Nai y Eli se miran en el taxi.')==s.parse(nex,'Nai and Eli exchange glances in a taxi')
    for line in ('Nai Nai jazz','Eli Nai woods','Nai Luz taxi smile duda','Eli Nai taxi piano pad',
                 'Luz Max taxi','Nai Eli jazz with','Nai Eli taxi\n','Nai Eli jazz /'):
        reject(s.parse,nex,line)
    for change in [dict(angle=float('nan')),dict(pair=['nai','nai']),dict(spacing=160),
                   dict(variant=True),dict(gain=2),dict(hit=31),dict(wait=22),dict(voice=99),
                   dict(blinks=[[23,24],[]]),dict(blinks=[[156],[]]),dict(extra=0)]:
        reject(s.score,nex,dict(job,**change))
    for line in [BATCH+' /',BATCH+'/ UNKNOWN','Nai Eli taxi'+8*' / duda','Nai Eli taxi // sonrisa']:
        reject(compile_list,nex,line)
    a,b,c=compile_list(nex,BATCH)
    assert a['set']==b['set']!=c['set'] and a['sound']==b['sound']!=c['sound']
    assert a['job']==job and b['job']==dict(job,doubt=1)
    assert c['job']==s.parse(nex,'Luz y Nai se miran en el club de jazz con cuerdas')
    assert s.same_ticks(a['controls'],b['controls'])==list(range(83))
    cam,left,right=a['controls']
    assert np.array_equal(left,b['controls'][1]) and np.array_equal(cam,b['controls'][0])
    assert cam[:,2].argmax()<cam[:,3].argmin() and cam[:,0].min()<-1<0<1<cam[:,0].max()
    for i,row in enumerate((left,right)):
        first=lambda j,limit:int(np.flatnonzero(abs(row[:,j])>limit)[0])
        assert first(0,2)<first(7,2)
        assert np.flatnonzero(row[:,8]==1).tolist()==job['blinks'][i]
        assert (1-2*i)*row[106,7]>14 and row[106,5]>.9 and row[106,6]>.9
    assert first(0,2)-int(np.flatnonzero(abs(left[:,0])>2)[0])==job['wait']
    _,_,cue=s.score(nex,job)
    assert cue['accent']==36 and cue['frames']==160 and cue['fps']==20
    assert [n[0] for n in cue['notes'][-4:]]==[40,46,57,63]
    mask=np.ones((64,64,1),'f')
    assert insert(mask,[-7,2]).sum()==57*62 and insert(mask,[38,-4]).sum()==58*60
    reject(insert,mask,[-64,0])
    print('PASS direction, two gaze leads, late answer, cue, placement, range and malformed input')


def evidence(nex,root,decode):
    names={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        sha,name=line.split('  ',1)
        assert name not in names and not Path(name).is_absolute() and '..' not in Path(name).parts
        p=root/name
        assert not p.is_symlink() and digest(p)==sha
        names[name]=sha
    assert set(names)=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
                        and p.name not in ('SHA256SUMS','.DS_Store')}
    plates={}
    for name in ('taxi','free','jazz'):
        doc=m.manifest(root/name/'plate.json')
        assert doc['png']==digest(root/name/'plate.png') and doc['source']==sources()
        assert doc['unet']==20 and doc['free']==(name=='free')
        assert len(doc['people'])==(0 if doc['free'] else 2)
        if doc['people']:
            centers,band=place(nex,[p['info']['fit']['rig'] for p in doc['people']],doc['spec']['spacing'])
            assert centers==[p['offset'] for p in doc['people']]
            assert band[47]==band[48]==0 and all(p['locked']>0 for p in doc['people'])
        plates[name]=doc
    assert plates['taxi']['noise']==plates['free']['noise'] and plates['free']['spec']==plates['taxi']['spec']
    assert plates['free']['png']!=plates['taxi']['png']
    for field in ('actor','pose','fit'):
        assert plates['taxi']['people'][0]['info'][field]==plates['jazz']['people'][1]['info'][field]
    diff=m.manifest(root/'diffs.json')
    samples=m.manifest(root/'measures.json')
    actual=measure(root)
    def equal(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:
                equal(x[k],y[k])
        elif isinstance(x,list):
            assert len(x)==len(y)
            for u,v in zip(x,y):
                equal(u,v)
        elif isinstance(x,float):
            assert abs(x-y)<1e-6
        else:
            assert x==y
    equal(actual,samples)
    assert all(p['eye']>0 and p['cheek']>0 and max(p['height'])<0 for p in actual['acting']['106'])
    movies=[]
    decoded=[]
    for i,name in enumerate(FILMS):
        doc=m.manifest(root/name/'result.json')
        movies.append(doc)
        ident=doc['identity']
        spec,_,cue=s.score(nex,ident['job'])
        setdoc=plates[spec['room']]
        assert ident['inputs']==content(setdoc) and spec==setdoc['spec'] and ident['sources']==s.sources()
        assert ident['nex']==setdoc['nex'] and ident['backend']==setdoc['backend']
        assert [r['tick'] for r in doc['frames']]==list(range(160))
        assert all(f['minimum']>.12 and 0<=f['residual']<.06 for f in doc['frames'])
        assert content(cue)==content(m.manifest(root/name/'cue.json'))
        assert doc['audio']['stems']==m.manifest(root/'sound'/name/'audio.json')['stems']
        assert len(doc['audio']['stems'])==4 and doc['audio']['accent_sample']==86400
        assert len(diff['mp4'][i]['frames'])==160
        batch=m.manifest(root/'batch'/name/'result.json')
        assert doc['exports']==batch['exports'] and doc['frames']==batch['frames']
        assert doc['audio']['stems']==batch['audio']['stems']
        video=root/name/'film.mp4'
        assert digest(video)==doc['exports']['film.mp4']
        if decode:
            probe(video)
            decoded.append(media(video))
        photos=m.manifest(root/'photos'/name/'result.json')
        assert [p['tick'] for p in photos['frames']]==list(SAMPLES)
        for r in photos['frames']:
            k=r['tick']
            assert doc['frames'][k]['sha256']==r['sha256']==digest(picture(root/name,k))
        for ext in ('obs','decoded'):
            row=actual[name+'_'+ext]
            assert len(row['missing'])<=.05*160
            for actor,stats in enumerate(row['people']):
                assert len(stats['blinks'])==3 and all(max(pair)<1 for pair in stats['blinks'].values())
                for tick in (106,120):
                    assert stats['poses'][str(tick)]['change'][0]*(1-2*actor)>0
                if ext=='obs':
                    for pose in stats['poses'].values():
                        assert pose['texture'][actor]>pose['texture'][1-actor]
    first,alt,club=movies
    pause=m.manifest(root/'pause.json')
    assert pause['frames']==first['frames'][:39] and first['runs'][1]['first']==39
    assert first['identity']==pause['identity'] and first['runs'][1]['unet']==0
    assert alt['runs'][0]['copied']==list(range(83))
    assert first['audio']['stems']==alt['audio']['stems']!=club['audio']['stems']
    for rec in m.manifest(root/'seeks/result.json')['frames']:
        assert rec['sha256']==first['frames'][rec['tick']]['sha256']
    for k,(j,l,r,ml,mr) in enumerate(diff['edits']):
        assert j==k and ml<=1 and (r==0)==(k<83)
        assert (first['frames'][k]['sha256']==alt['frames'][k]['sha256'])==(k<83)
        if k in SAMPLES:
            a,b=split(picture(root/'smile',k),picture(root/'doubt',k))
            assert (l,r,ml,mr)==(a.sum(),b.sum(),a.max(),b.max())
    assert len(diff['edits'])==160 and sum(e[1] for e in diff['edits'])==47
    assert sum(r[1] for r in diff['cpu'])==sum(r[2] for r in diff['cpu'])==1628
    assert len(diff['cpu'])==160 and max(r[3] for r in diff['cpu'])==1
    linux=m.manifest(root/'linux/smile/cpu.json')
    assert len(linux['frames'])==160 and linux['audio']['stems']==first['audio']['stems']
    for records in [diff['mp4']]+([decoded] if decode else []):
        a,b,c=records
        assert a['pcm']==b['pcm']!=c['pcm'] and sum(x==y for x,y in zip(a['frames'],b['frames']))==53
    assert cases(nex,root)==m.manifest(root/'tokens.json')['text']
    print('PASS',len(names),'files, two actors, 480 frames, blinks, texture, holdouts, Linux receipt, sound and edit')
    if decode:
        print('PASS decoded video streams, edit scope and PCM')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--study',action='store_true')
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    if not __debug__:
        raise SystemExit('enable assertions')
    sample_contract()
    contracts(a.nex)
    if a.probe or a.study:
        evidence(a.nex,HERE/'study',a.probe)
