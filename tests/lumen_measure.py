"""Pair a Lumen output with the same source PNGs and a control encoded on the same host."""
import argparse
import json
from pathlib import Path
from beacon_measure import ROOT,evaluate,read_targets,obs,patch,SHOT,TURNS,m,digest


def bank(name,reference):
    refs=read_targets(ROOT/'tools/beacon/study')
    if name=='nai':
        refs.pop('ines')
    if name=='ciro':
        face,=json.loads((reference/'ciro.jsonl').read_text())['faces']
        refs[name]=patch(reference/'ciro.png',face)
    return refs


def verify(source,matched,final,picks,pause):
    base,enc,last,stills=[m.manifest(f/'result.json') for f in (source,matched,final,picks)]
    paused=m.manifest(pause)
    new=last['identity']
    proof=new['lumen']
    assert base['identity']==dict({k:v for k,v in new.items() if k!='lumen'},nex=proof['base'])
    assert enc==dict(base,exports=enc['exports'])
    assert proof['source']==digest(source/'result.json')
    assert base['audio']['stems']==last['audio']['stems'] and len(base['audio']['stems'])==4
    assert paused['identity']==new and paused['frames']==last['frames'][:43] and paused['runs']==last['runs'][:1]
    assert [(r['first'],r['count'],r['unet']) for r in last['runs']]==[(0,43,0),(43,237,0)]
    assert all(x['count']>0 and not x['unet'] for x in stills['runs'])
    ticks=stills['identity']['ticks']
    assert len(set(ticks))==4 and stills['identity']==dict(new,ticks=ticks)
    assert stills['frames']==[last['frames'][i] for i in ticks]
    assert len(last['frames'])==len(base['frames'])==280
    index=new['take']['job']['pair'].index(proof['actor'])
    changed=0
    for k,(a,b) in enumerate(zip(base['frames'],last['frames'])):
        assert a['tick']==b['tick']==k and b['role']==a['role']
        path=f'frame_{k:03d}.png'
        assert digest(source/path)==a['sha256']==digest(matched/path)
        assert digest(final/path)==b['sha256']
        if k in ticks:
            assert digest(picks/path)==b['sha256']
        if a['role']==index:
            assert a['sha256']!=b['sha256'] and 0<b['changed_px']<=704*396-b['protected_px']<704*396
            changed+=1
        else:
            assert a==b
    for folder,doc in [(source,base),(matched,enc),(final,last)]:
        for stem,sha in doc['audio']['stems'].items():
            assert digest(folder/(stem+'.wav'))==sha
        for name,sha in doc['exports'].items():
            assert digest(folder/name)==sha
    return changed


def compare(src,matched,final,refs):
    identity=m.manifest(final/'result.json')['identity']
    actor=identity['lumen']['actor']
    pair=identity['take']['job']['pair']
    assert actor==pair[0] and set(pair)<=set(refs)
    data={}
    for label,folder,video in [('control',src,matched),('lumen',final,final)]:
        for file in (folder/'obs.jsonl',video/'decoded.jsonl'):
            assert sorted(obs(file))==list(range(280))
        data[label]=dict(png=evaluate(folder,refs,pair),mp4=evaluate(video,refs,pair,True))
    return data


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','matched','final','picks','pause','reference']:
        p.add_argument(k,type=Path)
    args=p.parse_args()
    changed=verify(args.source,args.matched,args.final,args.picks,args.pause)
    actor=m.manifest(args.final/'result.json')['identity']['lumen']['actor']
    data=compare(args.source,args.matched,args.final,bank(actor,args.reference))
    print(json.dumps(dict(changed=changed,preserved=280-changed,**data),indent=2,allow_nan=False))
