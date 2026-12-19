"""Recompile scene controls, audit receipts and remeasure both MP4s with archived landmarks."""
from pathlib import Path
import argparse
import json
import itertools
import os
import subprocess
import tempfile

from prism_check import ROOT,beacon,sources,content,digest,m,takes
from beacon_measure import evaluate,read_targets,obs,SHOT,TURNS,summary

STUDY=ROOT/'tools/prism/study'


def video(path):
    streams=json.loads(subprocess.check_output([
        'ffprobe','-v','error','-show_streams','-of','json',path]))['streams']
    v,a=streams
    assert [v[s] for s in ('codec_name','width','height','r_frame_rate','nb_frames')]==[
        'h264',704,396,'20/1','280']
    assert float(v['duration'])==14
    assert (a['codec_name'],a['sample_rate'],a['channels'])==('aac','48000',2)


def review(nex,folder,report,expected):
    # Locate the first longest run of lost matches without trusting the NEX totals.
    for fmt in ('png','mp4'):
        before,after=[report[k][fmt]['frames'] for k in ('control','prism')]
        def hit(row):
            return row['chosen']==row['target']
        lost=[t for t in sorted(set(SHOT+list(TURNS))) if hit(before[str(t)]) and not hit(after[str(t)])]
        runs=[list(g) for _,g in itertools.groupby(enumerate(t for t in lost if t in SHOT),lambda x:x[1]-x[0])]
        worst=max(runs,key=len,default=[])
        delta=sum(int(hit(after[str(t)]))-int(hit(before[str(t)])) for t in SHOT)
        missing=sum(before[t]['chosen'] is None or after[t]['chosen'] is None for t in before)
        assert expected[fmt]==dict(start=worst[0][1] if worst else -1,length=len(worst),
                                  lost_turns=len(set(TURNS)&set(lost)),delta=delta,missing=missing)
    program=STUDY.parent/'review.nex'
    assert json.loads(subprocess.check_output([nex,'run',program],cwd=folder,timeout=20))==expected
    with tempfile.TemporaryDirectory() as scratch:
        altered=json.loads(json.dumps(report))
        altered['prism']['mp4']['shot']['hits']+=1
        (Path(scratch)/'measure.json').write_text(json.dumps(altered))
        fail=subprocess.run([nex,'run',program],cwd=scratch,capture_output=True,timeout=20)
        assert fail.returncode and b'assert' in (fail.stderr+fail.stdout).lower()


def check_movie(nex,folder,info):
    actor=folder.name
    read=lambda name:m.manifest(folder/(name+'.json'))
    doc,picks,paused,control,report=map(read,('result','picks','paused','control','measure'))
    review(nex,folder,report,info['review'])
    identity=doc['identity']
    pair=identity['take']['job']['pair']
    prism=identity['prism']
    assert pair[0]==prism['actor']==actor
    assert identity['sources']==beacon.sources() and prism['sources']==sources()
    proof=prism['correction']
    x,y,z=proof['fit']['displacement']
    assert 0<=min(x,y,z) and max(x,y)<=.065 and z<=.09
    for key,name,cost in [('material','surface',12),('eyelid','closed',18)]:
        neural=read(name)
        assert digest(folder/(name+'.json'))==proof[key] and neural['unet']==cost
        assert digest(folder/(name+'.png'))==neural['png']
        assert neural['identity']['nex']==identity['nex']
        assert neural['identity']['backend']==identity['backend']
    _,rows,cue=beacon.compile_take(nex,identity['take'])
    assert content(rows.tolist())==identity['rows'] and content(cue)==identity['audio']
    assert paused['identity']==identity and paused['frames']==doc['frames'][:43]
    assert paused['runs']==doc['runs'][:1]
    assert [(x['first'],x['count'],x['unet']) for x in doc['runs']]==[(0,43,0),(43,237,0)]
    assert identity['ticks']==list(range(280)) and len(doc['frames'])==len(control['frames'])==280
    ticks=takes.select(nex,rows,prism['theme'])
    assert len(ticks)==4 and picks['identity']==dict(identity,ticks=ticks)
    assert picks['frames']==[doc['frames'][i] for i in ticks]
    assert control['stems']==doc['audio']['stems'] and len(control['stems'])==4
    count=0
    for k,f in enumerate(doc['frames']):
        assert f['tick']==k and f['role']==rows[k,0]
        assert (control['frames'][k]==f['sha256'])==bool(f['role'])
        if not f['role']:
            count+=1
            assert 0<f['changed_px']<=704*396-f['protected_px']<704*396
        if k in (158,170):
            assert digest(folder/f'frame_{k:03d}.png')==f['sha256']
    assert count==report['changed']==147 and report['preserved']==133
    refs=read_targets(ROOT/'tools/beacon/study')
    if actor=='nai':
        refs.pop('ines')
    for source in ['obs','decoded','before']:
        assert sorted(obs(folder/(source+'.jsonl')))==list(range(280))
    for key,name,landmarks,sha in [
            ('control','before','before',control['mp4']),
            ('prism','final','decoded',doc['exports']['film.mp4'])]:
        with tempfile.TemporaryDirectory() as work:
            p=Path(work)
            (p/'film.mp4').write_bytes((folder/(name+'.mp4')).read_bytes())
            assert digest(p/'film.mp4')==sha
            (p/'decoded.jsonl').write_bytes((folder/(landmarks+'.jsonl')).read_bytes())
            # Role schedule identical for the two takes, checked against the compiled scene above.
            manifest=dict(exports={'film.mp4':sha},frames=doc['frames'])
            (p/'result.json').write_text(json.dumps(manifest))
            checked=evaluate(p,refs,pair,True)
        expected=report[key]['mp4']
        for k in set(SHOT+list(TURNS)):
            for label in ('chosen','target'):
                assert checked['frames'][str(k)][label]==expected['frames'][str(k)][label]
        for fmt in ('png','mp4'):
            data=report[key][fmt]
            for metric,samples in [('shot',SHOT),('turns',TURNS)]:
                assert summary(data['frames'],samples)==data[metric]
            assert info['scores'][key][fmt]==[data['shot']['hits'],data['turns']['hits']]
        print(actor,key,'MP4',checked['shot']['hits'],'/65, turns',checked['turns']['hits'],'/4')


def check(nex):
    manifest=m.manifest(STUDY/'manifest.json')
    assets=[f for f in STUDY.rglob('*') if f.is_file() and f!=STUDY/'manifest.json']
    assert not any(f.is_symlink() for f in assets)
    assert manifest=={f.relative_to(STUDY).as_posix():digest(f) for f in assets}
    films=list(STUDY.glob('*/*.mp4'))
    assert len(films)==11
    for path in films:
        video(path)
    info=json.loads((STUDY/'results.js').read_text().removeprefix('window.prisma=').rstrip().removesuffix(';'))
    assert set(info)=={'ines','luz','nai'}
    for actor in info:
        check_movie(nex,STUDY/actor,info[actor])
    sessions=m.manifest(STUDY/'tokens.json')['sessions']
    for a,b in zip(sessions['beacon'],sessions['prism']):
        assert a['reply']==b['reply'] and a.get('wav')==b.get('wav')
    assert len(sessions['prism'][1]['wav'])==12
    print('PASS',len(assets),'files, 11 movies, six remeasured, 840 frame receipts, 12 audio pairs')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    os.environ['NEX_NO_UPDATE']='1'
    check(parser.parse_args().nex.resolve())
