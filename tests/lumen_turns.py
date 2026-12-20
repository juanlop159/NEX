"""Replay all 147 first-actor MP4 comparisons per take on the frozen observations."""
import itertools
import json
from pathlib import Path
import sys
import tempfile

from lumen_study import STUDY, HERE, SHOT, TURNS, bank, obs, gaze, digest, m, control
from beacon_measure import patch, match
from creator_rgb import decode
from softlight import programs

TURNS_DIR=HERE/'turns'


def check(nex,name):
    folder=TURNS_DIR/name
    first=STUDY/name if name=='ciro' else HERE/'portraits'/name
    a,b=[m.manifest(path/'result.json') for path in (first,folder)]
    paused=m.manifest(folder/'paused.json')
    stats=m.manifest(folder/'stats.json')
    aim=m.manifest(folder/'aim.json')
    ident=b['identity']
    receipt=ident['continuity']
    assert receipt['version']=='nex-continuity/1'
    assert receipt['programs']==programs() and receipt['driver']==digest(HERE.parents[1]/'giro')
    assert receipt['optics']==digest(HERE/'socket.nex') and receipt['renderer']==digest(HERE/'continuity.py')
    assert ident==dict(a['identity'],continuity=receipt)
    assert receipt['control']==digest(STUDY/name/'control.json')
    assert receipt['source']==digest(STUDY/name/'result.json')
    assert receipt['portrait']==(None if name=='ciro' else digest(first/'result.json'))
    assert stats['output']==digest(folder/'result.json') and stats['control']==digest(first/'result.json')
    assert b['runs']==stats['runs'] and [(v['first'],v['count'],v['unet']) for v in b['runs']]==[(0,43,0),(43,237,0)]
    assert paused['identity']==ident and paused['frames']==b['frames'][:43] and paused['runs']==b['runs'][:1]
    assert a['audio']['stems']==b['audio']['stems'] and len(b['audio']['stems'])==4
    delivery=m.manifest(folder/'delivery.json')
    assert delivery['receipt']==stats['output'] and delivery['render_nex']==receipt['nex']
    assert delivery['master']['verified_frames']==280 and delivery['master']['verified_samples']==672000
    assert delivery['sha256']['film.mp4']==b['exports']['film.mp4']
    for key,value in b['audio']['stems'].items():
        assert delivery['sha256'][key+'.wav']==value
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'result.json'
        p.write_bytes((STUDY/name/'control.json').read_bytes())
        _,_,rows,_=control(nex,p.parent)
    assert len(b['frames'])==len(a['frames'])==280
    active=[k for k,row in enumerate(rows) if row[0]==0]
    assert len(active)==147 and ident['take']['job']['pair'][0]==name
    for k,(old,new) in enumerate(zip(a['frames'],b['frames'])):
        assert old['tick']==new['tick']==k and old['role']==new['role']==rows[k,0]
        if k in active:
            assert old['sha256']!=new['sha256'] and 0<new['continuity']['changed']<704*396
            assert (new['continuity']['aperture']==0)==(rows[k,11]>=.86)
        else:
            assert new==old
    for k in (158,170):
        f=f'frame_{k:03d}.png'
        assert digest(folder/f)==delivery['sha256'][f]==b['frames'][k]['sha256']
    assert aim['actor']==name and not aim['missing']
    assert aim['paired']==[k for k in active if rows[k,11]<.05]
    refs=bank(name,STUDY)
    summary={}
    for label,key,path,doc in [('control','before',first,a),('lumen','after',folder,b)]:
        video=path/('final.mp4' if path==STUDY/name else 'film.mp4')
        assert digest(video)==doc['exports']['film.mp4']
        points=obs(path/'decoded.jsonl')
        assert sorted(points)==list(range(280))
        metrics=stats[key]['mp4']
        assert gaze(nex,points,rows)==metrics['gaze']
        with tempfile.TemporaryDirectory() as tmp:
            decode(video,tmp)
            for k in sorted(set(active)|set(TURNS)):
                assert points[k]
                raw=patch(Path(tmp)/f'frame_{k:03d}.png',points[k])
                assert max(refs,key=lambda candidate:match(refs[candidate],raw))==metrics['chosen'][str(k)]
        for media in ('png','mp4'):
            record=stats[key][media]
            for tag,ticks in [('shot',SHOT),('all',active),('turns',TURNS)]:
                assert sum(record['chosen'][str(k)]==ident['take']['job']['pair'][int(rows[k,0])] for k in ticks)==record[tag]
        summary[label]=dict(png=stats[key]['png']['shot'],mp4=metrics['shot'],all=metrics['all'],
                            gaze=metrics['gaze'],aim=round(aim['metrics']['mp4'][key]['mean'],3))
    before,after=[stats[side]['mp4']['chosen'] for side in ('before','after')]
    lost=[k for k in SHOT if before[str(k)]==name and after[str(k)]!=name]
    spans=[list(g) for _,g in itertools.groupby(enumerate(lost),lambda v:v[1]-v[0])]
    worst=max(spans,key=len,default=[])
    summary['loss']=[worst[0][1],worst[-1][1]] if worst else []
    return summary


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    saved=json.loads((TURNS_DIR/'results.js').read_text().split('=',1)[1].rstrip(';\n'))
    assert set(saved)=={'nai','ines','luz','ciro'}
    for actor in saved:
        result=check(Path(sys.argv[1]).resolve(),actor)
        assert result==saved[actor]
        print('PASS',actor,result,flush=True)
    token=m.manifest(TURNS_DIR/'tokens.json')
    assert token['receipt']==digest(TURNS_DIR/'nai/result.json')
    assert token['movie']==digest(TURNS_DIR/'nai/film.mp4')
    print('PASS 8 decoded movies, all 588 primary frames per variant, paused prefixes and delivery receipts')
