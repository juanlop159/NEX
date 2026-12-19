"""Recompute the tracked changes from saved observations, without model weights."""
import argparse
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from expression import trajectory
from perform import compile_line
from render import digest

ROOT = HERE/'gesture-study'


def read(tag):
    return json.loads((ROOT/(tag+'.json')).read_bytes())


def measure(a,b,rows,ticks,stats,clean):
    assert len(a)==len(b)==len(rows)
    start,up,down,end = ticks
    both = [i for i in range(start,end+1) if a[i] is not None and b[i] is not None]
    assert stats['tracked']==len(both)
    amount = np.asarray([sum(rows[i]['activation'][:2])/2 for i in both])
    src,dst = [np.asarray([s[i] for i in both]) for s in [a,b]]
    span = src[:,1,0]-src[:,0,0]
    assert np.all(span>4)
    lift = (src[:,:,1]-dst[:,:,1])/span[:,None]
    spread = (dst[:,1,0]-dst[:,0,0])/span-1
    apex = [j for j,i in enumerate(both) if up<=i<=down]
    rise = lift.mean(axis=1)
    corr = np.corrcoef(amount,rise)[0,1] if rise.std()>0 and amount.std()>0 else 0
    width = spread[apex].mean()
    sides = lift[apex].mean(axis=0)
    np.testing.assert_allclose([*sides,width,corr],
        [*stats['corners_up'],stats['width_gain'],stats['correlation']],rtol=0,atol=1e-12)
    if clean:
        passed = None not in a+b and width>=.04 and min(sides)>=.04 and corr>.75
        assert stats['passed']==bool(passed) and stats['clean_detections']==len(b)-b.count(None)
        np.testing.assert_allclose(np.column_stack([both,lift,spread]),stats['samples'],rtol=0,atol=1e-12)
    else:
        assert stats['missing']==[i for i,f in enumerate(b) if f is None]
        assert stats['source_missing']==[i for i,f in enumerate(a) if f is None]


def verify(nex,tag,source,line,tick,points,movies,probe):
    short = source in ('linux','full')
    _,shot,s,n = compile_line(nex,line,short)
    doc = read(tag)
    ref = source+'-base'
    base = read(ref)
    review = read(tag+'-review')
    assert doc['version']=='nex-gesture/1' and not doc['preview']
    assert base['job']==doc['job'] and s==doc['expression']
    assert shot==dict(doc['job'],guide=shot['guide'],object=shot['object'])
    assert digest(ROOT/(ref+'.json'))==doc['source_sha256']==review['source']
    assert digest(ROOT/(tag+'.json'))==review['receipt'] and doc['movie_sha256']==review['movie']
    assert doc['seconds']==review['decode_s'] and doc['min_area']>.15
    for name,h in doc['source'].items():
        assert Path(name).name==name and digest(HERE/name)==h
    if source=='full':
        assert digest(ROOT/'full-keys.json')==base['keys_sha256']==doc['keys_sha256']
        assert read('full-plan')['neutral_unet']==sum(x['calls'] for x in read('full-keys')['runs'])==44
        assert doc['take_sha256']==doc['source_sha256']
        old = HERE/'parallax-study/linux-dec'
        for file,field,new,count in [('keys.json','records',read('full-keys'),6),('receipt.json','frames',base,17)]:
            before = json.loads((old/file).read_bytes())
            assert len(before[field])==len(new[field])==count
            assert [r['sha256'] for r in before[field]]==[r['sha256'] for r in new[field]]
        assert before['movie_sha256']==base['movie_sha256']
        assert read('full-plan')['gesture_decodes']==doc['decode_calls']
        assert not read('full-plan')['prepared'] and read('full-plan')['added_unet']==0
    else:
        take = HERE/'parallax-study'/('linux-dec' if short else source)
        assert digest(take/'receipt.json')==base['take_sha256']==doc['take_sha256']
        assert digest(take/'keys.json')==doc['keys_sha256']
    a,_,_,d = s['ticks']
    if tag.endswith('-neural'):
        log = read(source+'-keys')
        assert doc['method']=='diffusion' and digest(ROOT/(source+'-keys.json'))==doc['poses_sha256']
        assert log['identity']['keys']==doc['keys_sha256'] and log['identity']['expression']==s
        assert log['identity']['nex']==doc['nex_sha256'] and log['backend']==doc['backend']
        for name,h in log['identity']['source'].items():
            assert Path(name).name==name and digest(HERE/name)==h
        assert [x['tick'] for x in log['frames']]==list(range(a+2,d,2))
        done = 0
        for event in log['runs']:
            assert event['reused']==done and event['calls']%s['steps']==0
            done += event['calls']//s['steps']
        assert done==len(log['frames'])
        if source=='iris':
            assert log['runs'][1]['reused']==5
            assert (ROOT/'prefix.sha256').read_text().splitlines()==[
                x['sha256']+'  '+x['file'] for x in log['frames'][:5]]
    else:
        assert doc['method']=='geometry' and doc['poses_sha256'] is None
    rows = doc['frames']
    assert n==review['frames']==len(rows)==len(base['frames'])
    assert doc['decode_calls']==d-a and review['unchanged']==n-(d-a-1)
    assert sum(x['changed'] for x in rows)==review['modified_pixels']>0
    assert review['protected_pixels']>0
    np.testing.assert_array_equal(trajectory(nex,shot,s)[1],[r['activation'] for r in rows])
    for k,(row,old) in enumerate(zip(rows,base['frames'])):
        assert row['tick']==old['tick']==k and row['file']==old['file']==f'frame_{k:03d}.png'
        assert (row['latent'] is not None)==(a<k<d)
        if not a<k<d:
            assert row['sha256']==old['sha256'] and row['changed']==0
    assert digest(ROOT/(tag+'.png'))==rows[tick]['sha256']
    if tag!='leve':
        assert digest(ROOT/(ref+'.png'))==base['frames'][tick]['sha256']
    stats = review['measurements']
    measure(points[ref],points[tag],rows,s['ticks'],stats,True)
    assert stats['passed']
    if tag!='linux-geo':
        key = 'linux' if tag=='linux-neural' else tag
        movie = movies[key]
        measure(points[ref+'-h264'],points[key+'-h264'],rows,s['ticks'],movie,False)
        for name,field in [(key,'video'),(ref,'source')]:
            path = ROOT/(name+'.mp4')
            assert digest(path)==movie[field]
            if probe:
                raw = subprocess.check_output(['ffprobe','-loglevel','error','-select_streams','v:0',
                     '-show_entries','stream=width,height,nb_frames,r_frame_rate,duration','-of','json',str(path)])
                stream = json.loads(raw)['streams'][0]
                assert stream==movie['stream'] and int(stream['nb_frames'])==n
                assert stream['r_frame_rate']==str(shot['fps'])+'/1'
    print('PASS replay',tag,n,'frames, clean movement criteria',stats['passed'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--tokens',action='store_true')
    a = p.parse_args()
    os.environ['NEX_NO_UPDATE']='1'
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        h,rel = line.split('  ',1)
        path = (ROOT/rel).resolve()
        assert ROOT in path.parents and digest(path)==h,rel
    points,movies = read('corners'),read('encoded')
    for actor,line,tick in [('iris','Iris sonríe al final',106),('sienna','Sienna smiles at the beginning',16),
                            ('linux','Iris smiles',4)]:
        for variant in ('geo','neural'):
            verify(a.nex,actor+'-'+variant,actor,line,tick,points,movies,a.probe)
    verify(a.nex,'leve','iris','Iris sonríe levemente al inicio',24,points,movies,a.probe)
    verify(a.nex,'full','full','Iris smiles slightly at the end',12,points,movies,a.probe)
    if a.tokens:
        import tiktoken
        enc = tiktoken.get_encoding('o200k_base')
        for entry in read('tokens'):
            text,short = entry['line'],entry['short']
            _,shot,s,_ = compile_line(a.nex,text,short)
            full = json.dumps(dict(shot=shot,expression=s),separators=(',',':'),ensure_ascii=False)
            assert len(enc.encode(full))==entry['expanded_tokens']
            assert len(enc.encode(text+(' --short' if short else '')))==entry['selector_tokens']
        print('PASS o200k_base direction and expansion counts')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main()
