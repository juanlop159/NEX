"""Offline contracts and reproducible cross-checks for the Orbit beta."""
import argparse
import json
from pathlib import Path
import subprocess
import re
import tempfile

import numpy as np

from orbit_measure import s,m,digest,check_rays,study,av,SCENES,PEAKS,obs,picture
from orbit_eyes import totals,VARIANTS
from orbit_light import review
from orbit_tokens import cases,TEXT
from desk import score,copy_checked,content
from mesh import Mesh


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('accepted malformed input')


def contracts(nex):
    job=s.brief(nex,'Nai Eli tren')
    assert job==s.brief(nex,'Nai y Eli se miran en el andén. Eli aparta la mirada.')
    assert job==s.brief(nex,'Nai and Eli exchange glances at the platform')
    for text in ['Nai Nai tren','Nai Eli tren y','Luz Eli tren piano piano','Eli Luz tren\n',
                 'Eli Nai jazz','Luz Eli muelle Luz aparta la mirada','Nai Eli tren con','Nai Eli train /']:
        reject(s.brief,nex,text)
    for changes in [dict(cuts=[75,145,207]),dict(distance=1),dict(lift=float('nan')),
                    dict(near=True),dict(pair=['eli','eli']),dict(start=8),dict(voice=0),dict(extra=0),
                    dict(degrees=39),dict(seeds=[0,1]),dict(delay=0),dict(degrees=True)]:
        reject(s.compile_job,nex,dict(job,**changes))
    for line in ['a=@b 3','a=Nai Eli tren/b=@a 280','a=Nai Eli tren/b=@a 5 005','a=Nai Eli tren/a=@a music',
                 'a=Nai Eli tren/b=@a aparta','a=Nai Eli tren/b=@a piano','a=Nai Eli tren/b=@a music resonance air music',
                 'a=Nai Eli tren/b=@a air/c=@b 0','../a=Nai Eli tren','a=Nai Eli tren/b=@a 4 music',TEXT+'/']:
        reject(score,nex,line)
    assert score(nex,'a=Nai Eli tren/b=@a cuerdas')[1]['reuse']==280
    assert score(nex,TEXT)[1]['reuse']==232
    rows=s.clock(nex,job)
    assert rows[:,1].min()<-30 and rows[:,1].max()>30
    check_rays(rows)
    reject(check_rays,s.clock(nex,job,False))
    assert list(np.flatnonzero(rows[:,11]==1))==[19,70,126,170,226,270]
    assert np.array_equal(rows[:,0],np.repeat([0,1,0,1],[82,64,65,69]))
    assert rows[40,1]==0 and rows[40,5]>.1 and rows[19,19]>rows[40,19]
    # Ensure both limbs of a folded surface are handled and that zero
    # rotation preserves the source to within subpixel sampling error.
    mesh=Mesh(nex,dict(offset=0,fit=dict(rig=dict(eyes=[[215,186],[315,186]],
                  nose=[263,246],mouth=[267,296]))))
    y,x=np.indices((64,96),dtype='f')*8+4
    for angle in [-32,0,32]:
        X,Y,_,_,hidden,n,*_=mesh.rays(x,y,angle,32 if angle>=0 else -32)
        assert np.isfinite(n).all()
        if angle==0:
            assert not hidden.any() and np.max(np.hypot(X-x,Y-y))<.1
        else:
            assert hidden.any() and ((x[hidden]-265)*angle<0).all()
    reject(mesh.rotate,40)
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'original'
        f.write_bytes(b'one')
        sha=digest(f)
        dst=Path(d)/'copy'
        copy_checked(f,dst,sha)
        dst.write_bytes(b'changed')
        reject(copy_checked,f,dst,sha)
        assert dst.read_bytes()==b'changed'
        f.write_bytes(b'changed')
        reject(copy_checked,f,dst,sha)
    print('PASS directions, ranges, visibility, binocular rays, blinks, score, edit and selection refusals')


def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            equal(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            equal(x,y)
    elif isinstance(a,float):
        assert abs(a-b)<1e-6,(a,b)
    else:
        assert a==b,(a,b)


def media(file):
    v,a=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams',
                                            '-of','json',file]))['streams']
    assert (v['codec_name'],v['width'],v['height'],v['avg_frame_rate'])==('h264',704,396,'20/1')
    meter=subprocess.run(['ffmpeg','-nostats','-hide_banner','-i',file,'-vn','-af',
                          'ebur128=peak=true','-f','null','-'],capture_output=True,text=True,check=True)
    assert re.findall(r'^\s+I:\s+(-?[0-9.]+) LUFS',meter.stderr,re.MULTILINE)==['-17.5']
    assert int(v['nb_read_frames'])==280 and float(v['duration'])==14
    assert (a['codec_name'],a['channels'],a['sample_rate'])==('aac',2,'48000') and abs(float(a['duration'])-14)<.024


def inspect(nex,root,probe):
    files=set()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        sha,rel=line.split('  ',1)
        assert rel not in files and not Path(rel).is_absolute() and '..' not in Path(rel).parts
        assert not (root/rel).is_symlink() and digest(root/rel)==sha
        files.add(rel)
    assert files=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
                   and p.name not in ('.DS_Store','SHA256SUMS')}
    load=m.manifest
    trials=load(root/'trials.json')
    assert len(trials)==64 and [totals(k,trials) for k in VARIANTS]==[(7,16),(7,15),(6,16),(7,16)]
    measured=study(root,nex)
    equal(measured,load(root/'measure.json'))
    film={name:load(root/name/'result.json') for name in SCENES}
    for name,doc in film.items():
        folder=root/name
        ident=doc['identity']
        assert ident['sources']==s.sources() and ident['mode']=='live' and ident['mp4']
        assert ident['preview'] is None and ident['backend']=='metal'
        inputs,rows,cue=s.compile_job(nex,ident['job'])
        assert load(folder/'cue.json')==cue and len(doc['frames'])==280
        assert doc['exports']['film.mp4']==digest(folder/'film.mp4')
        assert doc['audio']['accent_sample']==81600
        if doc['audio']['lufs']!=-17.5:
            print('RAW LUFS differs from exact binary target',name,doc['audio']['lufs'])
        if probe:
            media(folder/'film.mp4')
        for role,side in enumerate(('luz7','reverse7') if name=='pier' else ('nai7','eli7')):
            key=load(root/'sides'/(side+'.json'))
            assert ident['inputs'][role]==content(key) and key['identity']['request']==inputs[role][1]
            assert key['identity']['source']==s.sculpt.version() and key['identity']['nex']==ident['nex']
            assert key['unet']==9 and key['plate_steps']==0 and key['locked']>4500 and key['identity']['hidden']>0
        for k,frame in enumerate(doc['frames']):
            assert frame['tick']==k and frame['role']==rows[k,0] and frame['yaw']==rows[k,1]
            if k in PEAKS:
                assert frame['hidden']>0 and frame['coverage']>.95
        for key in ('obs','decoded'):
            stats=measured[name][key]
            assert not stats['missing'] and len(stats['blinks'])==6
            assert all(pair and max(pair)<1 for pair in stats['blinks'].values())
        poses=measured[name]['obs']['poses']
        for k,p in poses.items():
            assert p['actor']==p['best'] or (name,k)==('station','158')
            if int(k) in PEAKS:
                sign=rows[int(k),27]
                assert (sign*np.asarray(p['pupil_dx_px'])>0).all() and p['vs_frontal'][0]*sign>0
                assert p['changed_pixels']>0
        if name=='hold':
            continue
        for control,mode in zip(SCENES[name],('front','rigid','geometry')):
            other=load(root/control/'result.json')
            ticks=other['identity']['preview']
            assert other['identity']==dict(ident,preview=ticks,mode=mode,mp4=False)
            assert len(ticks)==33 and sorted(obs(root/control/'obs.jsonl'))==ticks
            assert ticks==[f['tick'] for f in other['frames']]
            if mode=='geometry':
                assert all(f['side']==0 for f in other['frames'])
    for p in root.glob('*/frame_*.png'):
        records=load(p.parent/'result.json')['frames']
        assert any(p.name==('frame_%03d.png'%r['tick']) and digest(p)==r['sha256'] for r in records)
    a,b=film['station'],film['hold']
    cold=load(root/'cold/cold.json')
    doc=load(root/'cold/result.json')
    assert cold['receipt']==digest(root/'cold/result.json')==load(root/'cold/book.json')['a']['receipt']
    assert doc['frames']==a['frames'] and doc['exports']==a['exports']
    assert doc['audio']['stems']==a['audio']['stems'] and cold['run']['unet']==147
    assert cold['comparison']==dict(missing_or_changed=[],same_stems=True,same_exports=True)
    assert [d['side']['unet'] for d in cold['inputs']]==[80,67]
    assert all(not t['cached'] for d in cold['inputs'] for t in d['stages'])
    assert [content(d['side']) for d in cold['inputs']]==doc['identity']['inputs']
    lamps=review(root/'lamps')
    assert lamps==load(root/'lamps/peaks.json') and len(lamps)==8
    misses=[(name,i) for name,pair in lamps.items() for i,point in enumerate(pair) if point['dx']<=0]
    assert misses==[('pier_132',1)]
    print('KNOWN DEFECT lamp tracker misses second eye at pier 132. 15/16 directed peaks.')
    pause=load(root/'pause.json')
    assert pause['identity']==a['identity'] and pause['frames']==a['frames'][:62]
    assert [r['first'] for r in a['runs']]==[0,62]
    assert b['runs'][0]['copied']==list(range(232)) and a['frames'][:232]==b['frames'][:232]
    assert all(x['sha256']!=y['sha256'] for x,y in zip(a['frames'][232:],b['frames'][232:]))
    assert not any(r['unet'] for d in film.values() for r in d['runs'])
    seeks=load(root/'seeks/result.json')
    assert len(seeks['frames'])==33 and all(a['frames'][r['tick']]==r for r in seeks['frames'])
    cpu=load(root/'cpu.json')
    report=load(root/'compare.json')
    assert cpu['input']==(root/'transfer.sha').read_text().strip() and cpu['backend']=='cpu'
    assert cpu['audio']['stems']==a['audio']['stems'] and report['identical_stems']
    assert len(cpu['frames'])==280 and [r['tick'] for r in cpu['frames']]==list(range(280))
    diff=np.array(report['cpu_ticks'])
    assert diff.shape==(280,3) and diff[:,0].max()==1 and diff[:,1].sum()==diff[:,2].sum()==2289
    if probe:
        assert av(root)==report['decoded']
    tokens=load(root/'tokens.json')
    assert cases(nex,root)==tokens['text']
    book=load(root/'desk/book.json')
    recovered=load(root/'recovery/book.json')
    assert json.loads((root/'recovery/desk.log').read_text())['restored']==3
    for slot in recovered:
        assert book[slot]['task']==recovered[slot]['task']
        if slot in ('a','b','c'):
            assert digest(root/'recovery'/(slot+'.json'))==recovered[slot]['receipt']
            assert load(root/'recovery'/(slot+'.json'))['frames']==load(root/'desk'/(slot+'.json'))['frames']
        else:
            assert book[slot]==recovered[slot]
    for slot,name in zip('abc',('station','hold','pier')):
        path=root/'desk'/(slot+'.json')
        assert digest(path)==book[slot]['receipt']
        d=load(path)
        assert d['frames']==film[name]['frames'] and d['exports']==film[name]['exports']
        assert d['audio']['stems']==film[name]['audio']['stems']
        assert d['audio']['lufs']==film[name]['audio']['lufs']==load(root/'recovery'/(slot+'.json'))['audio']['lufs']
    for row in book.values():
        t=row['task']
        if t['type']=='film':
            continue
        doc=load(root/'desk'/(t['source']+'.json'))
        for k in t.get('ticks',()):
            assert row['files'][f'frame_{k:03d}.png']==doc['frames'][k]['sha256']
        for stem in t.get('stems',()):
            assert row['files'][stem+'.wav']==doc['audio']['stems'][stem]
    print('PASS',len(files),'files, 840 frames, 33 seeks, four views, 18 blinks, two endings and CPU receipt')
    print('KNOWN DEFECT station 158 texture ranks Eli above Nai. 7/8 on the turn set.')
    if probe:
        print('PASS full stream counts, timestamps and comparison of decoded endings')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--study',action='store_true')
    p.add_argument('--probe',action='store_true')
    if not __debug__:
        raise SystemExit('enable assertions')
    a=p.parse_args()
    contracts(a.nex)
    if a.study or a.probe:
        inspect(a.nex,s.HERE/'study',a.probe)
