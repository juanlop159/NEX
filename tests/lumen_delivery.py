"""Exercise entrega on a full local Lumen film. No weights, network or new render."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/lumen'))
from casting import compile_scene


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def picks(nex,h):
    # Independent scoring of eligible open eyes within each continuous shot.
    _,rows,_=compile_scene(nex,h['take'],h.get('casting',{}).get('person'))
    def score(k):
        return abs(rows[k,1])/32+.15*rows[k,18]-.05*abs(rows[k-1,1]-rows[k+1,1])
    return [max((k for k in range(3,277) if rows[k,11]<.05 and
                 rows[k-3,26]==s==rows[k+3,26]),key=score) for s in range(4)]


def check_master(dest,src,data):
    # Independent raw decode. Compare each byte instead of relying on framehash.
    from master import verify
    movie=dest/'master.mkv'
    assert data['sha256']['master.mkv']==sha(movie)
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-i',movie]
    rgb=hashlib.sha256()
    with subprocess.Popen([*cmd,'-map','0:v','-pix_fmt','rgb24','-fps_mode','passthrough',
                           '-f','rawvideo','pipe:1'],stdout=subprocess.PIPE) as child:
        try:
            for k in range(280):
                with Image.open(src/f'frame_{k:03d}.png') as im:
                    pixels=im.tobytes()
                assert child.stdout.read(len(pixels))==pixels,k
                rgb.update(pixels)
            assert not child.stdout.read(1) and child.wait(timeout=30)==0
        except BaseException:
            child.kill()
            raise
    pcm=subprocess.check_output([*cmd,'-map','0:a','-c:a','copy','-f','s16le','pipe:1'],timeout=30)
    with wave.open(str(src/'resonance.wav'),'rb') as w:
        assert w.readframes(672000)==pcm and len(pcm)==2688000
    assert data['master']==dict(format='ffv1/bgr0+pcm_s16le',rgb24_sha256=rgb.hexdigest(),
           pcm_sha256=hashlib.sha256(pcm).hexdigest(),verified_frames=280,verified_samples=672000)
    # Same duration, sample format and channel count, wrong stem.
    frames=json.loads((src/'result.json').read_text())['frames']
    try:
        verify(movie,src,frames,src/'music.wav')
    except ValueError as error:
        assert 'master PCM mismatch' in str(error)
    else:
        raise AssertionError('wrong mix accepted')


def exercise(nex,src,root,master):
    doc=json.loads((src/'result.json').read_text())
    h=doc['identity']
    default=picks(nex,h)
    def run(scene,*args,expect=None,dst=None):
        dest=dst or root/'kit'
        before=set(root.iterdir())
        result=subprocess.run([ROOT/'entrega',scene,'--nex',nex,'-o',dest,*args],
                              capture_output=True,cwd=root,timeout=120)
        assert b'Traceback' not in result.stderr,result.stderr
        if expect is None:
            assert result.returncode and before==set(root.iterdir()),result
            return
        assert result.returncode==0 and not result.stderr,result
        archive='--master' in args
        assert json.loads(result.stdout)==dict(files=5+len(expect)+archive,unet=0)
        manifest=dest/'manifest.json'
        data=json.loads(manifest.read_text())
        assert data['version']=='nex-delivery/1' and data['receipt']==sha(src/'result.json')
        assert data['delivery_nex']==sha(nex)
        assert data['render_nex']==h.get('continuity',h.get('softlight',h))['nex']
        assert data['identity']==hashlib.sha256(json.dumps(h,sort_keys=True,
               separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
        assert data['seconds']>0 and data['unet']==0 and data['rows']==h['rows']
        assert data['selection']==('frames' if args else 'giro')
        assert data['photos']==[dict(tick=k,file=f'frame_{k:03d}.png',ms=k*50,sample=k*2400) for k in expect]
        files={'film.mp4','accent.wav','music.wav','air.wav','resonance.wav'}
        files.update(row['file'] for row in data['photos'])
        assert ('master' in data)==archive
        expected={name:sha(src/name) for name in files}
        if archive:
            check_master(dest,src,data)
            expected['master.mkv']=sha(dest/'master.mkv')
        assert {p.name for p in dest.iterdir()}==set(expected)|{'manifest.json'}
        assert data['sha256']==expected
        for name in files:
            assert sha(dest/name)==sha(src/name) and not (dest/name).samefile(src/name)
    # Work only on copies for every corruption and linked-file case.
    run(src,expect=default)
    lock=sha(root/'kit/manifest.json')
    run(src)
    assert lock==sha(root/'kit/manifest.json')
    scene=root/'take'
    final=scene/'final'
    final.mkdir(parents=True)
    for name in ('result.json','film.avi','film.mp4','accent.wav','music.wav','air.wav','resonance.wav',
                 *(f'frame_{k:03d}.png' for k in range(280))):
        shutil.copyfile(src/name,final/name)
    run(scene,'-f','279,0,158',*(['--master'] if master else []),expect=[279,0,158],dst=root/'custom')
    dst=root/'bad'
    for bad in ('280','01,1','0,','-1','foo'):
        run(scene,'-f',bad,dst=dst)
    run(scene,dst=scene/'kit')
    assert not (scene/'kit').exists()
    linked=root/'alias'
    linked.symlink_to(scene,target_is_directory=True)
    run(linked,dst=dst)
    run(scene,dst=linked/'kit')
    for name in ('result.json','frame_000.png','music.wav','film.mp4'):
        file=final/name
        file.unlink()
        file.symlink_to(src/name)
        run(scene,dst=dst)
        file.unlink()
        shutil.copyfile(src/name,file)
    for name in ('frame_000.png','air.wav','film.mp4'):
        file=final/name
        file.write_bytes(b'changed')
        run(scene,dst=dst)
        shutil.copyfile(src/name,file)
    # A new matching hash alone cannot turn invalid PCM into a valid stem.
    receipt=final/'result.json'
    (final/'air.wav').write_bytes(b'not PCM')
    doc['audio']['stems']['air']=sha(final/'air.wav')
    receipt.write_text(json.dumps(doc))
    run(scene,dst=dst)
    shutil.copyfile(src/'air.wav',final/'air.wav')
    doc['audio']['stems']['air']=sha(final/'air.wav')
    doc['frames'][2]['tick']=1
    receipt.write_text(json.dumps(doc))
    run(scene,dst=dst)
    assert not dst.exists()
    print('PASS delivery',default,'exact bytes, custom picks, linked paths, corruption and rollback')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--master',action='store_true',help='include lossless encoding and independent byte checks')
    p.add_argument('nex',type=Path)
    p.add_argument('film',type=Path,help='completed film directory containing result.json')
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exercise(a.nex.resolve(),a.film.resolve(),Path(tmp),a.master)
    if a.master:
        print('PASS FFV1 280 RGB frames, 672000 PCM pairs, rejection of substituted music stem')
