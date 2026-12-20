"""Refuse wrong side plates, mixed deliveries and an audio clock gap with unchanged PCM."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from lumen_eyes import HERE,ROOT,digest


def reject(cmd,why):
    proc=subprocess.run(cmd,capture_output=True,timeout=90,text=True)
    assert proc.returncode!=0 and why in proc.stderr,(cmd,proc.returncode,proc.stderr[-400:])


def check(tmp,exe,a,b):
    out=tmp/'out'
    options=['--nex',exe,'-o',out]
    for cli in ('ojos','muestra'):
        for v in ('0','101','0.5'):
            reject([ROOT/cli,'--muelle','--lateral',v,*options],'--lateral')
    scene=HERE/'vera/set'
    for flag in (['--skin'],['--lids-only'],['--perfil','80'],['--base',a]):
        reject([ROOT/'ojos',scene,'--lateral','100',*flag,*options],'--lateral requires')
    assert not out.exists()
    cache=tmp/'cast'
    shutil.copytree(scene.parent/'cast',cache)
    plates=sorted(cache.glob('orbit-*/side.png'))
    one,two=plates
    assert digest(one)!=digest(two)
    saved=tmp/'backup.png'
    one.rename(saved)
    sample=[ROOT/'ojos',scene,'--video','--cache',cache,'--mirada','cerca@acento',
            '--respuesta','cerca@regreso:65','--lateral','100',*options]
    reject(sample,'input changed side.png')
    shutil.copyfile(two,one)
    sample[-1]=tmp/'second'
    reject(sample,'input changed side.png')
    job=tmp/'job'
    kit=job/'kit'
    kit.mkdir(parents=True)
    turn=job/'turn'
    turn.mkdir()
    for name in ('manifest.json','film.mp4','resonance.wav'):
        shutil.copyfile(a/'kit'/name,kit/name)
    shutil.copyfile(b/'turn/result.json',turn/'result.json')
    reject([ROOT/'fiel',job],'kit belongs to a different turn')
    assert not (kit/'master.mkv').exists()
    import runpy
    clock=runpy.run_path(str(ROOT/'fiel'))['clock']
    master=b/'kit/master.mkv'
    clock(master)
    shifted=tmp/'shift.mkv'
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',master,'-map','0',
                    '-c:v','copy','-af','asetpts=PTS+gte(T\\,7)*0.2/TB','-c:a','pcm_s16le',
                    shifted],check=True,timeout=90)
    def pcm(movie):
        return subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',movie,'-map',
                                        '0:a:0','-f','s16le','pipe:1'],timeout=60)
    assert pcm(shifted)==pcm(master)
    try:
        clock(shifted)
    except ValueError as exc:
        assert 'audio time mismatch' in str(exc)
    else:
        raise AssertionError('accepted clock gap')
    print('PASS 14 refusals including identical samples at the wrong time')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','control','job'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp),args.nex.resolve(),args.control,args.job)
