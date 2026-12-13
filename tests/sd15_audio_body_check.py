"""Independent ideal plate/body tests with optional exact NEX execution."""
import argparse
import json
import math
import pathlib
import random
import struct
import subprocess
import tempfile

from sd15_audio_body import apply,impulse,plan
from sd15_audio_plate import resolve
from audio_orthotropic_check import resolve as resolve_ortho
from sd15_sequence_audio import verify_manifest,verify_pcm,reference

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/audio_body_probe.nex"
BODY=ROOT/"tools/creator_body_plan.nex"
AUDIO=ROOT/"tools/creator_audio_plan.nex"

def refuse(fn):
    try: fn()
    except (AssertionError,KeyError): return
    raise AssertionError("invalid body admitted")

def convolution(dry,modes):
    count=len(dry)//2
    expected=list(dry)
    for mode in modes:
        h=impulse(mode,count)
        for i in range(count):
            for ch in (0,1):
                expected[2*i+ch]+=math.fsum(h[i-j]*dry[2*j+(ch^mode[3])] for j in range(i+1))
    return expected

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path)
    a=ap.parse_args()
    plate=[600000,400000,5000,600,10000,3000,2,1,20000,8192,0]
    plate2=[600000,400000,5000,600,10000,3000,1,2,30000,4096,1]
    assert resolve(plate)==[168454,20000,8192,0]
    assert resolve(plate2)==[269526,30000,4096,1]
    modes=[resolve(plate),resolve(plate2)]
    fixed=dict(frames=3,audio_fps=60,audio_events=[[0,1600,220000,15000,-64,100,3000,8,64,800]],
               audio_plate_modes=[plate,plate2],audio_room_taps=[[40,4096,1]])
    direct=dict(fixed); del direct["audio_plate_modes"]; direct["audio_body_modes"]=modes
    assert reference(fixed)==reference(direct)
    wood=[600000,400000,5000,450,12000,800,700,3000,2,1,20000,8192,0]
    ortho=dict(direct); del ortho['audio_body_modes']; ortho['audio_orthotropic_modes']=[wood]
    ortho_direct=dict(direct,audio_body_modes=[resolve_ortho(wood)])
    assert reference(ortho)==reference(ortho_direct)
    assert plan(2400,ortho)['audio_body_source']=='ideal-orthotropic-plate/1'
    rng=random.Random(541)
    probes=[dict(dry=[1.,0.,0.,0.,0.,0.,0.,0.],modes=[[440000,10000,8192,1]])]
    for _ in range(24):
        count=rng.randrange(2,32)
        dry=[rng.randrange(-16,17)/16 for _ in range(2*count)]
        modes2=[[rng.randrange(20000,12000001),rng.randrange(100,100001),
                 rng.choice([-4096,4096,8192]),rng.randrange(2)] for _ in range(3)]
        probes.append(dict(dry=dry,modes=modes2))
    for p in probes:
        got=apply(p["dry"],p["modes"])
        want=convolution(p["dry"],p["modes"])
        assert all(math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12) for x,y in zip(got,want))
    invalid=[dict(audio_body_modes=[]),dict(audio_body_modes=[[0,1000,100,0]]),
             dict(audio_body_modes=[[440000,0,100,0]]),dict(audio_body_modes=[[440000,1000,0,0]]),
             dict(audio_body_modes=[[440000,1000,100,2]]),
             dict(audio_body_modes=[[440000,1000,16384,0]]*2),
             dict(audio_plate_modes=[plate],audio_body_modes=modes),
             dict(audio_plate_modes=[[600000,400000,5000,600,10000,5000,2,1,20000,8192,0]]),
             dict(audio_plate_modes=[[600000,400000,50000,600,10000,3000,2,1,20000,8192,0]]),
             dict(audio_orthotropic_modes=[]),dict(audio_orthotropic_modes=[wood],audio_plate_modes=[plate]),
             dict(audio_orthotropic_modes=[wood],audio_body_modes=modes),
             dict(audio_orthotropic_modes=[wood[:6]+[0]+wood[7:]]),
             dict(audio_body_modes=[[440000,1000,True,0]])]
    for j in invalid: refuse(lambda:plan(2400,j))
    print(f"PASS acoustic body oracle: 25 convolution probes, 2 plate modes, 1 orthotropic mode, {len(invalid)} refusals",flush=True)
    if a.nex is None: return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,
                                  capture_output=True,text=True,timeout=300)
        values=0; wavs=[]; ortho_wavs=[]; pcm_count=0
        for backend in ("run","interpret"):
            for p in probes:
                (d/"body-probe.json").write_text(json.dumps(p))
                q=run(backend,PROBE); assert q.returncode==0,q.stderr
                got=list(map(float,q.stdout.splitlines())); want=convolution(p["dry"],p["modes"])
                assert len(got)==len(want)
                assert all(math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12) for x,y in zip(got,want))
                values+=len(got)
            for j in invalid[:-1]:
                (d/"body-plan.json").write_text(json.dumps(dict(j,frames=3,audio_fps=60)))
                q=run(backend,BODY); assert q.returncode!=0 and not q.stdout
            for j in (fixed,direct,ortho,ortho_direct):
                (d/"body-plan.json").write_text(json.dumps(j))
                q=run(backend,BODY); assert q.returncode==0,q.stderr
                assert json.loads(q.stdout)==dict(schema="nex-body-plan/1",audio_samples_per_channel=2400,**plan(2400,j))
                (d/"audio-plan.json").write_text(json.dumps(j))
                q=run(backend,AUDIO,-1); assert q.returncode==0,q.stderr
                m=json.loads(q.stdout); verify_manifest(j,m)
                q=run(backend,AUDIO,0); assert q.returncode==0,q.stderr
                assert json.loads(q.stdout)==m
                raw=verify_pcm(d/"resonance.wav",j,60)
                (ortho_wavs if j in (ortho,ortho_direct) else wavs).append(raw)
                pcm_count+=len(raw)//2
        assert len(wavs)==len(ortho_wavs)==4
        assert all(raw==wavs[0] for raw in wavs)
        assert all(raw==ortho_wavs[0] for raw in ortho_wavs)
        print(f"PASS NEX acoustic body: {values} impulse/convolution values, {pcm_count} PCM values, exact plate/direct and orthotropic/direct route equality, {2*(len(invalid)-1)} refusals")
if __name__=="__main__": main()
