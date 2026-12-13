"""Independent bowed-audio PCM and work ledger fixture."""
import argparse,json,math,pathlib,struct,subprocess,tempfile,wave
from audio_bow_check import trace,fixtures
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_bow_audio.nex"

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",type=pathlib.Path); args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    base=fixtures()[0][0]
    job=dict(base,samples=960,bow=[[480,100000,1000,8000],[480,-100000,1000,8000]],observation_q15=[[32767,0],[0,32767]])
    del job["steps"]
    values=trace(dict(job,steps=960))
    rows=[values[i:i+11] for i in range(0,len(values),11)]
    want=dict(initial_j=0.,final_j=rows[-1][9],work_j=math.fsum(r[6] for r in rows),
              network_loss_j=math.fsum(r[10] for r in rows),friction_loss_j=math.fsum(r[7] for r in rows),
              stick_steps=sum(r[5] for r in rows),peak_force_n=max(abs(r[4]) for r in rows))
    prev=[0.,0.]; pcm=[]
    for i,r in enumerate(rows):
        fade=min(1,i/96,(959-i)/479)
        pcm.extend(v*fade for v in prev)
        prev=r[2:4]
    peak=max(.95,max(map(abs,pcm))); pcm=[v*.95/peak for v in pcm]
    wavs=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,mode):
            return subprocess.run([str(exe),backend,str(TOOL),str(mode)],cwd=d,capture_output=True,text=True,timeout=180)
        for backend in ("run","interpret"):
            path=d/"bow.wav"; path.unlink(missing_ok=True)
            (d/"bow-audio.json").write_text(json.dumps(job))
            p=run(backend,-1); assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout); assert not path.exists()
            assert manifest==dict(schema="nex-bow-audio/1",sample_rate=48000,samples_per_channel=960,nodes=2)
            p=run(backend,0); assert p.returncode==0,p.stderr
            lines=p.stdout.splitlines(); assert len(lines)==2 and json.loads(lines[1])==manifest
            report=json.loads(lines[0])
            assert all(math.isclose(report[k],v,abs_tol=1e-12,rel_tol=1e-9) for k,v in want.items())
            with wave.open(str(path),"rb") as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,960)
                raw=w.readframes(960); assert len(raw)==3840 and any(raw)
                assert all(abs(got[0]-v*32767)<=1.01 for got,v in zip(struct.iter_unpack("<h",raw),pcm))
            wavs.append(path.read_bytes())
            for bad in (dict(job,samples=961),dict(job,observation_q15=[[32767,32767],[0,0]])):
                path.unlink(missing_ok=True); (d/"bow-audio.json").write_text(json.dumps(bad))
                p=run(backend,0); assert p.returncode!=0 and not path.exists()
        assert wavs[0]==wavs[1]
    print("PASS bow WAV: independent PCM and energy ledger, exact hosted route equality, 4 refusals")

if __name__=="__main__": main()
