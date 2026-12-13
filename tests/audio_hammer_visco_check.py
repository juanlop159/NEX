"""Viscoelastic contact regression, zero-damping parity and PCM verification."""
import argparse
import json
import math
import pathlib
import struct
import subprocess
import tempfile
import wave
from audio_hammer_check import fixtures,pcm_reference
from audio_hammer_visco_oracle import trace_visco
from audio_hammer_oracle import trace

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/audio_hammer_visco_probe.nex"
ELASTIC=ROOT/"tests/audio_hammer_probe.nex"
TOOL=ROOT/"tools/creator_hammer_visco.nex"

def cases():
    base,elastic,_=fixtures()
    good=[dict(j,contact_damping_micro_Ns_m=[0,500000,5000000,100000000][i%4])
          for i,j in enumerate(elastic)]
    good.extend(dict(base,contact_damping_micro_Ns_m=c) for c in (500000,5000000,100000000))
    bad=[dict(base,contact_damping_micro_Ns_m=c) for c in (-1,100000001,1.5)]
    return base,good,bad

def strip_heat(values,n):
    width=2*n+6
    return [v for i,v in enumerate(values) if i%width!=width-1]

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path); args=ap.parse_args()
    base,good,bad=cases()
    expected=[trace_visco(j,j["steps"])[0] for j in good]
    for j,want in zip(good,expected):
        if j["contact_damping_micro_Ns_m"]==0:
            elastic,_=trace(j,j["steps"])
            assert strip_heat(want,len(j["nodes"]))==elastic
    for j in good[-3:]:
        _,report=trace_visco(j,j["steps"]); assert report[3]>0
    for j in bad:
        try: trace_visco(j,j["steps"])
        except AssertionError: continue
        raise AssertionError("invalid damping admitted")
    print(f"PASS host visco hammer: {len(good)} trajectories, {sum(j['steps'] for j in good)} steps, {len(bad)} refusals")
    if args.nex is None: return
    exe=args.nex.resolve(strict=True)
    wavs=[]; max_abs=0.
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        audio=dict(base,samples=2400,observation_q15=[[32767,0],[0,32767]],contact_damping_micro_Ns_m=500000)
        del audio["steps"]
        values,report=trace_visco(audio,2400); pcm=pcm_reference(audio,strip_heat(values,2))
        for backend in ("run","interpret"):
            for j,want in zip(good,expected):
                (d/"hammer-visco-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode==0,p.stderr
                got=list(map(float,p.stdout.splitlines())); assert len(got)==len(want)
                assert all(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-9) for a,b in zip(got,want))
                max_abs=max(max_abs,max(abs(a-b) for a,b in zip(got,want)))
                if j["contact_damping_micro_Ns_m"]==0:
                    (d/"hammer-probe.json").write_text(json.dumps(j))
                    q=run(backend,ELASTIC); assert q.returncode==0,q.stderr
                    assert strip_heat(p.stdout.splitlines(),len(j["nodes"]))==q.stdout.splitlines()
            for j in bad:
                (d/"hammer-visco-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode!=0 and not p.stdout
            path=d/"hammer-visco.wav"; path.unlink(missing_ok=True)
            (d/"hammer-visco.json").write_text(json.dumps(audio))
            p=run(backend,TOOL,-1); assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout); assert not path.exists()
            assert manifest==dict(schema="nex-hammer-visco/1",sample_rate=48000,samples_per_channel=2400,contact_damping_micro_Ns_m=500000)
            p=run(backend,TOOL,0); assert p.returncode==0,p.stderr
            lines=p.stdout.splitlines(); assert len(lines)==2 and json.loads(lines[1])==manifest
            got=json.loads(lines[0])
            keys=("initial_j","final_j","network_loss_j","contact_loss_j","peak_force_n","impulse_ns","active_steps","hammer_final_velocity_m_s")
            assert all(math.isclose(got[k],v,abs_tol=1e-10,rel_tol=1e-9) for k,v in zip(keys,report))
            with wave.open(str(path),"rb") as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,2400)
                raw=w.readframes(2400); assert len(raw)==9600 and any(raw); wavs.append(raw)
                assert all(abs(v[0]-x*32767)<=1.01 for v,x in zip(struct.iter_unpack("<h",raw),pcm))
        assert wavs[0]==wavs[1]
    print(f"PASS NEX visco hammer: {2*sum(j['steps'] for j in good)} trajectory steps, max absolute difference {max_abs:.3g}, exact zero-damping and hosted PCM parity")

if __name__=="__main__": main()
