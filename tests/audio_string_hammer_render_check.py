"""Verify spatial hammer audio PCM and contact ledger against the independent oracle."""
import argparse,json,math,pathlib,tempfile
from audio_string_hammer_check import cases
from audio_string_hammer_oracle import trace
from audio_string_contact_oracle import contact_model
from audio_string_oracle import pickup,H
from audio_string_pcm import invoke,pcm_check,postprocess,ledger
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    job=dict(cases()[0][0],samples=480,pickups=[[230000,32767],[670000,32767]])
    del job["steps"]
    p,prev,q,*_=contact_model(job,job["hammer"][0]);n=p[0]
    values=trace(dict(job,steps=480));width=n+6
    rows=[values[i:i+width] for i in range(1,len(values),width)]
    picks=[(*pickup(n,pos),g/32767) for pos,g in job["pickups"]];obs=[]
    for row in rows:
        v=[(x-y)/H for x,y in zip(q,prev)]
        obs.append([(v[i]*(1-w)+v[i+1]*w)*g for i,w,g in picks]);prev,q=q,row[:n+1]
    pcm=postprocess(obs,480)
    want=dict(initial_j=values[0],final_j=rows[-1][-3],network_loss_j=math.fsum(r[-2] for r in rows),
        contact_loss_j=math.fsum(r[-1] for r in rows),peak_force_n=max(r[-4] for r in rows),
        impulse_ns=H*math.fsum(r[-4] for r in rows),active_steps=sum(r[-4]>0 for r in rows),
        hammer_final_velocity_m_s=(rows[-1][n+1]-rows[-2][n+1])/H)
    manifest=dict(schema="nex-string-hammer/1",sample_rate=48000,samples_per_channel=480,segments=16)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);path=d/"string-hammer.wav";wavs=[]
        for backend in ("run","interpret"):
            path.unlink(missing_ok=True)
            def run(mode,j):return invoke(exe,ROOT,d,"creator_string_hammer.nex",backend,mode,"string-hammer.json",j)
            proc=run(-1,job);assert proc.returncode==0,proc.stderr
            assert json.loads(proc.stdout)==manifest and not path.exists()
            proc=run(0,job);assert proc.returncode==0,proc.stderr
            report,meta=map(json.loads,proc.stdout.splitlines());assert meta==manifest
            ledger(report,want);wavs.append(pcm_check(path,480,pcm))
            for bad in (dict(job,hammer_initial=[10000,500000]),dict(job,samples=96000)):
                path.unlink(missing_ok=True);proc=run(0,bad);assert proc.returncode!=0 and not path.exists()
        assert wavs[0]==wavs[1]
    print("PASS distributed hammer WAV: independent PCM/ledger, exact route parity, 4 refusals")
if __name__=="__main__":main()
