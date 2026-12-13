"""Standalone forced distributed string PCM and exact route parity."""
import argparse,json,math,pathlib,tempfile
from audio_string_oracle import trace,plan,source,pickup,H
from audio_string_pcm import invoke,pcm_check,postprocess,ledger
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    job=dict(string=[650000,400,80000,16,1500],source=[0,5,100000],samples=480,
             pickups=[[230000,32767],[670000,32767]],pulses=[[20,12,340000,40]])
    p=plan(job["string"]);n,dx,m,t,l2,gamma=p;q=source(p,job["source"])
    prev=[0.]+[q[i]+l2*(q[i-1]-2*q[i]+q[i+1])/2 for i in range(1,n)]+[0.]
    values=trace(dict(job,steps=480),True);width=2*(n+1)+3
    rows=[values[i:i+width] for i in range(1,len(values),width)]
    picks=[(*pickup(n,pos),gain/32767) for pos,gain in job["pickups"]]
    observations=[]
    for row in rows:
        v=[(x-y)/H for x,y in zip(q,prev)]
        observations.append([(v[i]*(1-w)+v[i+1]*w)*g for i,w,g in picks])
        prev,q=q,row[n+1:2*(n+1)]
    pcm=postprocess(observations,480)
    want=dict(initial_j=values[0],final_j=rows[-1][-3],work_j=math.fsum(r[-2] for r in rows),loss_j=math.fsum(r[-1] for r in rows))
    manifest=dict(schema="nex-string-audio/1",sample_rate=48000,samples_per_channel=480,segments=16)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);path=d/"string.wav";wavs=[]
        for backend in ("run","interpret"):
            path.unlink(missing_ok=True)
            def run(mode,j):return invoke(exe,ROOT,d,"creator_string_audio.nex",backend,mode,"string-audio.json",j)
            p=run(-1,job);assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)==manifest and not path.exists()
            p=run(0,job);assert p.returncode==0,p.stderr
            report,meta=map(json.loads,p.stdout.splitlines());assert meta==manifest
            ledger(report,want);wavs.append(pcm_check(path,480,pcm))
            for invalid in (dict(job,pickups=[[1000001,32767],[0,0]]),dict(job,samples=1)):
                path.unlink(missing_ok=True);p=run(0,invalid);assert p.returncode!=0 and not path.exists()
        assert wavs[0]==wavs[1]
    print("PASS distributed string WAV: independent PCM/ledger, exact route parity, 4 refusals")
if __name__=="__main__":main()
