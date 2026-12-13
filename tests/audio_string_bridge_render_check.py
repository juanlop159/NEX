"""Verify coupled string/body stereo PCM and bridge ledger."""
import argparse,json,math,pathlib,tempfile
from audio_string_bridge_oracle import trace
from audio_string_oracle import plan,source,pickup,H
from audio_string_pcm import invoke,pcm_check,postprocess,ledger
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    job=dict(string=[650000,400,80000,16,1200],body=[18000,390000,2000],bridge=[750000,2000],
              source=[0,5,100000],body_nm=0,samples=480,pickups=[[230000,8191,24576],[670000,8191,24576]])
    p=plan(job["string"]);n,dx,m,t,l2,gamma=p;q=source(p,job["source"]);b=0.
    mass=job["body"][0]*1e-6;kb=mass*(math.tau*job["body"][1]*.001)**2
    i,w=pickup(n,job["bridge"][0]);k=job["bridge"][1];f=k*(b-q[i]*(1-w)-q[i+1]*w)
    prev=[0.]+[q[j]+l2*(q[j-1]-2*q[j]+q[j+1])/2 for j in range(1,n)]+[0.]
    prev[i]+=H**2*f*(1-w)/(2*m);prev[i+1]+=H**2*f*w/(2*m);old=b-H**2*(f+kb*b)/(2*mass)
    values=trace(dict(job,steps=480));width=n+5;rows=[values[i:i+width] for i in range(1,len(values),width)]
    picks=[(*pickup(n,pos),g/32767,h/32767) for pos,g,h in job["pickups"]]
    observations=[]
    for row in rows:
        v=[(x-y)/H for x,y in zip(q,prev)];bv=(b-old)/H
        observations.append([(v[i]*(1-w)+v[i+1]*w)*g+h*bv for i,w,g,h in picks])
        prev,q=q,row[:n+1];old,b=b,row[n+1]
    pcm=postprocess(observations,480)
    want=dict(initial_j=values[0],final_j=rows[-1][-2],loss_j=math.fsum(r[-1] for r in rows),
              peak_bridge_n=max(abs(r[-3]) for r in rows),body_energy_j=(mass*((b-old)/H)**2+kb*b*old)/2)
    manifest=dict(schema="nex-string-bridge/1",sample_rate=48000,samples_per_channel=480,segments=16)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);path=d/"string-bridge.wav";wavs=[]
        for backend in ("run","interpret"):
            path.unlink(missing_ok=True)
            def run(mode,j):return invoke(exe,ROOT,d,"creator_string_bridge.nex",backend,mode,"string-bridge.json",j)
            p=run(-1,job);assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)==manifest and not path.exists()
            p=run(0,job);assert p.returncode==0,p.stderr
            report,meta=map(json.loads,p.stdout.splitlines());assert meta==manifest
            ledger(report,want);wavs.append(pcm_check(path,480,pcm))
            for invalid in (dict(job,pickups=[[230000,32767,32767],[0,0,0]]),dict(job,bridge=[0,2000])):
                path.unlink(missing_ok=True);p=run(0,invalid);assert p.returncode!=0 and not path.exists()
        assert wavs[0]==wavs[1]
    print("PASS coupled string/body WAV: independent PCM/ledger, exact route parity, 4 refusals")
if __name__=="__main__":main()
