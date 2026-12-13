"""Verify both spatial bow audio modes against independent PCM and energy ledgers."""
import argparse,json,math,pathlib,tempfile
from audio_string_bow_oracle import trace
from audio_string_bow_check import cases
from audio_string_contact_oracle import contact_model
from audio_string_oracle import pickup,H
from audio_string_pcm import invoke,pcm_check,postprocess,ledger
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    base=dict(cases()[0][0],samples=480,pickups=[[230000,32767],[670000,32767]],bow=[[160,100000,1000,8000],[160,0,0,8000],[160,-100000,1000,8000]])
    del base["steps"]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);path=d/"string-bow.wav"
        for k in (0,100000):
            job=dict(base,bristle_N_m=k)
            p,prev,q,*_=contact_model(job,job["position"]);n=p[0]
            values=trace(dict(job,steps=480),k>0);width=n+1+(8 if k else 7)
            rows=[values[i:i+width] for i in range(1,len(values),width)]
            picks=[(*pickup(n,pos),g/32767) for pos,g in job["pickups"]];obs=[]
            for row in rows:
                v=[(x-y)/H for x,y in zip(q,prev)]
                obs.append([(v[i]*(1-w)+v[i+1]*w)*g for i,w,g in picks]);prev,q=q,row[:n+1]
            pcm=postprocess(obs,480)
            if k:
                want=dict(initial_j=values[0],final_j=rows[-1][-1],work_j=math.fsum(r[-5] for r in rows),
                    network_loss_j=math.fsum(r[-2] for r in rows),friction_loss_j=math.fsum(r[-4] for r in rows),
                    numerical_loss_j=math.fsum(r[-3] for r in rows),stick_steps=sum(r[-6] for r in rows),
                    peak_force_n=max(abs(r[-7]) for r in rows),stored_contact_j=k*rows[-1][-8]**2/2)
            else:
                want=dict(initial_j=values[0],final_j=rows[-1][-1],work_j=math.fsum(r[-5] for r in rows),
                    network_loss_j=math.fsum(r[-3] for r in rows),friction_loss_j=math.fsum(r[-4] for r in rows),
                    numerical_loss_j=0.,stick_steps=sum(r[-6] for r in rows),peak_force_n=max(abs(r[-7]) for r in rows),stored_contact_j=0.)
            manifest=dict(schema="nex-string-bow/1",sample_rate=48000,samples_per_channel=480,bristle_N_m=k);wavs=[]
            for backend in ("run","interpret"):
                path.unlink(missing_ok=True)
                def run(mode,j):return invoke(exe,ROOT,d,"creator_string_bow.nex",backend,mode,"string-bow.json",j)
                proc=run(-1,job);assert proc.returncode==0,proc.stderr
                assert json.loads(proc.stdout)==manifest and not path.exists()
                proc=run(0,job);assert proc.returncode==0,proc.stderr
                report,meta=map(json.loads,proc.stdout.splitlines());assert meta==manifest
                ledger(report,want);wavs.append(pcm_check(path,480,pcm))
                for bad in (dict(job,samples=481),dict(job,bristle_N_m=99)):
                    path.unlink(missing_ok=True);proc=run(0,bad);assert proc.returncode!=0 and not path.exists()
            assert wavs[0]==wavs[1]
    print("PASS ideal/compliant distributed bow WAV: independent PCM/ledger, exact route parity, 8 refusals")
if __name__=="__main__":main()
