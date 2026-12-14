"""Frozen held family study, with fixed policy parameters and full regional reporting."""
import argparse, json, pathlib, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT=pathlib.Path(__file__).resolve().parents[1]
POLICIES=[(0,0)]+[(m,b) for b in (500,1000) for m in range(1,6)]

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--jobs',type=int,default=1);ap.add_argument('--json',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True);assert 1<=a.jobs<=4
    jobs=[(f,v,m,b) for f in range(6) for v in range(3,6) for m,b in POLICIES]
    def measure(job):
        p=subprocess.run([str(exe),'run',str(ROOT/'tools/creator_texture_bench.nex'),*map(str,job)],capture_output=True,text=True,timeout=180);assert p.returncode==0,p.stderr
        vals=list(map(int,p.stdout.splitlines()));assert len(vals)==5 and vals[0]==324 and 0<=vals[1]<=108 and 0<=vals[3]<=324 and vals[2]>=0 and vals[4]>=0
        return job,vals
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:results=dict(pool.map(measure,jobs))
    totals=[]
    for m,b in POLICIES:
        rows=[results[f,v,m,b] for f in range(6) for v in range(3,6)];totals.append([m,b,*[sum(r[i] for r in rows) for i in range(5)]])
    for f in range(6):print('family',f,[[m,b,sum(results[f,v,m,b][2] for v in range(3,6))] for m,b in POLICIES])
    print('pooled [method,blend,channels,recovered,SSE,edge channels,edge SSE]',totals)
    assert [v[4] for v in totals]==[1213728,861893,762075,757705,910121,711435,1903022,1746995,1728118,824089,664039],totals
    if a.json:a.json.write_text(json.dumps([[*j,*v] for j,v in results.items()],indent=2)+'\n')
    print('PASS held texture family benchmark: 198 configurations; no default promotion')
if __name__=='__main__':main()
