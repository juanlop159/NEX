"""Frozen held-phase texture-field benchmark. Report failure modes, not only successful fits."""
import argparse,concurrent.futures,itertools,json,pathlib,subprocess
ROOT=pathlib.Path(__file__).resolve().parents[1]
EXPECTED=[882767,1930232,901670,1979434,1066358,2253610,1084532,1051470]

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--jobs',type=int,default=1);ap.add_argument('--json',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True);assert 1<=args.jobs<=4
    jobs=list(itertools.product(range(6),range(3,6),range(4),(500,1000)))
    def measure(j):
        p=subprocess.run([str(exe),'run',str(ROOT/'tools/creator_texture_field_bench.nex'),*map(str,j),'1000'],capture_output=True,text=True,timeout=180);assert p.returncode==0,p.stderr
        v=list(map(int,p.stdout.splitlines()));assert len(v)==5 and v[0]==324 and 0<=v[1]<=108 and min(v)>=0;return [*j,*v]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:rows=list(pool.map(measure,jobs))
    totals=[]
    for m in range(4):
        for b in (500,1000):
            a=[r for r in rows if r[2:4]==[m,b]];s=[sum(r[i] for r in a) for i in range(4,9)];totals.append(s[3]);assert s[0]==5832 and s[2]==1213728;print(m,b,s,flush=True)
    assert totals==EXPECTED,totals
    if args.json:args.json.write_text(json.dumps(rows,indent=2)+'\n')
    print('PASS 144 held texture-field configurations; no default promotion')
if __name__=='__main__':main()
