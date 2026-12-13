"""Validate procedural and tiled material values against an independent oracle."""
import argparse,copy,json,math,pathlib,random,subprocess,tempfile
from procedural_texture_oracle import sample
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/'tools/creator_material_inspect.nex'
def fixture(extra=5):
    base=[200,300,500,550,250]; alt=[800,700,100]
    rows=[base]+[base+[kind,251]+alt for kind in range(1,7)]
    texels=[255,0,0,0,255,0,0,0,255,255,255,255,60,90,120,200,80,40]
    rows.extend(base+[7,503,axis,3,2,texels,filter] for axis in range(3) for filter in range(2))
    rows.append(base+[7,503,1,1,1,[17,63,219],1])
    rng=random.Random(5813);points=[]
    for i in range(len(rows)):
        points.extend([[i,137,-182,289,0,0,0,0],[i,1137,318,-711,1000,500,-1000,0],
                       [i,-753,193,413,0,0,0,0]])
        for _ in range(extra):points.append([i]+[rng.randrange(-5000,5001) for _ in range(6)]+[rng.randrange(-6284,6285)])
    return dict(materials=rows,samples=points)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--extended',action='store_true')
    args=ap.parse_args();exe=args.nex.resolve(strict=True)
    extra=29 if args.extended else 5;stride=(extra+3)*5
    job=fixture(extra);expected=[x for s in job['samples'] for x in sample(job['materials'][s[0]],s)]
    bad=[]
    for i,key,value in [(1,5,0),(1,6,0),(1,7,1001),(7,7,3),(7,8,65),(7,11,2),(7,10,[0,0,0]),(0,3,79)]:
        j=copy.deepcopy(job);j['materials'][i][key]=value;bad.append(j)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[];error=0.
        def run(b,j):
            (d/'material.json').write_text(json.dumps(j))
            return subprocess.run([str(exe),b,str(TOOL)],cwd=d,capture_output=True,text=True,timeout=180)
        for b in ('run','interpret'):
            p=run(b,job);assert p.returncode==0,p.stderr
            got=list(map(float,p.stdout.splitlines()));assert len(got)==len(expected)
            error=max(error,max(abs(a-b) for a,b in zip(got,expected)))
            assert all(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10) for a,b in zip(got,expected))
            assert all(0<=x<=1 for x in got)
            for i in range(len(job['materials'])):
                assert all(math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12) for x,y in zip(got[i*stride:i*stride+5],got[i*stride+5:i*stride+10]))
            routes.append(p.stdout)
            for j in bad:
                p=run(b,j);assert p.returncode!=0 and not p.stdout
            print('PASS',b,flush=True)
        assert routes[0]==routes[1]
    print(f'PASS materials: {len(job["materials"])} types/configurations, {2*len(job["samples"])} samples, {2*len(expected)} values, {2*len(bad)} refusals, max abs error {error:.17g}')
if __name__=='__main__':main()
