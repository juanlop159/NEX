"""Validate generated geometry independently, including topology and signed volume."""
import argparse, collections, json, math, pathlib, subprocess, tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/'tools/creator_primitive_inspect.nex'
def cases():
    return [(0,[800,600],4,2,4),(1,[1000,800,600],8,12,0),(2,[600,1200,8],18,32,0),
            (3,[650,1400,12],14,24,0),(4,[[[300,0],[500,300],[450,700]],8],24,32,16),
            (5,[700,200,8,8],64,128,0),(6,[550,750,550,4,8],26,48,0),
            (7,[1500,900,3,2,[0,20,40,10,30,0,-20,50,100,-30,20,70]],12,12,10),
            (2,[1000,1500,32],66,128,0),(3,[400,700,3],5,6,0),
            (6,[500,600,400,2,3],5,6,0),(7,[300,500,1,1,[0,10,-10,40]],4,2,4)]
def invalid():
    return [(0,[0,600]),(1,[1000,800,9]),(2,[1000,1000,33]),(3,[500,500,2]),
            (4,[[[300,10],[500,0]],8]),(5,[200,200,8,8]),(5,[700,200,9,8]),
            (6,[500,10001,500,4,8]),(6,[500,500,500,10,10]),(7,[600,600,2,2,[0]*8]),(9,[])]
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def verify(values,n,f,boundary,kind):
    assert all(v==int(v) for v in values);values=list(map(int,values))
    assert values[:2]==[n,f] and len(values)==6+3*n+3*f
    vertices=list(zip(*[iter(values[6:6+3*n])]*3));faces=list(zip(*[iter(values[6+3*n:])]*3))
    edges=collections.defaultdict(list);volume6=0
    for a,b,c in faces:
        assert len({a,b,c})==3 and 0<=min(a,b,c)<=max(a,b,c)<n
        p,q,r=(vertices[j] for j in (a,b,c));normal=cross(sub(q,p),sub(r,p))
        assert sum(x*x for x in normal)>1
        volume6+=sum(x*y for x,y in zip(p,cross(q,r)))
        for u,v in ((a,b),(b,c),(c,a)):edges[tuple(sorted((u,v)))].append(u<v)
    topology=[sum(len(v)==1 for v in edges.values()),sum(len(v)==2 for v in edges.values()),
              sum(len(v)>2 for v in edges.values()),sum(len(v)==2 and v[0]==v[1] for v in edges.values())]
    assert values[2:6]==topology and topology[0]==boundary and topology[2:]==[0,0],(kind,topology)
    if boundary==0:
        assert volume6>0,(kind,volume6)
        assert n-len(edges)+f==(0 if kind==5 else 2)
    return n,f

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    good=cases();bad=invalid();totalv=totalf=0;outputs=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,kind,args):
            (d/'primitive.json').write_text(json.dumps(dict(kind=kind,args=args)))
            return subprocess.run([str(exe),backend,str(TOOL)],cwd=d,capture_output=True,text=True,timeout=60)
        for backend in ('run','interpret'):
            route=[]
            for kind,args,n,f,b in good:
                p=run(backend,kind,args);assert p.returncode==0,(kind,p.stderr)
                verify(list(map(float,p.stdout.splitlines())),n,f,b,kind)
                route.append(p.stdout);totalv+=n;totalf+=f
            for kind,args in bad:
                p=run(backend,kind,args);assert p.returncode!=0 and not p.stdout,(kind,p.stdout)
            outputs.append(route)
            print('PASS',backend,flush=True)
        assert outputs[0]==outputs[1]
    print(f'PASS primitives: {2*len(good)} runs, {totalv} vertices, {totalf} faces, {2*len(bad)} refusals, exact route parity')
if __name__=='__main__':main()
