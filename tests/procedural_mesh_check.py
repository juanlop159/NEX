"""Parametric scene vs independent explicit box/plane geometry, with material invariants."""
import argparse,copy,json,pathlib,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
PREFIX=('frame','id','depth','normal','motion')
def box(x,y,z,offset=0):
    a=x//2;b=z//2
    vertices=[-a,offset,-b,a,offset,-b,a,offset,b,-a,offset,b,-a,y+offset,-b,a,y+offset,-b,a,y+offset,b,-a,y+offset,b]
    quads=[(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0),(4,7,6,5),(0,1,2,3)]
    faces=[v for a,b,c,d in quads for v in (a,b,c,a,c,d)]
    return vertices,faces
def fixture():
    return dict(width=16,height=12,frames=2,fps=24,camera=[4000,2400,6000,3300,2400,6000,0,500,0,1600],
        materials=[[180,220,260,700,0,1,800,350,410,470],[850,430,100,220,900,3,200,300,140,40],[100,350,800,350,0,2,250,100,650,900]],
        primitives=[[1,0,0,0,0,0,0,0,0,[8000,8000],0,0],[2,-900,0,0,-400,0,0,1,1,[1100,1300,1100],0,1300],
        [3,1050,0,-450,1050,0,-450,2,8,[[1,[1000,350,1000],[1000,1000,1000],[0,0,0],0],[1,[500,900,500],[1000,1000,1000],[0,350,0],0]],0,400]],
        lights=[[-2200,4000,2200,1000,850,700,45000,0],[3000,2500,-1500,500,700,1000,17000,0]],ambient_q1000=180,exposure_q1000=1000,samples=1,ao_radius_mm=0)
def explicit(job):
    p=job['primitives'];a,b=box(1000,350,1000);c,d=box(500,900,500,350)
    parts=[([-4000,0,-4000,-4000,0,4000,4000,0,4000,4000,0,-4000],[0,1,2,0,2,3]),box(1100,1300,1100),(a+c,b+[i+8 for i in d])]
    j={k:v for k,v in job.items() if k!='primitives'}
    j['objects']=[row[:8]+list(g)+row[10:] for row,g in zip(p,parts)]
    return j
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    job=fixture();names=[f'{p}_{i:03}.png' for i in range(2) for p in PREFIX]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(b,tool,j,mode=0):
            for p in d.glob('*.png'):p.unlink()
            path='mesh.json' if tool=='creator_mesh.nex' else 'procedural-mesh.json'
            (d/path).write_text(json.dumps(j));p=subprocess.run([str(exe),b,str(ROOT/'tools'/tool),str(mode)],cwd=d,capture_output=True,text=True,timeout=180)
            return p,{x.name:x.read_bytes() for x in d.glob('*.png')}
        routes=[]
        for b in ('run','interpret'):
            p,out=run(b,'creator_procedural_mesh.nex',job,-1);assert p.returncode==0 and not out,p.stderr
            meta=json.loads(p.stdout);assert meta['schema']=='nex-procedural-mesh/1'
            p,out=run(b,'creator_procedural_mesh.nex',job);assert p.returncode==0,p.stderr
            assert sorted(out)==sorted(names) and json.loads(p.stdout)==meta;routes.append(out)
            p,direct=run(b,'creator_mesh.nex',explicit(job));assert p.returncode==0,p.stderr;assert direct==out
            for bad in (dict(job,primitives=[]),dict(job,objects=[])):
                p,out=run(b,'creator_procedural_mesh.nex',bad);assert p.returncode!=0 and not out
        assert routes[0]==routes[1]
        plain=dict(job,materials=[r[:5] for r in job['materials']]);p,out=run('run','creator_procedural_mesh.nex',plain)
        assert p.returncode==0,p.stderr
        assert any(out[k]!=v for k,v in routes[0].items() if k.startswith('frame'))
        assert all(out[k]==v for k,v in routes[0].items() if not k.startswith('frame'))
    print('PASS procedural scene: 10 exact PNGs across routes and explicit geometry, textures change beauty only, 4 refusals')
if __name__=='__main__':main()
