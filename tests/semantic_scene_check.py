"""Exact scene pass geometry, rendering determinism and rejected preflight jobs."""
import argparse,json,pathlib,struct,subprocess,tempfile,zlib
from semantic_scene_oracle import frame
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/'tools/creator_scene.nex'
PREFIX=('frame','id','depth','normal','motion')
def rgb(path,w,h):
    data=path.read_bytes();assert data[:8]==b'\x89PNG\r\n\x1a\n'
    at=8;parts=[]
    while at<len(data):
        n=struct.unpack_from('>I',data,at)[0];tag=data[at+4:at+8];payload=data[at+8:at+8+n]
        assert zlib.crc32(tag+payload)&0xffffffff==struct.unpack_from('>I',data,at+8+n)[0]
        if tag==b'IHDR':assert struct.unpack('>IIBBBBB',payload)==(w,h,8,2,0,0,0)
        if tag==b'IDAT':parts.append(payload)
        at+=12+n
    raw=zlib.decompress(b''.join(parts));stride=w*3;assert len(raw)==(stride+1)*h
    prev=bytearray(stride);out=bytearray()
    for y in range(h):
        offset=y*(stride+1);f=raw[offset];row=bytearray(raw[offset+1:offset+1+stride]);assert f in range(5)
        for i in range(stride):
            a=row[i-3] if i>=3 else 0;b=prev[i];c=prev[i-3] if i>=3 else 0
            if f==1:v=a
            elif f==2:v=b
            elif f==3:v=(a+b)//2
            elif f==4:
                p=a+b-c;pa,pb,pc=abs(p-a),abs(p-b),abs(p-c);v=a if pa<=pb and pa<=pc else b if pb<=pc else c
            else:v=0
            row[i]=(row[i]+v)&255
        out.extend(row);prev=row
    return bytes(out)
def fixture():
    return dict(width=32,height=24,frames=3,fps=24,camera=[4500,2500,6500,3800,2500,6500,0,700,0,1500],objects=[[1,-1200,650,0,-400,650,0,650,850,130,80,450],[2,950,850,-450,950,850,-450,850,80,400,850,700],[3,0,350,1400,0,350,1400,350,900,680,150,350]],ground=[0,240,270,300],light=[-450,800,500,1350,230])
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    j=fixture();expected=[frame(j,i) for i in range(j['frames'])];w,h=j['width'],j['height'];n=j['frames']
    names=[f'{p}_{i:03}.png' for i in range(n) for p in PREFIX]
    bad=[dict(j,width=7),dict(j,frames=121),dict(j,fps=59),dict(j,camera=[0]*10),dict(j,objects=[j['objects'][0]]*2),dict(j,light=[0,0,0,1000,100]),dict(j,objects=[])]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[]
        def run(backend,mode,job):
            (d/'scene.json').write_text(json.dumps(job));return subprocess.run([str(exe),backend,str(TOOL),str(mode)],cwd=d,capture_output=True,text=True,timeout=180)
        for backend in ('run','interpret'):
            for p in d.glob('*.png'):p.unlink()
            p=run(backend,-1,j);assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout);assert manifest==dict(schema='nex-semantic-scene/1',width=w,height=h,frames=n,fps=24,passes=['beauty','id','depth','normal','motion']) and not list(d.glob('*.png'))
            p=run(backend,0,j);assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)==manifest and sorted(p.name for p in d.glob('*.png'))==sorted(names)
            for i in range(n):
                for k,prefix in enumerate(PREFIX):
                    got=rgb(d/f'{prefix}_{i:03}.png',w,h);want=expected[i][k]
                    assert got==want,(backend,i,prefix,sum(a!=b for a,b in zip(got,want)),max(abs(a-b) for a,b in zip(got,want)))
            routes.append([(d/name).read_bytes() for name in names])
            for p in d.glob('*.png'):p.unlink()
            p=run(backend,2,j);assert p.returncode==0,p.stderr
            assert sorted(p.name for p in d.glob('*.png'))==sorted(f'{p}_001.png' for p in PREFIX)
            assert [(d/f'{p}_001.png').read_bytes() for p in PREFIX]==routes[-1][5:10]
            for p in d.glob('*.png'):p.unlink()
            for invalid in bad:
                p=run(backend,0,invalid);assert p.returncode!=0 and not list(d.glob('*.png'))
        assert routes[0]==routes[1]
    print(f'PASS scene: {2*n*w*h} pixel locations, {2*n*w*h*5*3} channel values, {len(names)} exact PNGs across routes, {2*len(bad)} refusals')
if __name__=='__main__':main()
