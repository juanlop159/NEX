"""Verify history retention, repair-mask expansion and linear-light blending."""
import argparse,json,math,pathlib,tempfile
from film_test_io import write,read,gray,run,clear
from film_mask_oracle import morph
OUT=('resolved.png','expanded-repair.png')
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    w,h=7,5;n=w*h;old=bytes((i*11+47)%256 for i in range(3*n));fresh=bytes(255-x for x in old)
    mask=[int(i in (0,17,23)) for i in range(n)];cases=[(r,a) for r in (0,1,2) for a in (0,500,1000)]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[]
        write(d/'transported.png',w,h,old);write(d/'fresh.png',w,h,fresh);write(d/'repair.png',w,h,gray([255*x for x in mask]))
        for backend in ('run','interpret'):
            result=[]
            for r,a in cases:
                clear(d,OUT);expanded=morph(mask,w,h,r,1);keep=a/1000
                expected=bytes(y if expanded[i//3] else math.floor(math.sqrt(keep*x*x+(1-keep)*y*y)+.5) for i,(x,y) in enumerate(zip(old,fresh)))
                p=run(exe,backend,'creator_film_repair.nex',d,-1,r,a);assert p.returncode==0 and not any((d/name).exists() for name in OUT)
                manifest=json.loads(p.stdout);assert manifest==dict(schema='nex-film-repair/1',retained_pixels=n-sum(expanded),repair_pixels=sum(expanded))
                p=run(exe,backend,'creator_film_repair.nex',d,0,r,a);assert p.returncode==0,p.stderr
                assert json.loads(p.stdout)==manifest and read(d/OUT[0],w,h)==expected and read(d/OUT[1],w,h)==gray([255*x for x in expanded])
                result.append([(d/name).read_bytes() for name in OUT])
            routes.append(result);clear(d,OUT)
            for r,a in ((9,1000),(1,1001)):
                p=run(exe,backend,'creator_film_repair.nex',d,0,r,a);assert p.returncode!=0 and not any((d/name).exists() for name in OUT)
        assert routes[0]==routes[1]
    print(f'PASS film repair: {2*len(cases)} cases, {2*len(cases)*n*6} exact channel values, 4 refusals')
if __name__=='__main__':main()
