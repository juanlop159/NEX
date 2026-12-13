"""Verify one visibility selection is applied exactly to every semantic layer."""
import argparse,json,pathlib,tempfile
from film_test_io import write,read,gray,depth,run,clear
PASSES=('frame','id','depth','normal','motion')
OUT=('composite.png','composite-id.png','composite-depth.png','composite-normal.png','composite-motion.png')
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    w,h=6,4;n=w*h
    cases=[(0,0,0,0),(0,0,3,4000),(1,2000,0,0),(1,2000,2,1000),(1,1000,2,2000),(3,2000,2,2000),(2,2000,3,2000),(2,2000,2,2000)]*3
    ai,az,bi,bz=map(list,zip(*cases));select=[bool(b and (not a or (z2,b)<(z1,a))) for a,z1,b,z2 in cases]
    def color(k):return bytes((i*17+k*23)%256 for i in range(3*n))
    a=[color(1),gray(ai),depth(az),color(2),color(3)];b=[color(4),gray(bi),depth(bz),color(5),color(6)]
    want=[b''.join((y if select[i] else x)[3*i:3*i+3] for i in range(n)) for x,y in zip(a,b)]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[]
        for prefix,data in [('a',a),('b',b)]:
            for name,rgb in zip(PASSES,data):write(d/f'{prefix}-{name}.png',w,h,rgb)
        for backend in ('run','interpret'):
            clear(d,OUT);p=run(exe,backend,'creator_film_composite.nex',d,-1);assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout);assert manifest==dict(schema='nex-film-composite/1',a_pixels=n-sum(select),b_pixels=sum(select))
            assert not any((d/name).exists() for name in OUT)
            p=run(exe,backend,'creator_film_composite.nex',d,0);assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)==manifest and [read(d/name,w,h) for name in OUT]==want
            routes.append([(d/name).read_bytes() for name in OUT]);clear(d,OUT)
            write(d/'b-depth.png',w,h,depth([0]*n));p=run(exe,backend,'creator_film_composite.nex',d,0)
            assert p.returncode!=0 and not any((d/name).exists() for name in OUT)
            write(d/'b-depth.png',w,h,b[2]);write(d/'b-normal.png',1,1,[0,0,0]);p=run(exe,backend,'creator_film_composite.nex',d,0)
            assert p.returncode!=0 and not any((d/name).exists() for name in OUT);write(d/'b-normal.png',w,h,b[3])
        assert routes[0]==routes[1]
    print(f'PASS film composite: {2*n*5*3} exact channel values, 5 identical PNGs, 4 refusals')
if __name__=='__main__':main()
