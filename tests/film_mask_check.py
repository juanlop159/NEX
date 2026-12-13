"""Check all Boolean mask modes, separable morphology and binary validation."""
import argparse,json,pathlib,tempfile
from film_test_io import write,read,gray,run,clear
from film_mask_oracle import combine,morph
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    w,h=7,5;a=[int(1<=i%w<=4 and 1<=i//w<=3) for i in range(w*h)];b=[int(i%w>=3) for i in range(w*h)]
    cases=[(op,r,d) for op in range(3) for r in (0,1,2) for d in (0,1)]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[]
        for name,data in [('mask-a.png',a),('mask-b.png',b)]:write(d/name,w,h,gray([255*x for x in data]))
        for backend in ('run','interpret'):
            files=[]
            for op,r,di in cases:
                clear(d,['mask.png']);expected=morph(combine(a,b,op),w,h,r,di)
                p=run(exe,backend,'creator_film_mask.nex',d,0,op,r,di);assert p.returncode==0,p.stderr
                assert json.loads(p.stdout)==dict(selected_pixels=sum(expected))
                assert read(d/'mask.png',w,h)==gray([255*x for x in expected]);files.append((d/'mask.png').read_bytes())
            routes.append(files);clear(d,['mask.png'])
            p=run(exe,backend,'creator_film_mask.nex',d,-1,0,1,1);assert p.returncode==0 and not (d/'mask.png').exists()
            for op,r,di in ((3,0,1),(0,9,1),(0,1,2)):
                p=run(exe,backend,'creator_film_mask.nex',d,0,op,r,di);assert p.returncode!=0 and not (d/'mask.png').exists()
            write(d/'mask-b.png',w,h,gray([128]*(w*h)));p=run(exe,backend,'creator_film_mask.nex',d,0,0,0,1)
            assert p.returncode!=0 and not (d/'mask.png').exists();write(d/'mask-b.png',w,h,gray([255*x for x in b]))
        assert routes[0]==routes[1]
    print(f'PASS film masks: {2*len(cases)} cases, {2*len(cases)*w*h} exact pixels, 8 refusals')
if __name__=='__main__':main()
