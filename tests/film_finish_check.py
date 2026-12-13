"""Validate neutral identity, individual effects, combined grade and invalid preflight."""
import argparse,json,pathlib,tempfile
from film_test_io import write,read,gray,depth,run,clear
from film_finish_oracle import finish

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    w,h=9,7;n=w*h;rgb=bytes((i*23+17)%256 for i in range(3*n))
    ids=[0 if i%w==0 else 1 if i%w<5 else 2 for i in range(n)]
    z=[0 if j==0 else 3000+100*(i//w) if j==1 else 7200+50*(i//w) for i,j in enumerate(ids)]
    neutral=dict(grade=[1000]*6,focus=[3300,5000,0],bloom=[700,0,0],vignette=0,grain=[0,42])
    cases=[neutral,dict(neutral,focus=[3300,3000,3]),dict(neutral,grade=[1250,1150,700,1150,1000,850]),
           dict(neutral,bloom=[550,2,500]),dict(neutral,vignette=800),dict(neutral,grain=[10,123]),
           dict(neutral,grade=[1100,1150,1050,1080,1000,940],focus=[6500,3500,2],bloom=[620,2,450],vignette=230,grain=[3,123])]
    bad=[dict(neutral,grade=[1000]*5),dict(neutral,focus=[3300,0,0]),dict(neutral,bloom=[700,9,0]),dict(neutral,vignette=1001),dict(neutral,grain=[33,0])]
    expected=[finish(rgb,ids,z,w,h,j) for j in cases];assert expected[0]==rgb and all(x!=rgb for x in expected[1:])
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[]
        for name,data in [('frame.png',rgb),('id.png',gray(ids)),('depth.png',depth(z))]:write(d/name,w,h,data)
        for backend in ('run','interpret'):
            outputs=[]
            for j,want in zip(cases,expected):
                clear(d,['finished.png']);(d/'finish.json').write_text(json.dumps(j))
                p=run(exe,backend,'creator_film_finish.nex',d,-1);assert p.returncode==0 and not (d/'finished.png').exists(),p.stderr
                manifest=json.loads(p.stdout);assert manifest==dict(schema='nex-film-finish/1',width=w,height=h)
                p=run(exe,backend,'creator_film_finish.nex',d,0);assert p.returncode==0,p.stderr
                actual=read(d/'finished.png',w,h);assert actual==want,(backend,j,max(abs(a-b) for a,b in zip(actual,want)))
                outputs.append((d/'finished.png').read_bytes())
            routes.append(outputs);clear(d,['finished.png'])
            for j in bad:
                (d/'finish.json').write_text(json.dumps(j));p=run(exe,backend,'creator_film_finish.nex',d,0)
                assert p.returncode!=0 and not (d/'finished.png').exists()
            (d/'finish.json').write_text(json.dumps(neutral));write(d/'depth.png',w,h,depth([0]*n))
            p=run(exe,backend,'creator_film_finish.nex',d,0);assert p.returncode!=0 and not (d/'finished.png').exists();write(d/'depth.png',w,h,depth(z))
        assert routes[0]==routes[1]
    print(f'PASS film finishing: {2*len(cases)} renders, {2*len(cases)*n*3} exact channel values, neutral exact, 12 refusals')
if __name__=='__main__':main()
