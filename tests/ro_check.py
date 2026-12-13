"""Check independent scene geometry and joint RGB weighted-flow derivatives."""
import argparse, pathlib,tempfile,math
from film_test_io import run
from ro_oracle import scene,gradient

def main():
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    sc=scene((5,8,8),.35,-.45);want=[]
    for i in range(320):want.extend((sc[2][i],sc[3][i],sc[4][i],sc[5][i],*sc[0][3*i:3*i+3],*sc[1][4*i:4*i+4]))
    cases=[('creator_ro_scene_probe.nex',(),want)]+[('creator_ro_grad_probe.nex',(m,),gradient(m)) for m in range(3)]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);count=0;maxerr=0.
        for tool,args,expected in cases:
            route=[]
            for b in ('run','interpret'):
                p=run(exe,b,tool,d,*args);assert p.returncode==0,p.stderr
                actual=list(map(float,p.stdout.splitlines()));assert len(actual)==len(expected)
                err=max(abs(a-b) for a,b in zip(actual,expected));assert err<1e-8,(tool,args,err)
                maxerr=max(maxerr,err);count+=len(actual);route.append(p.stdout)
            assert route[0]==route[1]
        print(f'PASS RGB occlusion: {count} values, max error {maxerr:.17g}, exact route parity')
        print(f'fixture overlap {sum(sc[4])}; history {sum(j>0 for j in sc[5])}; missing {sum(j==0 for j in sc[5][64:])}')
if __name__=='__main__':main()
