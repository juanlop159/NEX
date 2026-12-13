"""Full parameter/input adjoints and held-condition joint-flow evaluation."""
import argparse,math,pathlib,tempfile
from ca_oracle import gradient,input_gradient,generate,conditions,target,mse
from film_test_io import run

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);err=0.;count=0
        for tool,argv,want in [('creator_ca_probe.nex',(0,),gradient()),('creator_ca_input_probe.nex',(),input_gradient())]:
            outputs=[]
            for b in ('run','interpret'):
                p=run(exe,b,tool,d,*argv);assert p.returncode==0,p.stderr;got=list(map(float,p.stdout.splitlines()));assert len(got)==len(want)
                err=max(err,max(abs(a-b) for a,b in zip(got,want)));assert err<1e-8;count+=len(got);outputs.append(p.stdout)
            assert outputs[0]==outputs[1]
        a=run(exe,'run','creator_ca_probe.nex',d,1,4);b=run(exe,'interpret','creator_ca_probe.nex',d,1,4)
        assert a.returncode==b.returncode==0 and a.stdout==b.stdout
        p=run(exe,'run','creator_ca_probe.nex',d,1,64);assert p.returncode==0,p.stderr
        vals=list(map(float,p.stdout.splitlines()));assert len(vals)==99 and vals[1]<.4*vals[0]
        shape=(3,3,3);y=target(conditions(shape,.35,-.45));want=mse(generate(shape,vals[2:],71,.35,-.45,4),y)
        assert abs(vals[1]-want)<1e-12
        print(f'PASS joint flow: {count} gradient values, max discrepancy {err:.17g}, 4-update exact parity, held error {vals[0]:.17g} -> {vals[1]:.17g}')
if __name__=='__main__':main()
