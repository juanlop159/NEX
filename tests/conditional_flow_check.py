"""Original flow gradient, sampling, checkpoint and control regression."""
import argparse,json,math,pathlib,subprocess,tempfile
from conditional_flow_oracle import initial,finite_difference,error,frame
from film_test_io import read
ROOT=pathlib.Path(__file__).resolve().parents[1]
NAMES=[f'frame_{i:03}.png' for i in range(3)]
JOB=dict(training_seed=17,updates=300,noise_seed=71,side=8,integration_steps=2,frames=3,fps=24,time_start_q1000=-500,time_end_q1000=500,shift_q1000=350,palette_q1000=-450)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[];maxerr=0.;gref=finite_difference()
        def invoke(b,t,*args):return subprocess.run([str(exe),b,str(ROOT/'tools'/t),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        def clear():
            for n in NAMES:(d/n).unlink(missing_ok=True)
        def job(j): (d/'flow-scene.json').write_text(json.dumps(j))
        for b in ('run','interpret'):
            clear();(d/'flow-weights.json').unlink(missing_ok=True);job(JOB)
            p=invoke(b,'creator_flow_gradient.nex');assert p.returncode==0,p.stderr
            g=list(map(float,p.stdout.splitlines()));assert len(g)==147
            maxerr=max(maxerr,max(abs(x-y) for x,y in zip(g,gref)));assert maxerr<1e-8
            p=invoke(b,'creator_conditional_flow.nex',0,17,300,8,2);assert p.returncode==0,p.stderr
            vals=list(map(float,p.stdout.splitlines()));assert len(vals)==149;w=vals[2:]
            assert vals[1]<.7*vals[0]
            assert math.isclose(vals[0],error(initial(17),2),abs_tol=1e-12)
            assert math.isclose(vals[1],error(w,2),abs_tol=1e-12)
            assert all(read(d/n,8,8)==frame(w,8,t,.35,-.45,71,2) for n,t in zip(NAMES,(-.5,0,.5)))
            images=[(d/n).read_bytes() for n in NAMES];assert len(set(images))==3
            clear();p=invoke(b,'creator_flow_train.nex',-1);assert p.returncode==0 and not (d/'flow-weights.json').exists()
            p=invoke(b,'creator_flow_train.nex',0);assert p.returncode==0,p.stderr
            checkpoint=(d/'flow-weights.json').read_bytes();assert json.loads(checkpoint)['weights']==w
            p=invoke(b,'creator_flow_render.nex',-1);assert p.returncode==0 and not list(d.glob('*.png'))
            p=invoke(b,'creator_flow_render.nex',2);assert p.returncode==0,p.stderr
            assert sorted(x.name for x in d.glob('*.png'))==[NAMES[1]] and (d/NAMES[1]).read_bytes()==images[1]
            clear();p=invoke(b,'creator_flow_render.nex',0);assert p.returncode==0,p.stderr
            assert [(d/n).read_bytes() for n in NAMES]==images
            routes.append((vals,checkpoint,images));clear()
            for changed in (dict(JOB,palette_q1000=850),dict(JOB,shift_q1000=-850)):
                job(changed);p=invoke(b,'creator_flow_render.nex',2);assert p.returncode==0,p.stderr
                assert (d/NAMES[1]).read_bytes()!=images[1]
                assert read(d/NAMES[1],8,8)==frame(w,8,0,changed['shift_q1000']/1000,changed['palette_q1000']/1000,71,2);clear()
            for bad in (dict(JOB,fps=59),dict(JOB,side=33),dict(JOB,frames=13),dict(JOB,training_seed=18)):
                job(bad);p=invoke(b,'creator_flow_render.nex',0);assert p.returncode!=0 and not list(d.glob('*.png'))
            job(JOB);bad=json.loads(checkpoint);bad['weights'].pop();(d/'flow-weights.json').write_text(json.dumps(bad))
            p=invoke(b,'creator_flow_render.nex',0);assert p.returncode!=0 and not list(d.glob('*.png'))
            print('PASS',b,flush=True)
        assert routes[0]==routes[1]
    print(f'PASS original conditional flow: 294 gradient values, max error {maxerr:.17g}, 147 exact weights, three exact PNGs and 10 refusals')
if __name__=='__main__':main()
