"""Original weight roundtrip, independent RGB sampling and preflight refusal."""
import argparse,json,pathlib,tempfile
from ca_oracle import generate,color
from film_test_io import run,read,clear
JOB=dict(frames=3,width=8,height=8,steps=4,noise_seed=71,shift_q1000=350,speed_q1000=-450,fps=24,colors=[15,25,55,255,180,60])
NAMES=[f'frame_{i:03}.png' for i in range(3)]
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);job=d/'ca-scene.json';weights=d/'ca-weights.json';job.write_text(json.dumps(JOB))
        p=run(exe,'run','creator_ca_train.nex',d,-1,17,64);assert p.returncode==0 and not weights.exists()
        p=run(exe,'run','creator_ca_train.nex',d,0,17,64);assert p.returncode==0,p.stderr;raw=weights.read_bytes()
        w=sum(json.loads(raw)['weights'],[]);want=color(generate((3,8,8),w,71,.35,-.45,4),JOB['colors']);routes=[]
        for b in ('run','interpret'):
            clear(d,NAMES);p=run(exe,b,'creator_ca_render.nex',d,-1);assert p.returncode==0 and not list(d.glob('*.png'))
            p=run(exe,b,'creator_ca_render.nex',d,0);assert p.returncode==0,p.stderr
            assert b''.join(read(d/n,8,8) for n in NAMES)==want
            images=[(d/n).read_bytes() for n in NAMES];routes.append(images);clear(d,NAMES)
            p=run(exe,b,'creator_ca_render.nex',d,2);assert p.returncode==0,p.stderr
            assert sorted(x.name for x in d.glob('*.png'))==[NAMES[1]] and (d/NAMES[1]).read_bytes()==images[1];clear(d,NAMES)
            for j in (dict(JOB,fps=59),dict(JOB,width=17),dict(JOB,steps=1),dict(JOB,colors=[1]*5)):
                job.write_text(json.dumps(j));p=run(exe,b,'creator_ca_render.nex',d,0);assert p.returncode!=0 and not list(d.glob('*.png'))
            job.write_text(json.dumps(JOB));invalid=json.loads(raw);invalid['weights'][0].pop();weights.write_text(json.dumps(invalid))
            p=run(exe,b,'creator_ca_render.nex',d,0);assert p.returncode!=0 and not list(d.glob('*.png'));weights.write_bytes(raw)
        assert routes[0]==routes[1]
        print('PASS joint render: 1152 exact RGB values, three identical PNGs, exact preview and 10 refusals')
if __name__=='__main__':main()
