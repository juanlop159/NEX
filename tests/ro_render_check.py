"""Checkpoint and generation parity with independent RGB and visibility reference."""
import argparse,json,math,pathlib,tempfile
from film_test_io import run,read
from ro_oracle import scene,state,forward,rng
JOB=dict(frames=3,height=4,width=4,attention=1,training_seed=17,updates=4,temporal_q1000=1000,noise_seed=71,shift_q1000=350,speed_q1000=-450,steps=2,fps=24)
def expected(j,w):
    shape=(j['frames'],j['height'],j['width']);sc=scene(shape,j['shift_q1000']/1000,j['speed_q1000']/1000);z=rng(j['noise_seed'],len(sc[0]));dt=1/j['steps']
    for i in range(j['steps']):
        t=i*dt;v=forward(shape,state(z,t),sc[1],w,j['attention']);mid=[a+dt*b/2 for a,b in zip(z,v)];v=forward(shape,state(mid,t+dt/2),sc[1],w,j['attention']);z=[a+dt*b for a,b in zip(z,v)]
    area=shape[1]*shape[2];out={}
    for f in range(shape[0]):
        a,b=f*area,(f+1)*area
        def rgb(x):return bytes(math.floor(255*max(0,min(1,v))+.5) for v in x)
        def gray(x):return bytes(v for n in x for v in (n,n,n))
        for name,data in [('frame',rgb(z[3*a:3*b])),('target',rgb(sc[0][3*a:3*b])),('id',gray(sc[2][a:b])),('repair',gray([255*(v==0) for v in sc[5][a:b]])),('overlap',gray([255*v for v in sc[4][a:b]]))]:out[f'{name}_{f:03}.png']=data
    return out

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);job=d/'ro-job.json';ck=d/'ro-weights.json';routes=[]
        def clear():
            for p in d.glob('*.png'):p.unlink()
        for b in ('run','interpret'):
            ck.unlink(missing_ok=True);job.write_text(json.dumps(JOB));clear()
            p=run(exe,b,'creator_ro_train.nex',d,-1);assert p.returncode==0 and not ck.exists()
            p=run(exe,b,'creator_ro_train.nex',d,0);assert p.returncode==0,p.stderr;raw=ck.read_bytes();w=sum(json.loads(raw)['weights'],[]);assert len(w)==185
            want=expected(JOB,w);p=run(exe,b,'creator_ro_render.nex',d,-1);assert p.returncode==0 and not list(d.glob('*.png'))
            p=run(exe,b,'creator_ro_render.nex',d,0);assert p.returncode==0,p.stderr
            assert {p.name for p in d.glob('*.png')}==set(want)
            assert all(read(d/n,4,4)==v for n,v in want.items());images={n:(d/n).read_bytes() for n in want};routes.append((raw,images));clear()
            p=run(exe,b,'creator_ro_render.nex',d,2);assert p.returncode==0,p.stderr
            assert {p.name for p in d.glob('*.png')}=={n for n in want if n.endswith('_001.png')};assert all(p.read_bytes()==images[p.name] for p in d.glob('*.png'));clear()
            for bad in (dict(JOB,attention=2),dict(JOB,fps=59),dict(JOB,width=17),dict(JOB,temporal_q1000=4001)):
                job.write_text(json.dumps(bad));p=run(exe,b,'creator_ro_render.nex',d,0);assert p.returncode!=0 and not list(d.glob('*.png')) and ck.read_bytes()==raw
            job.write_text(json.dumps(JOB));broken=json.loads(raw);broken['weights'][0].pop();ck.write_text(json.dumps(broken));p=run(exe,b,'creator_ro_render.nex',d,0);assert p.returncode!=0 and not list(d.glob('*.png'))
        assert routes[0]==routes[1]
    print('PASS RGB render: 1440 channel values, 15 exact PNGs, exact training checkpoint and preview, 10 refusals')
if __name__=='__main__':main()
