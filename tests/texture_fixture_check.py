"""Exported fixture parity and independence of inference from evaluation files."""
import argparse,hashlib,json,pathlib,tempfile
from film_test_io import run,read,depth
from texture_memory_oracle import restore

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        routes=[];w=h=6;t=5;area=w*h
        policy=dict(radius_q1000=450,horizon=4,blend_q1000=1000,method=4,threshold_q1000=180)
        for backend in ('run','interpret'):
            d=pathlib.Path(tmp)/backend;d.mkdir();p=run(exe,backend,'creator_texture_fixture.nex',d,4,3);assert p.returncode==0,p.stderr
            names=sorted(x.name for x in d.iterdir());assert len(names)==21
            exports=[(k,(d/k).read_bytes()) for k in names];j=json.loads((d/'mesh-transfer.json').read_text());assert j['width']==w and j['height']==h and j['frames']==t
            rgb=b''.join(read(d/f'candidate_{f:03}.png',w,h) for f in range(t));obs=[v//255 for f in range(t) for v in read(d/f'observed_{f:03}.png',w,h)[::3]];elig=[v//255 for f in range(t) for v in read(d/f'eligible_{f:03}.png',w,h)[::3]]
            assert sum(obs)==72 and sum(elig)==108 and not any(a*b for a,b in zip(obs,elig))
            target=b''.join(read(d/f'target_{f:03}.png',w,h) for f in range(t));assert target!=rgb
            for f in range(t):(d/f'target_{f:03}.png').unlink()
            (d/'texture-policy.json').write_text(json.dumps(policy));p=run(exe,backend,'creator_texture_memory.nex',d,0);assert p.returncode==0,p.stderr
            want=restore(j,rgb,obs,elig,policy);assert json.loads(p.stdout)['recovered']==sum(x>0 for x in want[1]);files=[]
            for f in range(t):
                a,b=f*area,(f+1)*area;data=[want[0][3*a:3*b]]+[depth(v[a:b]) for v in want[1:]]
                for prefix,v in zip(('frame','source','support','variance','radius','method'),data):
                    k=d/f'{prefix}_{f:03}.png';assert read(k,w,h)==v;files.append(k.read_bytes())
            assert not list(d.glob('target_*.png'));routes.append((exports,files))
        assert routes[0]==routes[1]
        print('PASS texture fixture: 21 exact exported files, 30 exact restored PNG pairs, 6480 channel comparisons, targets removed before restoration')
        print('restored bundle SHA256',hashlib.sha256(b''.join(routes[0][1])).hexdigest())
if __name__=='__main__':main()
