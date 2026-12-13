"""End-to-end adapter and restoration on generated-style input, without target images."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from rm_oracle import restore
JOB=dict(frames=5,height=8,width=8,shift_q1000=350,speed_q1000=-450)
POLICY=dict(observed_frames=[0,2],method=3,radius_q1000=450,horizon=4,blend_q1000=500)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    w=h=8;area=w*h;t=5;n=t*area;rgb=bytes((17*i+13*(i//192))%256 for i in range(3*n));routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        for backend in ('run','interpret'):
            d=pathlib.Path(tmp)/backend;d.mkdir();(d/'ro-job.json').write_text(json.dumps(JOB));policy=d/'memory-policy.json';policy.write_text(json.dumps(POLICY))
            names=[f'frame_{f:03}.png' for f in range(t)];prepared=['surface-memory.json']+[f'{p}_{f:03}.png' for f in range(t) for p in ('candidate','observed','eligible')]
            for f,name in enumerate(names):write(d/name,w,h,rgb[3*f*area:3*(f+1)*area])
            original=[(d/k).read_bytes() for k in names]
            p=run(exe,backend,'creator_ro_memory_prepare.nex',d,-1);assert p.returncode==0 and not any((d/k).exists() for k in prepared),p.stderr
            for invalid in (dict(POLICY,observed_frames=[0,0]),dict(POLICY,observed_frames=[5]),dict(POLICY,blend_q1000=1001)):
                policy.write_text(json.dumps(invalid));p=run(exe,backend,'creator_ro_memory_prepare.nex',d,0);assert p.returncode!=0 and not any((d/k).exists() for k in prepared)
            policy.write_text(json.dumps(POLICY));p=run(exe,backend,'creator_ro_memory_prepare.nex',d,0);assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)['selected']==61 and [(d/k).read_bytes() for k in names]==original
            j=json.loads((d/'surface-memory.json').read_text());assert len(j['ids'])==n and len(j['uv_q1000'])==2*n
            assert b''.join(read(d/f'candidate_{f:03}.png',w,h) for f in range(t))==rgb
            obs=[v//255 for f in range(t) for v in read(d/f'observed_{f:03}.png',w,h)[::3]];elig=[v//255 for f in range(t) for v in read(d/f'eligible_{f:03}.png',w,h)[::3]]
            assert obs==[int(i//area in (0,2)) for i in range(n)] and sum(elig)==61 and not any(x*y for x,y in zip(obs,elig))
            want,src,method,age=restore(j,rgb,obs,elig);p=run(exe,backend,'creator_surface_memory.nex',d,0);assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)==dict(schema='nex-surface-memory/1',selected=61,recovered=53,older=35,fitted=34)
            for f in range(t):
                a,b=f*area,(f+1)*area
                for prefix,data in [('frame',want[3*a:3*b]),('source',depth(src[a:b])),('method',gray(method[a:b])),('age',gray(age[a:b]))]:assert read(d/f'{prefix}_{f:03}.png',w,h)==data
            allnames=prepared+[f'{p}_{f:03}.png' for f in range(t) for p in ('frame','source','method','age')];routes.append([(d/k).read_bytes() for k in allnames])
        assert routes[0]==routes[1]
    print('PASS RGB memory adapter: 36 exact files, 7680 independent output channels, 6 invalid policies, no target files read')
if __name__=='__main__':main()
