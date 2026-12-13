"""Independent material recovery, observation rejection, exact output preservation and causal tests."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from ra_oracle import restore

def fixture():
    w=h=3;t=4;ids=[];chart=[];gain=[];spec=[];rgb=[];obs=[];elig=[]
    for f in range(t):
        for i in range(9):
            id=1 if i<6 else 2;ids.append(id);chart.extend([-600+600*(i%3),-600+600*(i//3),0]);g=[700,150,400,850][f];s=[40,10,110,30][f];gain.append(g);spec.append(s)
            seen=f<2;obs.append(int(seen));elig.append(int(not seen))
            v=[.2+.05*(i%3),.4+.05*(i//3),.65] if id==1 else [.65,.25,.1]
            rgb.extend([round(255*((g*a+s)/1000)**.5) for a in v] if seen else [80,120,150])
    rgb[0]=255 # Saturated observation must never be used, and frame 1 is too dark.
    return dict(frames=t,height=h,width=w,ids=ids,chart_q1000=chart,gain_q1000=gain,spec_q1000=spec,method=2,radius_q1000=950,horizon=3,blend_q1000=1000),bytes(rgb),obs,elig

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    j,rgb,obs,elig=fixture();w=h=3;area=9;t=4;names=[f'{p}_{f:03}.png' for f in range(t) for p in ('frame','source','confidence','support','age')]
    cases=[dict(j,method=m) for m in range(4)]+[dict(j,blend_q1000=0),dict(j,horizon=1),dict(j,radius_q1000=10),dict(j,method=3,blend_q1000=500)]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[];total=0
        def inputs(data,observed=obs,eligible=elig):
            for f in range(t):
                a,b=f*area,(f+1)*area;write(d/f'candidate_{f:03}.png',w,h,data[3*a:3*b]);write(d/f'observed_{f:03}.png',w,h,gray([255*x for x in observed[a:b]]));write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in eligible[a:b]]))
        def invoke(b,m,case):
            (d/'appearance-memory.json').write_text(json.dumps(case));return run(exe,b,'creator_appearance_memory.nex',d,m)
        def clear():
            for n in names:(d/n).unlink(missing_ok=True)
        for b in ('run','interpret'):
            inputs(rgb);files=[]
            for case in cases:
                clear();want,src,conf,support,ages=restore(case,rgb,obs,elig)
                p=invoke(b,-1,case);assert p.returncode==0 and not any((d/n).exists() for n in names),p.stderr
                p=invoke(b,0,case);assert p.returncode==0,p.stderr
                assert json.loads(p.stdout)==dict(schema='nex-appearance-memory/1',selected=sum(elig),recovered=sum(x>0 for x in src),older=sum(x>1 for x in ages))
                for f in range(t):
                    a,z=f*area,(f+1)*area
                    for prefix,data in [('frame',want[3*a:3*z]),('source',depth(src[a:z])),('confidence',gray(conf[a:z])),('support',depth(support[a:z])),('age',gray(ages[a:z]))]:
                        assert read(d/f'{prefix}_{f:03}.png',w,h)==data,(b,case,prefix,f);total+=len(data)
                for i,s in enumerate(src):
                    if s:assert 1<s<=9 and obs[s-1] and (s-1)//area<i//area and j['ids'][s-1]==j['ids'][i]
                    if not elig[i]:assert want[3*i:3*i+3]==rgb[3*i:3*i+3]
                files.append([(d/n).read_bytes() for n in names])
            routes.append(files);clear();p=invoke(b,3,j);assert p.returncode==0,p.stderr
            assert all((d/n).read_bytes()==files[2][i] for i,n in enumerate(names) if n.endswith('_002.png')) and sum((d/n).exists() for n in names)==5;clear()
            # Future frame mutation cannot change earlier outputs.
            inputs(bytes(255-v if i//27==3 else v for i,v in enumerate(rgb)));p=invoke(b,0,j);assert p.returncode==0,p.stderr
            assert all((d/n).read_bytes()==files[2][i] for i,n in enumerate(names) if not n.endswith('_003.png'));clear();inputs(rgb)
            for bad in (dict(j,method=4),dict(j,horizon=0),dict(j,radius_q1000=0),dict(j,gain_q1000=[99]+j['gain_q1000'][1:]),dict(j,spec_q1000=[501]+j['spec_q1000'][1:]),dict(j,chart_q1000=j['chart_q1000'][:-1])):
                p=invoke(b,0,bad);assert p.returncode!=0 and not any((d/n).exists() for n in names)
            write(d/'eligible_000.png',w,h,gray([255]*area));p=invoke(b,0,j);assert p.returncode!=0 and not any((d/n).exists() for n in names)
        assert routes[0]==routes[1]
    print(f'PASS appearance memory: {total} independent channel comparisons, {len(cases)*len(names)} exact PNG pairs, 14 refusals, exact preview and causality')
if __name__=='__main__':main()
