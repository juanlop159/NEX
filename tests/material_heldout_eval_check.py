"""Held points: separate numerical coverage, common support and fallback-only error."""
import argparse
import json
import math
import pathlib
import tempfile
from film_test_io import run
from material_patches_oracle import fit,hats

def color(chart,x,y):
    # Bounded, quantized analytic textures; chart 2 includes a sharp edge.
    if chart==1:
        return [round(500+180*math.sin(3*x)*math.cos(2*y)),round(450+200*y),round(400+150*x)]
    return [150 if x<0 else 850,round(500+250*y),round(500-150*x)]

def fixture():
    train=dict(side=3,charts=2,ids=[],xy_q1000=[],rgb_q1000=[],weight_q1000=[])
    held=dict(schema='nex-material-heldout/1',ids=[],xy_q1000=[],rgb_q1000=[])
    for chart in (1,2):
        for y in range(-1000,1001,250):
            for x in range(-1000,1001,250):
                if (x%500 or y%500) and not (x<=0 and y<=0):
                    continue
                if chart==2 and x>=500 and y>=500:
                    continue
                for _ in range(2):
                    train['ids'].append(chart)
                    train['xy_q1000'].extend((x,y))
                    train['rgb_q1000'].extend(color(chart,x/1000,y/1000))
                    train['weight_q1000'].append(1000)
        for y in (-875,-375,125,625):
            for x in (-875,-375,125,625):
                held['ids'].append(chart)
                held['xy_q1000'].extend((x,y))
                held['rgb_q1000'].extend(color(chart,x/1000,y/1000))
    assert not set(zip(train['ids'],zip(*[iter(train['xy_q1000'])]*2))) & set(zip(held['ids'],zip(*[iter(held['xy_q1000'])]*2)))
    return train,held

def point(m,chart,x,y,mass,count,var):
    s=m['side']
    rows=[((chart-1)*s*s+k,a) for k,a in enumerate(hats(s,x,y)) if a>0]
    if not all(m['mass'][k]>=mass and m['count'][k]>=count and m['variance'][k]<=var for k,a in rows):
        return None
    return [math.fsum(a*m['rgb'][3*k+c] for k,a in rows) for c in range(3)]

def oracle(models,held,mass,count,var):
    out=[0.0]*21
    for i,chart in enumerate(held['ids']):
        x,y=[v/1000 for v in held['xy_q1000'][2*i:2*i+2]]
        target=[v/1000 for v in held['rgb_q1000'][3*i:3*i+3]]
        preds=[point(m,chart,x,y,mass,count,var) for m in models]
        f=preds[-1]
        a=next((p for p in reversed(preds) if p is not None),None)
        def sse(p):
            return math.fsum((v-t)**2 for v,t in zip(p,target))
        for o in (0,7*chart):
            out[o]+=1
            if f is not None:
                out[o+1]+=1;out[o+3]+=sse(f);out[o+6]+=sse(a)
            if a is not None:
                out[o+2]+=1;out[o+4]+=sse(a)
                if f is None:out[o+5]+=sse(a)
    return out

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);train,held=fixture()
    models=[fit(dict(train,side=s)) for s in (3,5,9)]
    reports=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);sample=d/'patch-samples.json';ck=d/'material-pyramid.json';obs=d/'material-heldout.json';report=d/'material-heldout-report.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            sample.write_text(json.dumps(train));obs.write_text(json.dumps(held))
            p=run(exe,route,'creator_material_pyramid_train.nex',d,0,3,3);assert p.returncode==0,p.stderr
            frozen=ck.read_bytes();sample.unlink();route_reports=[]
            for mass,count,var in ((100,1,1000000),(1000,2,100000),(1024000,1024,0)):
                report.unlink(missing_ok=True)
                args=(mass,count,var)
                p=run(exe,route,'creator_material_heldout_eval.nex',d,-1,*args);assert p.returncode==0 and not report.exists(),p.stderr
                p=run(exe,route,'creator_material_heldout_eval.nex',d,0,*args);assert p.returncode==0,p.stderr
                raw=report.read_bytes();j=json.loads(raw);expected=oracle(models,held,mass/1000,count,var/1000000)
                assert j['schema']=='nex-material-heldout-report/1' and j['charts']==2
                m=j['metrics'];assert len(m)==len(expected)
                assert all(abs(x-y)<1e-12 for x,y in zip(m,expected)),(route,args,m,expected)
                for o in (0,7,14):
                    n,f,ad,ef,ea,extra,common=m[o:o+7]
                    assert 0<=f<=ad<=n and abs(ef-common)<1e-12 and abs(ea-ef-extra)<1e-12
                if mass==100:assert 0<m[1]<m[2]
                if mass==1024000:assert m[1:]==expected[1:] and m[2]==0
                assert ck.read_bytes()==frozen;route_reports.append(raw)
            for bad in (dict(held,ids=[3]+held['ids'][1:]),dict(held,xy_q1000=[1001]+held['xy_q1000'][1:]),dict(held,rgb_q1000=[-1]+held['rgb_q1000'][1:])):
                obs.write_text(json.dumps(bad));p=run(exe,route,'creator_material_heldout_eval.nex',d,0,100,1,1000000)
                assert p.returncode!=0 and report.read_bytes()==route_reports[-1] and ck.read_bytes()==frozen
            reports.append(route_reports)
        if not a.route:assert reports[0]==reports[1]
    print('PASS heldout metrics: 32 disjoint points, three gates per route, chart and aggregate SSE, immutable checkpoints')
if __name__=='__main__':main()
