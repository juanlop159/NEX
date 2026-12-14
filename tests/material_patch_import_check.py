"""Verify trusted capture admission, per-face projections and provenance consistency."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from material_patches_oracle import fit

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    plan=dict(side=3,before_frame=3,horizon=2,charts=[[1,2,0],[2,1,2],[3,1,1]]);samples=[];metas=[];want=dict(side=3,charts=3,ids=[],xy_q1000=[],rgb_q1000=[],weight_q1000=[]);sources=[]
    for i,(id,face,axis) in enumerate(plan['charts']):
        pts=[(-900,-800,700),(-600,200,-300),(400,700,300),(800,-900,-600),(0,0,0),(300,100,-100)]
        rgb=[v for j in range(6) for v in (100+200*i,200+40*j,800-100*i)];wt=[500,750,1000,500,750,1000];src=[1+i*10+j for j in range(6)]
        samples.append(dict(basis=0,ridge_q1000000=1000,chart_q1000=[v for p in pts for v in p],albedo_q1000=rgb,weight_q1000=wt));metas.append(dict(schema='nex-material-capture/1',object_id=id,face=face,before_frame=3,horizon=2,sources=src))
        want['ids'] += [i+1]*6;want['xy_q1000'] += [v for p in pts for v in ((p[0],p[1]) if axis==0 else (p[0],p[2]) if axis==1 else (p[1],p[2]))];want['rgb_q1000'] += rgb;want['weight_q1000'] += wt;sources+=src
    expectedmap=dict(schema='nex-material-chart-map/1',before_frame=3,horizon=2,charts=plan['charts'],sample_sources=sources);routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);pol=d/'patch-import.json';names=('patch-samples.json','patch-chart-map.json')
        def inputs():
            pol.write_text(json.dumps(plan))
            for i,(s,m) in enumerate(zip(samples,metas)):
                (d/f'capture_{i:03}-samples.json').write_text(json.dumps(s));(d/f'capture_{i:03}-provenance.json').write_text(json.dumps(m))
        for b in ('run','interpret'):
            inputs()
            for n in names:(d/n).unlink(missing_ok=True)
            p=run(exe,b,'creator_material_patch_import.nex',d,-1);assert p.returncode==0 and not any((d/n).exists() for n in names),p.stderr
            p=run(exe,b,'creator_material_patch_import.nex',d,0);assert p.returncode==0,p.stderr;raw=tuple((d/n).read_bytes() for n in names);assert tuple(map(json.loads,raw))==(want,expectedmap)
            p=run(exe,b,'creator_material_patches_train.nex',d,0);assert p.returncode==0,p.stderr;ck=(d/'material-patches.json').read_bytes();m=json.loads(ck);oracle=fit(want)
            assert m['count']==oracle['count']
            for k in ('mass','rgb','variance'):assert max(abs(a-b) for a,b in zip(m[k],oracle[k]))<1e-12
            for bad in (dict(plan,before_frame=2),dict(plan,charts=[[1,2,0],[1,2,1]]),dict(plan,charts=[[1,2,3]])):
                pol.write_text(json.dumps(bad));p=run(exe,b,'creator_material_patch_import.nex',d,0);assert p.returncode!=0 and tuple((d/n).read_bytes() for n in names)==raw
            inputs();m=dict(metas[1],sources=metas[0]['sources']);(d/'capture_001-provenance.json').write_text(json.dumps(m));p=run(exe,b,'creator_material_patch_import.nex',d,0);assert p.returncode!=0 and tuple((d/n).read_bytes() for n in names)==raw
            routes.append((raw,ck))
        assert routes[0]==routes[1]
    print('PASS capture import: 18 samples, three face projections, exact provenance/checkpoints, 8 refusals')
if __name__=='__main__':main()
