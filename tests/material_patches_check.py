"""Check grid moments, separated charts, coverage, and checkpoint rejection."""
import argparse,json,pathlib,tempfile,math
from film_test_io import run,read
from material_patches_oracle import fit,render

def fixture():
    j=dict(side=5,charts=2,ids=[],xy_q1000=[],rgb_q1000=[],weight_q1000=[])
    for id in (1,2):
        for y in range(5):
            for x in range(5):
                if id==2 and x>=3 and y>=3:continue
                for k in range(2):
                    j['ids'].append(id);j['xy_q1000'].extend((x*500-1000,y*500-1000));j['rgb_q1000'].extend((153+140*x,101+157*y,701) if id==1 else (801,102+101*x,103+147*y));j['weight_q1000'].append(1000)
    # Off-grid, asymmetric weighted observations with different color test the moment fit.
    j['ids'] += [1,1];j['xy_q1000'] += [-625,-875,-625,-875];j['rgb_q1000'] += [100,200,300,900,800,700];j['weight_q1000'] += [250,750]
    return j

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True);j=fixture();expected=fit(j);routes=[];total=0;err=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);sample=d/'patch-samples.json';ck=d/'material-patches.json';names=('patch-material.png','patch-coverage.png')
        for b in ('run','interpret'):
            sample.write_text(json.dumps(j));ck.unlink(missing_ok=True)
            p=run(exe,b,'creator_material_patches_train.nex',d,-1);assert p.returncode==0 and not ck.exists(),p.stderr
            p=run(exe,b,'creator_material_patches_train.nex',d,0);assert p.returncode==0,p.stderr;raw=ck.read_bytes();m=json.loads(raw);assert m['schema']=='nex-material-patches/1' and m['count']==expected['count']
            for key in ('mass','rgb','variance'):
                err=max(err,max(abs(x-y) for x,y in zip(m[key],expected[key])));assert err<1e-12
            sample.unlink();files=[]
            for id,ma,co,va in ((1,1,1,1),(2,1,2,1),(1,1,2,.001),(2,3,1,1)):
                for name in names:(d/name).unlink(missing_ok=True)
                args=(id,16,12,int(ma*1000),co,round(va*1000000));p=run(exe,b,'creator_material_patches_render.nex',d,-1,*args);assert p.returncode==0 and not any((d/name).exists() for name in names),p.stderr
                p=run(exe,b,'creator_material_patches_render.nex',d,0,*args);assert p.returncode==0,p.stderr
                want=render(expected,id,16,12,ma,co,va);got=tuple(read(d/name,16,12) for name in names);assert got==want,(b,id,ma,co,va);files.append(tuple((d/name).read_bytes() for name in names));total+=sum(map(len,want))
                if id==2 and ma==1:assert 0<sum(want[1])<255*len(want[1])
            # Bad sample identity and corrupt checkpoint must refuse before overwriting existing files.
            sample.write_text(json.dumps(dict(j,ids=[3]+j['ids'][1:])));p=run(exe,b,'creator_material_patches_train.nex',d,0);assert p.returncode!=0 and ck.read_bytes()==raw
            for bad in (dict(m,count=[-1]+m['count'][1:]),dict(m,rgb=[]),dict(m,side=17)):
                ck.write_text(json.dumps(bad));p=run(exe,b,'creator_material_patches_render.nex',d,0,1,16,12,1000,1,1000000);assert p.returncode!=0 and tuple((d/name).read_bytes() for name in names)==files[-1]
            routes.append((raw,files))
        assert routes[0]==routes[1]
    print(f'PASS material patches: {total} independent RGB/coverage bytes, 8 exact PNG pairs, 8 refusals, moments error {err:.17g}')
if __name__=='__main__':main()
