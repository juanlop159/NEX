"""Independent multi-resolution coverage, highest admitted level and malformed pyramid checks."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from material_patches_check import fixture
from material_patches_oracle import fit,render

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));ap.add_argument('--small',action='store_true');a=ap.parse_args();exe=a.nex.resolve(strict=True);j=fixture();sides=(3,5,9)
    if a.small:
        j=dict(side=3,charts=2,ids=[],xy_q1000=[],rgb_q1000=[],weight_q1000=[])
        for id in (1,2):
            for x,y in ((-1000,-1000),(1000,-1000),(-1000,1000),(1000,1000)):
                if id==2 and x==y==1000:continue
                for _ in range(2):
                    j['ids'].append(id);j['xy_q1000'].extend((x,y));j['rgb_q1000'].extend((200,400,700) if id==1 else (700,400,200));j['weight_q1000'].append(1000)
        sides=(2,3)
    want=[fit(dict(j,side=s)) for s in sides];routes=[];total=0;coverage=[]
    names=('pyramid-material.png','pyramid-coverage.png','pyramid-level.png');w,h=(4,4) if a.small else (16,12)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);sample=d/'patch-samples.json';ck=d/'material-pyramid.json'
        for b in ((a.route,) if a.route else ('run','interpret')):
            sample.write_text(json.dumps(j));ck.unlink(missing_ok=True)
            p=run(exe,b,'creator_material_pyramid_train.nex',d,-1,sides[0],len(sides));assert p.returncode==0 and not ck.exists(),p.stderr
            p=run(exe,b,'creator_material_pyramid_train.nex',d,0,sides[0],len(sides));assert p.returncode==0,p.stderr;raw=ck.read_bytes();m=json.loads(raw);assert m['schema']=='nex-material-pyramid/1' and len(m['levels'])==len(sides)
            for got,expected in zip(m['levels'],want):
                assert got['side']==expected['side'] and got['charts']==expected['charts'] and got['count']==expected['count']
                for key in ('mass','rgb','variance'):assert max(abs(a-b) for a,b in zip(got[key],expected[key]))<1e-12
            sample.unlink();files=[];counts=[]
            for id,mode in ((1,0),(1,1),(2,0),(2,1)):
                for name in names:(d/name).unlink(missing_ok=True)
                args=(id,w,h,1000,2,10000,mode);p=run(exe,b,'creator_material_pyramid_render.nex',d,-1,*args);assert p.returncode==0 and not any((d/name).exists() for name in names),p.stderr
                p=run(exe,b,'creator_material_pyramid_render.nex',d,0,*args);assert p.returncode==0,p.stderr
                rr=[render(level,id,w,h,1,2,.01) for level in want];rgb=[];mask=[];levels=[]
                for i in range(w*h):
                    k=next((k for k in (range(len(sides)-1,-1,-1) if mode else (len(sides)-1,)) if rr[k][1][3*i]),-1)
                    rgb.extend(rr[k][0][3*i:3*i+3] if k>=0 else (0,0,0));mask.extend([255*(k>=0)]*3);levels.extend([k+1]*3)
                expected=tuple(map(bytes,(rgb,mask,levels)));assert tuple(read(d/n,w,h) for n in names)==expected,(b,id,mode);total+=sum(map(len,expected));files.append(tuple((d/n).read_bytes() for n in names));counts.append(sum(v>0 for v in mask[::3]))
            assert counts[1]>counts[0] and counts[3]<w*h
            if not a.small:assert counts[3]>counts[2]
            for bad in (dict(m,levels=m['levels'][::-1]),dict(m,levels=m['levels'][:1]),dict(m,levels=[m['levels'][0],dict(m['levels'][1],charts=3),*m['levels'][2:]])):
                ck.write_text(json.dumps(bad));p=run(exe,b,'creator_material_pyramid_render.nex',d,0,2,w,h,1000,2,10000,1);assert p.returncode!=0 and tuple((d/n).read_bytes() for n in names)==files[-1]
            routes.append((raw,files));coverage.append(counts)
        if not a.route:assert routes[0]==routes[1] and coverage[0]==coverage[1]
    print(f'PASS pyramid: {total} independent output bytes, 12 PNGs per route, {3*len(routes)} refusals; strict/adaptive coverage {coverage[0]} of {w*h}')
if __name__=='__main__':main()
