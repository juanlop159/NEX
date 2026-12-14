"""Independent RGB material regression, portable checkpoint and resolution-changing evaluation."""
import argparse,json,math,pathlib,tempfile
from film_test_io import run,read
from texture_field_oracle import basis,fit,predict,clamp

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[];count=0;err=0.
        for route in ('run','interpret'):
            sample=d/'material-samples.json';ck=d/'material-field.json';img=d/'material.png';ck.unlink(missing_ok=True);img.unlink(missing_ok=True)
            p=run(exe,route,'creator_material_field_fixture.nex',d,6);assert p.returncode==0,p.stderr;j=json.loads(sample.read_text());raw=sample.read_bytes();assert len(j['weight_q1000'])==36
            r=run(exe,route,'creator_material_field_train.nex',d,-1);assert r.returncode==0 and not ck.exists(),r.stderr
            r=run(exe,route,'creator_material_field_train.nex',d,0);assert r.returncode==0,r.stderr;k=json.loads(ck.read_text());state=ck.read_bytes()
            points=list(zip(*[iter(a/1000 for a in j['chart_q1000'])]*3));colors=list(zip(*[iter(a/1000 for a in j['albedo_q1000'])]*3));w=fit([basis(*p,2) for p in points],colors,[1]*36,.0001);assert len(k['weights'])==len(w)==66
            err=max(err,max(abs(a-b) for a,b in zip(w,k['weights'])));assert err<1e-8;count+=len(w)
            r=run(exe,route,'creator_material_field_render.nex',d,-1,16,12,0);assert r.returncode==0 and not img.exists(),r.stderr
            r=run(exe,route,'creator_material_field_render.nex',d,0,16,12,0);assert r.returncode==0,r.stderr
            rgb=bytes(math.floor(255*clamp(v)+.5) for y in range(12) for x in range(16) for v in predict(w,basis(2*(x+.5)/16-1,2*(y+.5)/12-1,0,2)))
            assert read(img,16,12)==rgb;count+=len(rgb);image=img.read_bytes();img.unlink();sample.unlink()
            r=run(exe,route,'creator_material_field_render.nex',d,0,16,12,0);assert r.returncode==0 and img.read_bytes()==image;img.unlink()
            routes.append((raw,state,image));sample.write_bytes(raw)
            for bad in (dict(j,basis=3),dict(j,weight_q1000=[0]+j['weight_q1000'][1:]),dict(j,albedo_q1000=[1001]+j['albedo_q1000'][1:])):
                sample.write_text(json.dumps(bad));r=run(exe,route,'creator_material_field_train.nex',d,0);assert r.returncode!=0 and ck.read_bytes()==state
            for bad in (dict(k,weights=[]),dict(k,samples=1)):
                ck.write_text(json.dumps(bad));r=run(exe,route,'creator_material_field_render.nex',d,0,16,12,0);assert r.returncode!=0 and not img.exists()
        assert routes[0]==routes[1]
    print(f'PASS material field: {count} independent values, max coefficient difference {err:.17g}, identical checkpoint and PNG, 10 refusals, render without samples')
if __name__=='__main__':main()
