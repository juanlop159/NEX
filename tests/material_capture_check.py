"""Verify capture provenance, inverse RGB, independent fit, future invariance and checkpoint reuse."""
import argparse,json,math,pathlib,tempfile
from film_test_io import run,read,write,gray
from texture_field_check import fixture
from texture_field_oracle import basis,fit,predict,clamp
from mesh_transfer_check import inverse

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    j,rgb,obs,elig=fixture();w,h,t=j['width'],j['height'],j['frames'];area=w*h
    policy=dict(object_id=1,face=1,before_frame=2,horizon=2,basis=0,ridge_q1000000=1000)
    sources=[];chart=[];colors=[];weights=[]
    for i in range(2*area):
        if not obs[i] or (j['ids'][i],j['faces'][i])!=(1,1):continue
        vals=[inverse(j['curves'][9*i+3*c:9*i+3*c+3],rgb[3*i+c],j['exposure']) for c in range(3)]
        if not all(ok for _,ok in vals):continue
        sources.append(i+1);chart.extend(math.floor(1000*v+.5) for v in j['chart'][3*i:3*i+3]);colors.extend(math.floor(1000*v+.5) for v,_ in vals);weights.append(math.floor(1000/(2-i//area)+.5))
    want=fit([basis(*p,0) for p in zip(*[iter(v/1000 for v in chart)]*3)],list(zip(*[iter(v/1000 for v in colors)]*3)),[v/1000 for v in weights],.001)
    names=('material-samples.json','material-field.json','material-capture.json');routes=[];err=0.
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);(d/'mesh-transfer.json').write_text(json.dumps(j));pol=d/'material-capture-policy.json'
        def inputs(data,seen,eligible):
            for f in range(t):
                a,z=f*area,(f+1)*area;write(d/f'candidate_{f:03}.png',w,h,data[3*a:3*z]);write(d/f'observed_{f:03}.png',w,h,gray([255*v for v in seen[a:z]]));write(d/f'eligible_{f:03}.png',w,h,gray([255*v for v in eligible[a:z]]))
        for b in ('run','interpret'):
            inputs(rgb,obs,elig);pol.write_text(json.dumps(policy))
            for k in names:(d/k).unlink(missing_ok=True)
            p=run(exe,b,'creator_material_capture.nex',d,-1);assert p.returncode==0 and not any((d/k).exists() for k in names),p.stderr
            p=run(exe,b,'creator_material_capture.nex',d,0);assert p.returncode==0,p.stderr;raw=[(d/k).read_bytes() for k in names];s,ck,meta=map(json.loads,raw)
            assert s==dict(basis=0,ridge_q1000000=1000,chart_q1000=chart,albedo_q1000=colors,weight_q1000=weights)
            assert meta==dict(schema='nex-material-capture/1',object_id=1,face=1,before_frame=2,horizon=2,sources=sources)
            assert ck['samples']==len(sources) and len(ck['weights'])==12;err=max(err,max(abs(x-y) for x,y in zip(ck['weights'],want)));assert err<1e-9
            p=run(exe,b,'creator_material_field_train.nex',d,0);assert p.returncode==0 and (d/names[1]).read_bytes()==raw[1],p.stderr
            changed=bytes(255-v if i>=6*area else v for i,v in enumerate(rgb));inputs(changed,obs[:2*area]+[1]*(2*area),elig[:2*area]+[0]*(2*area))
            p=run(exe,b,'creator_material_capture.nex',d,0);assert p.returncode==0 and [(d/k).read_bytes() for k in names]==raw,p.stderr
            for bad in (dict(policy,object_id=2),dict(policy,before_frame=0),dict(policy,face=3),dict(policy,basis=3)):
                pol.write_text(json.dumps(bad));p=run(exe,b,'creator_material_capture.nex',d,0);assert p.returncode!=0 and [(d/k).read_bytes() for k in names]==raw
            p=run(exe,b,'creator_material_field_render.nex',d,0,8,6,0);assert p.returncode==0,p.stderr
            expected=bytes(math.floor(255*clamp(v)+.5) for y in range(6) for x in range(8) for v in predict(want,basis(2*(x+.5)/8-1,2*(y+.5)/6-1,0,0)))
            assert read(d/'material.png',8,6)==expected;routes.append((raw,(d/'material.png').read_bytes()))
        assert routes[0]==routes[1]
    print(f'PASS capture: {len(sources)} historical samples, 24 coefficients, 288 RGB bytes, max error {err:.17g}, 8 refusals, exact checkpoints and atlas parity')
if __name__=='__main__':main()
