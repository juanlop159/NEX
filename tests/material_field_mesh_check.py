"""Independent atlas bake fed to unchanged renderer; compare all geometric and beauty passes."""
import argparse,json,pathlib,tempfile,math
from film_test_io import run,clear
from texture_field_oracle import basis,predict,clamp
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    job=json.loads((ROOT/'examples/creator/mesh-transfer.json').read_text());job['frames']=2
    settings=dict(material_index=0,width=8,height=6,period_mm=2200,axis=0,filter=1,z_q1000=0)
    weights=[0.]*12;weights[0:4]=[.45,.2,.1,0];weights[4:8]=[.5,-.1,.15,0];weights[8:12]=[.3,.15,-.1,0]
    ck=dict(schema='nex-material-field/1',basis=0,ridge=.001,samples=12,weights=weights)
    tile=[math.floor(255*clamp(v)+.5) for y in range(6) for x in range(8) for v in predict(weights,basis(2*(x+.5)/8-1,2*(y+.5)/6-1,0,0))]
    names=[f'{p}_{f:03}.png' for f in range(2) for p in ('frame','id','depth','normal','motion')];routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);mesh=d/'mesh.json';policy=d/'material-tile.json';(d/'material-field.json').write_text(json.dumps(ck))
        for b in ('run','interpret'):
            mesh.write_text(json.dumps(job));policy.write_text(json.dumps(settings));clear(d,names)
            r=run(exe,b,'creator_material_field_mesh.nex',d,-1);assert r.returncode==0 and not any((d/k).exists() for k in names),r.stderr
            r=run(exe,b,'creator_material_field_mesh.nex',d,0);assert r.returncode==0,r.stderr;files=[(d/k).read_bytes() for k in names];clear(d,names)
            explicit=json.loads(json.dumps(job));explicit['materials'][0]=job['materials'][0][:5]+[7,2200,0,8,6,tile,1];mesh.write_text(json.dumps(explicit))
            r=run(exe,b,'creator_mesh.nex',d,0);assert r.returncode==0,r.stderr;assert files==[(d/k).read_bytes() for k in names];clear(d,names);mesh.write_text(json.dumps(job))
            r=run(exe,b,'creator_material_field_mesh.nex',d,2);assert r.returncode==0,r.stderr;assert sum((d/k).exists() for k in names)==5 and all((d/k).read_bytes()==v for k,v in zip(names,files) if k.endswith('_001.png'));clear(d,names)
            for bad in (dict(settings,width=65),dict(settings,material_index=2),dict(settings,period_mm=0)):
                policy.write_text(json.dumps(bad));r=run(exe,b,'creator_material_field_mesh.nex',d,0);assert r.returncode!=0 and not any((d/k).exists() for k in names)
            routes.append(files)
    assert routes[0]==routes[1]
    print('PASS material field mesh: 10 exact PNG pairs, independent atlas bake, unchanged renderer parity, exact preview, 6 refusals')
if __name__=='__main__':main()
