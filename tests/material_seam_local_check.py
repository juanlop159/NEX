"""Run compact seam repair and calibration against independent numerical oracles."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from material_seam_local_oracle import fixture,endpoints,seam_metrics,detail_metrics,select,raster,detail_fixture

def close(a,b):
    assert len(a)==len(b)
    assert all(abs(x-y)<1e-10 for x,y in zip(a,b)),(a,b)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);base,fitted,train,cal,held,dc,dt,p,g=fixture()
    ep=endpoints(base,train,p);assert len(ep)==8
    best,trials=select(base,fitted,ep,cal,dc,p,g)
    assert best>0
    selected=dict(p,gain_q1000=p['gain_q1000']*best//4)
    seam=seam_metrics(base,fitted,ep,held,selected);detail=detail_metrics(base,fitted,ep,dt,selected,.25)
    assert seam[4]+seam[9]<seam[2]+seam[7]
    for off in (6,12):assert detail[off+4]==detail[off+2] and detail[off+5]==0
    assert detail[9]>detail[8]  # original global correction harms near-edge detail
    assert detail[54:72][5]==detail[54:72][11]==detail[54:72][17]==0
    names=('local-seam-material.png','local-seam-coverage.png','local-seam-level.png','local-seam-weight.png')
    routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);b=d/'material-residual-pyramid.json';f=d/'material-seam-cross-pyramid.json'
        b.write_text(json.dumps(dict(schema='nex-material-pyramid/1',levels=base)));f.write_text(json.dumps(dict(schema='nex-material-pyramid/1',levels=fitted)));frozen=(b.read_bytes(),f.read_bytes())
        for name,data in (('material-seams.json',train),('material-seams-calibration.json',cal),('material-seams-heldout.json',held),('material-calibration.json',dc),('material-heldout.json',dt),('local-seam-guard.json',g)):
            (d/name).write_text(json.dumps(data))
        pol=d/'local-seam-policy.json';cr=d/'local-seam-calibration.json';er=d/'local-seam-eval.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            for path in (cr,er,*(d/n for n in names)):path.unlink(missing_ok=True)
            pol.write_text(json.dumps(p))
            q=run(exe,route,'creator_material_seam_local_calibrate.nex',d,-1);assert q.returncode==0 and not cr.exists(),q.stderr
            q=run(exe,route,'creator_material_seam_local_calibrate.nex',d,0);assert q.returncode==0,q.stderr
            craw=cr.read_bytes();r=json.loads(craw)
            assert r['schema']=='nex-material-local-seam-calibration/1' and r['selected']==best and r['gain_q1000']==selected['gain_q1000']
            assert len(r['trials'])==5
            for got,want in zip(r['trials'],trials):close(got,want)
            pol.write_text(json.dumps(selected))
            q=run(exe,route,'creator_material_seam_local_eval.nex',d,-1,250);assert q.returncode==0 and not er.exists(),q.stderr
            q=run(exe,route,'creator_material_seam_local_eval.nex',d,0,250);assert q.returncode==0,q.stderr
            raw=er.read_bytes();report=json.loads(raw)
            assert report['schema']=='nex-material-local-seam-eval/1';close(report['seam'],seam);close(report['detail'],detail)
            q=run(exe,route,'creator_material_seam_local_render.nex',d,-1,1,32,8);assert q.returncode==0 and not any((d/n).exists() for n in names),q.stderr
            q=run(exe,route,'creator_material_seam_local_render.nex',d,0,1,32,8);assert q.returncode==0,q.stderr
            want=raster(base,fitted,ep,1,32,8,selected);pixels=tuple(read(d/n,32,8) for n in names)
            assert pixels[1:3]==want[1:3]
            for k in (0,3):assert all(abs(x-y)<=1 for x,y in zip(pixels[k],want[k]))
            assert any(pixels[3]) and all(pixels[3][3*(y*32+x)]==0 for y in range(8) for x in range(30))
            pngs=tuple((d/n).read_bytes() for n in names)
            # Missing calibration coverage forces no correction, not implicit acceptance.
            (d/'local-seam-guard.json').write_text(json.dumps(dict(g,min_points_per_group=1024)))
            pol.write_text(json.dumps(p));q=run(exe,route,'creator_material_seam_local_calibrate.nex',d,0)
            assert q.returncode==0 and json.loads(cr.read_bytes())['gain_q1000']==0,q.stderr
            (d/'local-seam-guard.json').write_text(json.dumps(g))
            # A wider blend changes the previously protected near-interior band.
            wide=dict(p,width_q1000=500)
            widebest,widetrials=select(base,fitted,ep,cal,dc,wide,g)
            assert widebest==0
            pol.write_text(json.dumps(wide))
            q=run(exe,route,'creator_material_seam_local_calibrate.nex',d,0);assert q.returncode==0,q.stderr
            assert json.loads(cr.read_bytes())['gain_q1000']==0
            pol.write_text(json.dumps(p))
            q=run(exe,route,'creator_material_seam_local_calibrate.nex',d,0);assert q.returncode==0 and cr.read_bytes()==craw,q.stderr
            pol.write_text(json.dumps(selected))
            invalid=json.loads(frozen[1]);invalid['levels'][0]['mass'][0]=1;f.write_text(json.dumps(invalid))
            for tool,args in (('creator_material_seam_local_eval.nex',(0,250)),('creator_material_seam_local_render.nex',(0,1,32,8)),('creator_material_seam_local_calibrate.nex',(0,))):
                q=run(exe,route,tool,d,*args);assert q.returncode!=0
            assert er.read_bytes()==raw and cr.read_bytes()==craw and tuple((d/n).read_bytes() for n in names)==pngs
            f.write_bytes(frozen[1]);pol.write_text(json.dumps(dict(p,width_q1000=0)))
            q=run(exe,route,'creator_material_seam_local_eval.nex',d,0,250);assert q.returncode!=0 and er.read_bytes()==raw
            assert (b.read_bytes(),f.read_bytes())==frozen;routes.append((craw,raw,pngs))
        if not a.route:assert routes[0]==routes[1]
    print('PASS local seams: compact support, exact protected detail, disjoint calibration, raster and malformed input')
    print('oracle selected gain',selected['gain_q1000'],'held seam',seam,'held detail',detail[:18])
if __name__=='__main__':main()
