"""Run the real NEX seam fit and compare against the independent dense oracle."""
import argparse,copy,json,math,pathlib,tempfile
from film_test_io import run,read
from material_seam_oracle import fixtures,solve,held_eval,detail_eval,raster

def close(a,b):
    assert len(a)==len(b)
    assert all(abs(x-y)<1e-10 for x,y in zip(a,b)),(a,b)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);base,train,held,detail=fixtures()
    steps=8;strength=4;rate=.5
    fitted,history,active=zip(*(solve(m,train,steps,rate,strength) for m in base))
    assert list(active)==[4,4,2],active
    for l in history:
        assert all(y<=x+1e-12 for x,y in zip(l[::3],l[3::3]))
        assert l[-1]<l[2]
    expected=held_eval(base,fitted,held)
    assert expected[1]==expected[5]==2 and expected[0]==4
    truth=detail_eval(base,fitted,detail)
    assert fitted[2]['rgb'][2*9*9*3:]==base[2]['rgb'][2*9*9*3:]
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);src=d/'material-residual-pyramid.json';seams=d/'material-seams.json';hold=d/'material-seams-heldout.json';observed=d/'material-heldout.json'
        dst=d/'material-seam-pyramid.json';report=d/'material-seam-report.json';ev=d/'material-seam-eval.json';de=d/'material-seam-detail.json'
        names=('seam-material.png','seam-coverage.png','seam-level.png')
        src.write_text(json.dumps(dict(schema='nex-material-pyramid/1',levels=base)));original=src.read_bytes()
        hold.write_text(json.dumps(held));observed.write_text(json.dumps(detail))
        for route in ((a.route,) if a.route else ('run','interpret')):
            for p in (dst,report,ev,de,*(d/name for name in names)):p.unlink(missing_ok=True)
            seams.write_text(json.dumps(train))
            p=run(exe,route,'creator_material_seam_fit.nex',d,-1,steps,500,4000,100,1,1000000)
            assert p.returncode==0 and not dst.exists() and not report.exists(),p.stderr
            p=run(exe,route,'creator_material_seam_fit.nex',d,0,0,500,4000,100,1,1000000);assert p.returncode==0,p.stderr
            zero=dst.read_bytes();assert json.loads(zero)['levels']==base
            p=run(exe,route,'creator_material_seam_fit.nex',d,0,steps,500,0,100,1,1000000);assert p.returncode==0,p.stderr
            assert dst.read_bytes()==zero
            p=run(exe,route,'creator_material_seam_fit.nex',d,0,steps,500,4000,1024000,1024,0);assert p.returncode==0,p.stderr
            assert dst.read_bytes()==zero and json.loads(report.read_bytes())['active']==[0,0,0]
            p=run(exe,route,'creator_material_seam_fit.nex',d,0,steps,500,4000,100,1,1000000);assert p.returncode==0,p.stderr
            raw=dst.read_bytes();rr=report.read_bytes();actual=json.loads(raw);log=json.loads(rr)
            assert actual['schema']=='nex-material-pyramid/1' and log['schema']=='nex-material-seam-report/1'
            assert log['active']==list(active) and log['steps']==steps and log['pairs']==4
            assert len(actual['levels'])==len(base)==len(log['history'])
            for m,w,h,k in zip(actual['levels'],fitted,log['history'],history):
                for key in ('side','charts','mass','count','variance'):assert m[key]==w[key]
                close(m['rgb'],w['rgb']);close(h,k)
                n=m['side']**2*3
                assert m['rgb'][2*n:]==w['rgb'][2*n:]
            seams.unlink()
            for tool,path,oracle in (('creator_material_seam_eval.nex',ev,expected),('creator_material_seam_detail.nex',de,truth)):
                p=run(exe,route,tool,d,-1,100,1,1000000);assert p.returncode==0 and not path.exists(),p.stderr
                p=run(exe,route,tool,d,0,100,1,1000000);assert p.returncode==0,p.stderr
                close(json.loads(path.read_bytes())['metrics'],oracle)
            er=ev.read_bytes();dr=de.read_bytes()
            args=(2,8,8,100,1,1000000,1)
            p=run(exe,route,'creator_material_seam_render.nex',d,-1,*args);assert p.returncode==0 and not any((d/name).exists() for name in names),p.stderr
            p=run(exe,route,'creator_material_seam_render.nex',d,0,*args);assert p.returncode==0,p.stderr
            actual=tuple(read(d/name,8,8) for name in names);want=raster(fitted,2,8,8)
            assert actual[1:]==want[1:] and all(abs(x-y)<=1 for x,y in zip(actual[0],want[0]))
            pngs=tuple((d/name).read_bytes() for name in names)
            bads=(dict(train,ids=[1,1]+train['ids'][2:]),dict(train,xy_q1000=[0,0]+train['xy_q1000'][2:]),dict(train,weight_q1000=[0]+train['weight_q1000'][1:]))
            for bad in bads:
                seams.write_text(json.dumps(bad))
                p=run(exe,route,'creator_material_seam_fit.nex',d,0,steps,500,4000,100,1,1000000)
                assert p.returncode!=0 and dst.read_bytes()==raw and report.read_bytes()==rr
            bad=json.loads(raw);bad['levels'][0]['mass'][0]=1;dst.write_text(json.dumps(bad))
            for tool,path,old in (('creator_material_seam_eval.nex',ev,er),('creator_material_seam_detail.nex',de,dr)):
                p=run(exe,route,tool,d,0,100,1,1000000);assert p.returncode!=0 and path.read_bytes()==old
            dst.write_bytes(raw);assert src.read_bytes()==original
            results.append((raw,rr,er,dr,pngs))
        if not a.route:assert results[0]==results[1]
    print('PASS seam fitting: dense objective, fixed coverage, reversed seams, identity controls, held detail, PNG and refusals')
    print('oracle active:',active,'held seam:',expected,'held detail boundary/interior:',truth[:14])
if __name__=='__main__':main()
