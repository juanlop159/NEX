"""Cross-resolution seam fit and matched support checks using actual NEX routes."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from material_seam_oracle import fixtures,held_eval,detail_eval
from material_seam_cross_oracle import solve_cross
from material_seam_check import close

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);base,train,held,detail=fixtures()
    fit,h,same,mixed=solve_cross(base,train,8,.5,4)
    assert (same,mixed)==(2,2) and all(b<=a+1e-12 for a,b in zip(h[::3],h[3::3]))
    expect=held_eval(base,fit,held);truth=detail_eval(base,fit,detail);outputs=[]
    assert expect[0]==4 and expect[1]+expect[5]==4
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);src=d/'material-residual-pyramid.json';seams=d/'material-seams.json';ho=d/'material-seams-heldout.json'
        dest=d/'material-seam-cross-pyramid.json';rep=d/'material-seam-cross-report.json';ev=d/'material-seam-cross-eval.json'
        src.write_text(json.dumps(dict(schema='nex-material-pyramid/1',levels=base)));frozen=src.read_bytes()
        ho.write_text(json.dumps(held));(d/'material-heldout.json').write_text(json.dumps(detail));de=d/'material-seam-cross-detail.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            for p in (dest,rep,ev,de):p.unlink(missing_ok=True)
            seams.write_text(json.dumps(train));args=(8,500,4000,100,1,1000000)
            p=run(exe,route,'creator_material_seam_cross_fit.nex',d,-1,*args);assert p.returncode==0 and not dest.exists() and not rep.exists(),p.stderr
            p=run(exe,route,'creator_material_seam_cross_fit.nex',d,0,0,*args[1:]);assert p.returncode==0,p.stderr
            zero=dest.read_bytes();assert json.loads(zero)['levels']==base
            p=run(exe,route,'creator_material_seam_cross_fit.nex',d,0,8,500,4000,1024000,1024,0);assert p.returncode==0,p.stderr
            assert dest.read_bytes()==zero and json.loads(rep.read_bytes())['same']==json.loads(rep.read_bytes())['mixed']==0
            p=run(exe,route,'creator_material_seam_cross_fit.nex',d,0,*args);assert p.returncode==0,p.stderr
            raw=dest.read_bytes();rr=rep.read_bytes();actual=json.loads(raw);log=json.loads(rr)
            assert actual['schema']=='nex-material-pyramid/1' and len(actual['levels'])==len(fit)
            assert log['schema']=='nex-material-seam-cross-report/1' and log['steps']==8 and log['pairs']==4 and (log['same'],log['mixed'])==(same,mixed)
            close(log['history'],h)
            for m,w in zip(actual['levels'],fit):
                for key in ('side','charts','mass','count','variance'):assert m[key]==w[key]
                close(m['rgb'],w['rgb'])
                assert m['rgb'][6*m['side']**2:]==w['rgb'][6*m['side']**2:]
            seams.unlink()
            p=run(exe,route,'creator_material_seam_cross_eval.nex',d,-1,100,1,1000000);assert p.returncode==0 and not ev.exists(),p.stderr
            p=run(exe,route,'creator_material_seam_cross_eval.nex',d,0,100,1,1000000);assert p.returncode==0,p.stderr
            er=ev.read_bytes();assert json.loads(er)['schema']=='nex-material-seam-cross-eval/1';close(json.loads(er)['metrics'],expect)
            p=run(exe,route,'creator_material_seam_cross_detail.nex',d,-1,100,1,1000000);assert p.returncode==0 and not de.exists(),p.stderr
            p=run(exe,route,'creator_material_seam_cross_detail.nex',d,0,100,1,1000000);assert p.returncode==0,p.stderr
            dr=de.read_bytes();assert json.loads(dr)['schema']=='nex-material-seam-cross-detail/1';close(json.loads(dr)['metrics'],truth)
            bad=json.loads(raw);bad['levels'][1]['count'][0]=3;dest.write_text(json.dumps(bad))
            p=run(exe,route,'creator_material_seam_cross_eval.nex',d,0,100,1,1000000);assert p.returncode!=0 and ev.read_bytes()==er
            p=run(exe,route,'creator_material_seam_cross_detail.nex',d,0,100,1,1000000);assert p.returncode!=0 and de.read_bytes()==dr
            dest.write_bytes(raw);seams.write_text(json.dumps(dict(train,ids=[0]+train['ids'][1:])))
            p=run(exe,route,'creator_material_seam_cross_fit.nex',d,0,*args);assert p.returncode!=0 and dest.read_bytes()==raw and rep.read_bytes()==rr
            assert src.read_bytes()==frozen;outputs.append((raw,rr,er,dr))
        if not a.route:assert outputs[0]==outputs[1]
    print('PASS cross-level seam fit: exact support, dense oracle, held mixed-scale error, identity controls and refusals')
    print('oracle active same/mixed:',same,mixed,'held:',expect)
if __name__=='__main__':main()
