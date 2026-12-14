"""Reproduce the separate analytic/renderer/mixed training ablation, hosted run only."""
import argparse,json,pathlib,tempfile,shutil
from film_test_io import run
ROOT=pathlib.Path(__file__).resolve().parents[1]
EXPECTED=[(1944,.0011208556988564,.0014794565003902393,.0010022124322095472,.0011684433884662894),(138,.0012695164149894064,.0015511793706189441,.001237051661197107,.0014971953232963838),(3876,.001178591955124171,.0014938062915324033,.0011039674044672717,.0012869150636772258)]

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--mode',type=int,choices=(0,1,2));args=ap.parse_args();exe=args.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);shutil.copyfile(ROOT/'examples/creator/mesh-transfer.json',d/'mesh-training.json')
        for mode in ((args.mode,) if args.mode is not None else (0,1,2)):
            p=run(exe,'run','creator_texture_gate_domain.nex',d,mode,32);assert p.returncode==0,p.stderr;v=list(map(float,p.stdout.splitlines()));assert len(v)==15
            n,*expected=EXPECTED[mode];assert v[:5]==[1944,138,n,187,1944];assert max(abs(a-b) for a,b in zip(v[11:],expected))<1e-12
            ck=json.loads((d/'texture-domain-weights.json').read_text());assert ck['schema']=='nex-texture-gate/1' and ck['updates']==32 and len(ck['weights'])==27 and abs(sum(ck['constant'])-1)<1e-12
            print('mode',mode,'train rows',n,'held constant/learned (mesh,analytic)',v[11:],flush=True)
    print('PASS domain ablation; no default promotion')
if __name__=='__main__':main()
