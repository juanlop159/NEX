"""Verify continuum tuning and discrete grid dispersion independently."""
import argparse,json,math,pathlib,subprocess,tempfile
from audio_string_oracle import frequencies
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_string_modes.nex"
def main():
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for n in (4,16,32,48,60):
            job=dict(string=[650000,400,80000,n,0],modes=sorted(set([1,2,n//2,n-1])))
            (d/"string-modes.json").write_text(json.dumps(job));want=frequencies(job["string"],job["modes"])
            results=[]
            for backend in ("run","interpret"):
                p=subprocess.run([str(exe),backend,str(TOOL)],cwd=d,capture_output=True,text=True,timeout=180)
                assert p.returncode==0,p.stderr
                got=list(map(float,p.stdout.splitlines()));assert len(got)==len(want)
                assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-12) for a,b in zip(got,want))
                results.append(p.stdout)
            assert results[0]==results[1]
    print("PASS string tuning: five grids, independent arcsine dispersion and exact hosted parity")
if __name__=="__main__":main()
