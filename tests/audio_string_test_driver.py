"""Run exact NEX trajectory fixtures against independent Python oracles."""
import argparse,json,math,pathlib,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
def run_cases(good,bad,oracle,probe,jobname):
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",nargs="?",type=pathlib.Path);args=ap.parse_args()
    expected=[oracle(j) for j in good]
    for j in bad:
        try: oracle(j)
        except AssertionError: continue
        raise AssertionError(("invalid input admitted",j))
    print(f"PASS host {probe}: {len(good)} cases, {sum(j['steps'] for j in good)} steps, {len(bad)} refusals",flush=True)
    if args.nex is None:return
    exe=args.nex.resolve(strict=True);error=0.;steps=0;values=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,job):
            (d/jobname).write_text(json.dumps(job))
            return subprocess.run([str(exe),backend,str(ROOT/"tests"/probe)],cwd=d,capture_output=True,text=True,timeout=180)
        for backend in ("run","interpret"):
            for j,want in zip(good,expected):
                p=run(backend,j);assert p.returncode==0,p.stderr
                got=list(map(float,p.stdout.splitlines()));assert len(got)==len(want)
                assert all(math.isclose(a,b,abs_tol=1e-11,rel_tol=1e-8) for a,b in zip(got,want)),(j,max(abs(a-b) for a,b in zip(got,want)))
                error=max(error,max(abs(a-b) for a,b in zip(got,want)));steps+=j["steps"];values+=len(got)
            for j in bad:
                p=run(backend,j);assert p.returncode!=0 and not p.stdout,(j,p.stdout,p.stderr)
            print(f"PASS {backend}",flush=True)
    print(f"PASS NEX {probe}: {steps} steps, {values} values, {2*len(bad)} refusals, max mixed-unit absolute difference {error:.17g}")
