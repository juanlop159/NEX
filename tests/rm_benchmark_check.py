"""Frozen sparse-observation ablations; measure coverage and errors separately."""
import argparse,math,pathlib,tempfile
from film_test_io import run
EXPECTED=((61,25,53,35,34),(63,24,55,37,35))

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for scenario,(n,immediate,persistent,old,fitted) in enumerate(EXPECTED):
            results=[]
            for mode in range(4):
                outputs=[]
                for b in ('run','interpret'):
                    p=run(exe,b,'creator_rm_probe.nex',d,mode,scenario);assert p.returncode==0,p.stderr;outputs.append(p.stdout)
                assert outputs[0]==outputs[1];v=list(map(float,outputs[0].splitlines()));assert len(v)==320*14
                rows=[v[i:i+14] for i in range(0,len(v),14)];selected=[r for r in rows if r[4]];assert len(selected)==n
                count=sum(r[5]>0 for r in rows);older=sum(r[7]>1 for r in rows);fits=sum(r[6]==2 for r in rows)
                assert count==(0,immediate,persistent,persistent)[mode]
                assert older==(old if mode>=2 else 0) and fits==(fitted if mode==3 else 0)
                for i,r in enumerate(rows):
                    if r[5]:
                        j=int(r[5])-1;assert j//64<i//64 and rows[j][3] and rows[j][0]==r[0]
                        assert int(r[7])==i//64-j//64 and r[4]
                mse=math.fsum((r[c]-r[c+1])**2 for r in selected for c in (8,10,12))/(3*n);results.append(mse)
            assert results[3]<results[2]<results[1]<results[0]
            print(f'scenario {scenario}: {n} eligible; immediate {immediate}; persistent {persistent}; MSE {results}')
    print('PASS sparse-observation ablations: 8 configurations, 16 runs, exact route text')
if __name__=='__main__':main()
