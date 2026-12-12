"""Plate mechanics reference and exact hosted design report regression."""
import argparse,copy,json,math,pathlib,subprocess,tempfile
from sd15_audio_plate import compile_plate
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_plate_design.nex"
def refuse(fn):
    try: fn()
    except AssertionError: return
    raise AssertionError("invalid plate admitted")
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path); a=ap.parse_args()
    spec=[650000,420000,9000,450,10000,9000,2,3,75,95,155,190,200,14000,1]
    first=compile_plate(spec)
    cases=[spec]
    for i,scale in ((0,2),(2,2),(3,2),(4,4)):
        other=spec.copy(); other[i]*=scale; cases.append(other)
    square=spec.copy(); square[1]=square[0]; square[6:8]=[2,2]
    cases.append(square)
    equal=compile_plate(square); d=dict(zip(map(tuple,equal["indices"]),equal["frequencies_hz"]))
    assert math.isclose(d[(1,2)],d[(2,1)],rel_tol=1e-14)
    assert math.isclose(compile_plate(cases[2])["frequencies_hz"][0]/first["frequencies_hz"][0],2,rel_tol=1e-12)
    assert math.isclose(compile_plate(cases[3])["frequencies_hz"][0]/first["frequencies_hz"][0],1/math.sqrt(2),rel_tol=1e-12)
    assert math.isclose(compile_plate(cases[4])["frequencies_hz"][0]/first["frequencies_hz"][0],2,rel_tol=1e-12)
    swapped=spec.copy(); swapped[8:12]=spec[10:12]+spec[8:10]; cases.append(swapped)
    assert compile_plate(swapped)["audio_body_modes"]==first["audio_body_modes"]
    invalid=[]
    for i,v in ((0,99999),(2,50000),(3,99),(4,500001),(5,16001),(6,3),(8,0),(12,9),(13,16385),(14,2)):
        bad=spec.copy(); bad[i]=v; invalid.append(bad)
    for bad in invalid: refuse(lambda:compile_plate(bad))
    print("PASS plate oracle: 7 designs, reciprocal coupling, physical scaling and 10 refusals",flush=True)
    if not a.nex: return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for backend in ("run","interpret"):
            for spec in cases:
                (d/"plate-design.json").write_text(json.dumps(dict(frames=3,audio_fps=60,audio_plate_design=spec)))
                r=subprocess.run([str(exe),backend,str(TOOL)],cwd=d,capture_output=True,text=True,timeout=60)
                assert r.returncode==0,r.stderr
                got=json.loads(r.stdout); want=compile_plate(spec)
                for key in ("audio_body_modes","indices"):
                    assert got[key]==want[key]
                    assert all(type(v) is int for row in got[key] for v in row)
                for key in ("flexural_rigidity_nm","surface_density_kg_m2"):
                    assert math.isclose(got[key],want[key],rel_tol=1e-12)
                assert all(math.isclose(x,y,rel_tol=1e-12) for x,y in zip(got["frequencies_hz"],want["frequencies_hz"]))
                assert got["sample_pairs"]==2400*len(want["audio_body_modes"])
            for spec in invalid:
                (d/"plate-design.json").write_text(json.dumps(dict(frames=3,audio_fps=60,audio_plate_design=spec)))
                r=subprocess.run([str(exe),backend,str(TOOL)],cwd=d,capture_output=True,text=True,timeout=60)
                assert r.returncode!=0 and not r.stdout
    print("PASS plate runtime: 14 manifests, 20 refusals")
if __name__=="__main__": main()
