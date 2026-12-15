"""Actual NEX two-phase audit, positive selection and provenance refusals."""
import argparse,json,pathlib,tempfile
from paired_promotion_audit import calibrate,confirm,load,sha
from neural_paired_positive_calibration_check import fixture

def refused(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('expected provenance refusal')
def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=pathlib.Path);p.add_argument('--route',choices=('run','interpret'));a=p.parse_args()
    exe=a.nex.resolve(strict=True);base,fit,cal,co=fixture();routes=[]
    def dataset(v):
        j=dict(cal);j['rgb8']=[v]*12+[v+1]*12;return j
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);b=d/'factorized-flow.json';f=d/'paired-factorized-flow.json';b.write_text(json.dumps(base));f.write_text(json.dumps(fit))
        train=d/'token-training.json';held=d/'token-heldout.json';calpath=d/'token-calibration.json';conf=d/'token-confirmation.json'
        train.write_text(json.dumps(dataset(64)));held.write_text(json.dumps(dataset(128)));calpath.write_text(json.dumps(cal))
        for route in ((a.route,) if a.route else ('run','interpret')):
            manifest=d/(route+'-calibration.json');out=d/(route+'-confirmation.json')
            conf.unlink(missing_ok=True)
            # Calibration must succeed without reading confirmation, and be write-once.
            m=calibrate(exe,route,d,f,manifest,9182,[1,0,750,1000,500]);frozen=manifest.read_bytes()
            assert m['choice_q1000']==250 and m['report_sha256']==sha(m['report_utf8'].encode())
            refused(lambda:calibrate(exe,route,d,f,manifest,9182,[1,0,750,1000,500]))
            # Reordered targets and renamed contexts are still duplicate RGB clips.
            duplicate=dict(cal,rgb8=cal['rgb8'][12:]+cal['rgb8'][:12],contexts=cal['contexts'][::-1])
            conf.write_text(json.dumps(duplicate,indent=2))
            refused(lambda:confirm(exe,route,d,f,manifest,out,311,sha(frozen)));assert not out.exists()
            conf.write_text(json.dumps(co))
            refused(lambda:confirm(exe,route,d,f,manifest,out,9182,sha(frozen)));assert not out.exists()
            rawfit=f.read_bytes();f.write_bytes(rawfit+b' ')
            refused(lambda:confirm(exe,route,d,f,manifest,out,311,sha(frozen)));f.write_bytes(rawfit)
            rawcal=calpath.read_bytes();calpath.write_bytes(rawcal+b' ')
            refused(lambda:confirm(exe,route,d,f,manifest,out,311,sha(frozen)));calpath.write_bytes(rawcal)
            tampered=load(frozen);tampered['choice_q1000']=500;manifest.write_text(json.dumps(tampered))
            refused(lambda:confirm(exe,route,d,f,manifest,out,311,sha(frozen)))
            # Even with a supplied new digest, an inconsistent recorded report refuses.
            refused(lambda:confirm(exe,route,d,f,manifest,out,311,sha(manifest.read_bytes())))
            tampered=load(frozen);tampered['policy'][0]=2;manifest.write_text(json.dumps(tampered))
            refused(lambda:confirm(exe,route,d,f,manifest,out,311,sha(frozen)));manifest.write_bytes(frozen)
            q=confirm(exe,route,d,f,manifest,out,311,sha(frozen));prior=out.read_bytes()
            assert q['choice_q1000']==250 and q['guard_pass']==[1,1] and q['alignment'][0]==1 and q['alignment'][2]>0 and q['numerical_candidate_eligible']
            assert q['calibration_manifest_sha256']==sha(frozen) and q['report_sha256']==sha(q['report_utf8'].encode())
            assert manifest.read_bytes()==frozen and f.read_bytes()==rawfit and calpath.read_bytes()==rawcal
            refused(lambda:confirm(exe,route,d,f,manifest,out,311,sha(frozen)));assert out.read_bytes()==prior
            # A reused training split also cannot create a new manifest.
            bad=d/(route+'-bad.json');rawheld=held.read_bytes();held.write_text(json.dumps(dataset(64),indent=2))
            refused(lambda:calibrate(exe,route,d,f,bad,9182,[1,0,750,1000,500]));assert not bad.exists()
            held.write_bytes(rawheld);routes.append((m['report_utf8'],q['report_utf8']))
            print(route,'choice',q['choice_q1000'],'guards',q['guard_pass'],'manifest and input provenance verified',flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS two-phase promotion evidence: exact hashes, no confirmation reuse, positive control and write-once outputs')
if __name__=='__main__':main()
