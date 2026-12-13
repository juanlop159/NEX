"""Offline durable ledger and no-weight NEX sequence finalization tests."""
import json
import pathlib
import subprocess
import sys
import tempfile
import wave
from creator_camera_check import rgba_png
from sd15_sequence_resume import advance, frame_path, check_video, TOOL
from sd15_journey_resume import load_state

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        job=dict(seed=17,end_seed=17,frames=3,steps=2,guidance=1,latent_side=8,
                 pan=[0,1],reuse_identical=1,positive_ids=[49406,3306,1002,49407],negative_ids=[49406,49407])
        identity=dict(job=job,source_commit="synthetic fixture only")
        (d/"sd15-transition.json").write_text(json.dumps(job))
        calls=[]
        def produce(i,p):
            calls.append(i)
            path=p/"transition.png"
            path.write_bytes(rgba_png(64,64,bytes([i*40,20,30,255])*4096))
            return path,dict(wall_seconds=0,peak_rss_bytes=0)
        state=advance(d,identity,3,64,64,produce,1)
        assert len(state)==1 and calls==[0]
        assert load_state(d/"frames-state.json",identity)==state
        # Simulate interrupted uncommitted output and a failed producer.
        frame_path(d,1).write_bytes(b"partial")
        def fail(i,p):
            produce(i,p)
            raise RuntimeError("simulated failure")
        try: advance(d,identity,3,64,64,fail)
        except RuntimeError: pass
        else: raise AssertionError("expected interruption")
        assert len(load_state(d/"frames-state.json",identity))==1
        state=advance(d,identity,3,64,64,produce)
        assert len(state)==3 and calls==[0,1,1]
        assert state[2]["metrics"]=={"reused_from":1}
        assert frame_path(d,1).read_bytes()==frame_path(d,2).read_bytes()
        # Identity mismatch and corruption of committed frame must refuse.
        for ident in (dict(identity,source_commit="changed"),):
            try: advance(d,ident,3,64,64,produce)
            except AssertionError: pass
            else: raise AssertionError("identity mismatch accepted")
        p=frame_path(d,0); old=p.read_bytes(); p.write_bytes(frame_path(d,1).read_bytes())
        try: advance(d,identity,3,64,64,produce)
        except AssertionError: pass
        else: raise AssertionError("corrupt committed frame accepted")
        p.write_bytes(old)
        def run(*args):
            return subprocess.run([str(exe),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=300)
        plan=run("run",TOOL,-2,12); assert plan.returncode==0,plan.stderr
        p=frame_path(d,2); old=p.read_bytes(); p.unlink()
        r=run("run",TOOL,4,12); assert r.returncode!=0 and not (d/"resonance.wav").exists()
        p.write_bytes(rgba_png(32,32,bytes([0,0,0,255])*1024))
        r=run("run",TOOL,4,12); assert r.returncode!=0 and not (d/"resonance.wav").exists()
        p.write_bytes(old)
        r=run("run",TOOL,4,12); assert r.returncode==0,r.stderr
        assert json.loads(r.stdout)==json.loads(plan.stdout)
        r=run("movie",".",12,3,"sequence.avi"); assert r.returncode==0,r.stderr
        check_video(d,3,12)
        # Finishing does not change committed frame files.
        assert advance(d,identity,3,64,64,produce)==state and calls==[0,1,1]
    print("PASS sequence checkpoint recovery, exact reuse, identity/tamper refusal, no-weight AVI finish")

if __name__=="__main__": main()
