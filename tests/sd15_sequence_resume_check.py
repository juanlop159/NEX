"""Offline durable ledger and no-weight NEX sequence finalization tests."""
import json
import pathlib
import subprocess
import sys
import tempfile
import wave
from creator_camera_check import rgba_png
from sd15_sequence_resume import advance, frame_path, check_video, verify_prefix, TOOL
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
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        job=dict(seed=17,end_seed=17,frames=5,steps=2,guidance=1,latent_side=8,
                 camera_path_q8=[[0,0,0],[1,128,64],[2,0,0],[3,128,64],[4,0,0]],reuse_identical=2,
                 positive_ids=[49406,3306,49407],negative_ids=[49406,49407])
        identity=dict(job=job,source_commit="synthetic Q8 loop")
        calls=[]
        def produce(i,p):
            calls.append(i)
            image=p/"transition.png"
            image.write_bytes(rgba_png(64,64,bytes([i*40,20,30,255])*4096))
            return image,dict(wall_seconds=0,peak_rss_bytes=0)
        first=advance(d,identity,5,64,64,produce,2)
        assert len(first)==2 and calls==[0,1]
        state=advance(d,identity,5,64,64,produce)
        assert calls==[0,1] and len(state)==5
        assert [state[i]["metrics"] for i in (2,3,4)]==[{"reused_from":0},{"reused_from":1},{"reused_from":0}]
        assert state[0]["sha256"]==state[2]["sha256"]==state[4]["sha256"]
        assert state[1]["sha256"]==state[3]["sha256"]
        import copy
        bad=copy.deepcopy(state); bad[2]["metrics"]={"reused_from":1}
        try: verify_prefix(d,bad,64,64,5,job)
        except AssertionError: pass
        else: raise AssertionError("wrong reused-frame provenance accepted")
        (d/"sd15-transition.json").write_text(json.dumps(job))
        def run(*args):
            return subprocess.run([str(exe),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=300)
        plan=run("run",TOOL,-2,12); assert plan.returncode==0,plan.stderr
        m=json.loads(plan.stdout); assert (m["evaluated_frames"],m["reused_frames"])==(2,3)
        r=run("run",TOOL,4,12); assert r.returncode==0,r.stderr
        assert json.loads(r.stdout)==m
        r=run("movie",".",12,5,"sequence.avi"); assert r.returncode==0,r.stderr
        check_video(d,5,12)
        assert advance(d,identity,5,64,64,produce)==state and calls==[0,1]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        job=dict(seed=17,end_seed=17,frames=5,steps=2,guidance=7.5,latent_side=8,
                 camera_path_q8=[[0,0,0],[1,0,128],[2,0,0],[3,0,128],[4,0,0]],reuse_identical=2,
                 positive_ids=[49406,3306,49407],negative_ids=[49406,49407],
                 guidance_rescale_keys_q8=[[0,0],[1,128],[2,256],[3,128],[4,0]])
        identity=dict(job=job,source_commit="synthetic guidance loop")
        calls=[]
        def produce_guided(i,p):
            calls.append(i)
            image=p/"transition.png"
            image.write_bytes(rgba_png(64,64,bytes([i*40,20,30,255])*4096))
            return image,dict(wall_seconds=0,peak_rss_bytes=0)
        first=advance(d,identity,5,64,64,produce_guided,2)
        assert calls==[0,1] and len(first)==2
        altered=dict(identity,job=dict(job,guidance_rescale_keys_q8=[[0,0],[4,0]]))
        try: advance(d,altered,5,64,64,produce_guided)
        except AssertionError: pass
        else: raise AssertionError("changed guidance schedule accepted")
        state=advance(d,identity,5,64,64,produce_guided)
        assert calls==[0,1,2] and len(state)==5
        assert state[0]["sha256"]!=state[2]["sha256"]
        assert state[3]["metrics"]=={"reused_from":1} and state[4]["metrics"]=={"reused_from":0}
        assert state[4]["sha256"]==state[0]["sha256"] and state[3]["sha256"]==state[1]["sha256"]
        (d/"sd15-transition.json").write_text(json.dumps(job))
        p=subprocess.run([str(exe),"run",str(TOOL),"-2","12"],cwd=d,capture_output=True,text=True,timeout=300)
        assert p.returncode==0,p.stderr
        manifest=json.loads(p.stdout); assert manifest["camera_source_frames"]==[0,1,2,1,0]
        assert manifest["sequence_unet_calls"]==12
        p=subprocess.run([str(exe),"run",str(TOOL),"4","12"],cwd=d,capture_output=True,text=True,timeout=300)
        assert p.returncode==0 and json.loads(p.stdout)==manifest
        p=subprocess.run([str(exe),"movie",".","12","5","sequence.avi"],cwd=d,capture_output=True,text=True,timeout=300)
        assert p.returncode==0,p.stderr
        check_video(d,5,12)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        job=dict(seed=17,end_seed=17,frames=5,steps=2,guidance=7.5,latent_side=8,
                 camera_path_q8=[[0,0,0],[1,0,128],[2,0,0],[3,0,128],[4,0,0]],reuse_identical=2,
                 positive_ids=[1,2,3],negative_ids=[4,5],
                 positive_context_keys=[[0,[1,2,3]],[2,[7,8,9]],[4,[1,2,3]]])
        identity=dict(job=job,source_commit="synthetic context loop")
        calls=[]
        def produce_context(i,p):
            calls.append(i)
            image=p/"transition.png"
            image.write_bytes(rgba_png(64,64,bytes([i*40,20,30,255])*4096))
            return image,dict(wall_seconds=0,peak_rss_bytes=0)
        first=advance(d,identity,5,64,64,produce_context,2)
        assert calls==[0,1] and len(first)==2
        changed=dict(identity,job=dict(job,positive_context_keys=[[0,[1,2,3]],[2,[7,8,10]],[4,[1,2,3]]]))
        try: advance(d,changed,5,64,64,produce_context)
        except AssertionError: pass
        else: raise AssertionError("changed context accepted")
        state=advance(d,identity,5,64,64,produce_context)
        assert calls==[0,1,2,3] and state[4]["metrics"]=={"reused_from":0}
        assert state[4]["sha256"]==state[0]["sha256"] and state[2]["sha256"]!=state[0]["sha256"]
        (d/"sd15-transition.json").write_text(json.dumps(job))
        r=subprocess.run([str(exe),"run",str(TOOL),"-2","12"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        m=json.loads(r.stdout); assert m["clip_calls"]==3 and m["sequence_cold_clip_calls"]==10
        assert m["camera_source_frames"]==[0,1,2,3,0]
        r=subprocess.run([str(exe),"run",str(TOOL),"4","12"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0 and json.loads(r.stdout)==m
        r=subprocess.run([str(exe),"movie",".","12","5","sequence.avi"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        check_video(d,5,12)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        job=dict(seed=17,end_seed=17,frames=3,steps=2,guidance=1,latent_side=8,pan=[0,0],
                 reuse_identical=1,positive_ids=[49406,3306,49407],negative_ids=[49406,49407],
                 audio_fps=60,audio_events=[[0,1200,440000,15000,0,100,3000,4,64,800]],
                 audio_room_taps=[[40,8192,1]])
        identity=dict(job=job,source_commit="synthetic physical soundtrack")
        calls=[]
        def produce_audio(i,p):
            calls.append(i); image=p/"transition.png"
            image.write_bytes(rgba_png(64,64,bytes([20,40,60,255])*4096))
            return image,dict(wall_seconds=0,peak_rss_bytes=0)
        first=advance(d,identity,3,64,64,produce_audio,1)
        assert calls==[0] and len(first)==1
        changed=dict(identity,job=dict(job,audio_room_taps=[[41,8192,1]]))
        try: advance(d,changed,3,64,64,produce_audio)
        except AssertionError: pass
        else: raise AssertionError("changed soundtrack accepted")
        state=advance(d,identity,3,64,64,produce_audio)
        assert len(state)==3 and calls==[0]
        (d/"sd15-transition.json").write_text(json.dumps(job))
        r=subprocess.run([str(exe),"run",str(TOOL),"-2","60"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        m=json.loads(r.stdout); assert m["audio_samples_per_channel"]==2400
        r=subprocess.run([str(exe),"run",str(TOOL),"4","60"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0 and json.loads(r.stdout)==m
        assert any((d/"resonance.wav").read_bytes()[44:])
        r=subprocess.run([str(exe),"movie",".","60","3","sequence.avi"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        check_video(d,3,60,job)
        assert advance(d,identity,3,64,64,produce_audio)==state and calls==[0]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        job=dict(seed=17,end_seed=17,frames=3,steps=2,guidance=1,latent_side=8,pan=[0,0],
                 reuse_identical=1,positive_ids=[49406,3306,49407],negative_ids=[49406,49407],
                 audio_fps=60,audio_tempo_map=[[0,500000],[16,250000]],audio_ticks_per_beat=480,
                 audio_score=[[0,32,69,0,12000,0,100,2000,4,64,800]],
                 audio_plate_modes=[[600000,400000,5000,600,10000,3000,2,1,20000,8192,0]])
        identity=dict(job=job,source_commit="synthetic scored acoustic body")
        calls=[]
        def produce_scored(i,p):
            calls.append(i); image=p/"transition.png"
            image.write_bytes(rgba_png(64,64,bytes([20,40,60,255])*4096))
            return image,dict(wall_seconds=0,peak_rss_bytes=0)
        state=advance(d,identity,3,64,64,produce_scored,1)
        assert len(state)==1 and calls==[0]
        for changed in (dict(job,audio_tempo_map=[[0,500000],[16,250001]]),
                        dict(job,audio_plate_modes=[[600000,400000,5000,600,10000,3000,2,1,20000,8192,1]])):
            try: advance(d,dict(identity,job=changed),3,64,64,produce_scored)
            except AssertionError: pass
            else: raise AssertionError("changed score/body identity accepted")
        state=advance(d,identity,3,64,64,produce_scored)
        assert len(state)==3 and calls==[0]
        (d/"sd15-transition.json").write_text(json.dumps(job))
        r=subprocess.run([str(exe),"run",str(TOOL),"-2","60"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        m=json.loads(r.stdout); assert m["audio_resolved_events"][0][:3]==[0,1200,440000]
        assert m["audio_body_resolved_modes"]==[[168454,20000,8192,0]]
        r=subprocess.run([str(exe),"run",str(TOOL),"4","60"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0 and json.loads(r.stdout)==m
        r=subprocess.run([str(exe),"movie",".","60","3","sequence.avi"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        check_video(d,3,60,job)
        assert advance(d,identity,3,64,64,produce_scored)==state and calls==[0]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        job=dict(seed=17,end_seed=17,frames=3,steps=2,guidance=1,latent_side=8,pan=[0,0],
                 reuse_identical=1,positive_ids=[49406,3306,49407],negative_ids=[49406,49407],
                 audio_fps=60,audio_tempo_map=[[0,500000],[16,250000]],audio_ticks_per_beat=480,
                 audio_score=[[0,32,69,0,12000,0,100,2000,4,64,800]],
                 audio_orthotropic_modes=[[600000,400000,5000,450,12000,800,700,3000,2,1,20000,8192,0]])
        identity=dict(job=job,source_commit="synthetic scored orthotropic acoustic body")
        calls=[]
        def produce_scored(i,p):
            calls.append(i); image=p/"transition.png"
            image.write_bytes(rgba_png(64,64,bytes([20,40,60,255])*4096))
            return image,dict(wall_seconds=0,peak_rss_bytes=0)
        state=advance(d,identity,3,64,64,produce_scored,1)
        assert len(state)==1 and calls==[0]
        for changed in (dict(job,audio_tempo_map=[[0,500000],[16,250001]]),
                        dict(job,audio_orthotropic_modes=[[600000,400000,5000,450,12000,800,700,3000,2,1,20000,8192,1]])):
            try: advance(d,dict(identity,job=changed),3,64,64,produce_scored)
            except AssertionError: pass
            else: raise AssertionError("changed score/body identity accepted")
        state=advance(d,identity,3,64,64,produce_scored)
        assert len(state)==3 and calls==[0]
        (d/"sd15-transition.json").write_text(json.dumps(job))
        r=subprocess.run([str(exe),"run",str(TOOL),"-2","60"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        m=json.loads(r.stdout); assert m["audio_resolved_events"][0][:3]==[0,1200,440000]
        from audio_orthotropic_check import resolve
        assert m["audio_body_source"]=="ideal-orthotropic-plate/1"
        assert m["audio_body_resolved_modes"]==[resolve(job["audio_orthotropic_modes"][0])]
        r=subprocess.run([str(exe),"run",str(TOOL),"4","60"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0 and json.loads(r.stdout)==m
        r=subprocess.run([str(exe),"movie",".","60","3","sequence.avi"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        check_video(d,3,60,job)
        assert advance(d,identity,3,64,64,produce_scored)==state and calls==[0]
    print("PASS sequence checkpoint recovery, exact reuse, identity/tamper refusal, no-weight AVI finish, Q8 nonadjacent recovery, strength-aware, context-aware, soundtrack-aware and scored-body and orthotropic recovery")

if __name__=="__main__": main()
