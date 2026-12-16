"""Host commit/recovery checks with fixture tokenizer and synthetic child records."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import klein_staged as staged
import klein_prompt as prompt
import klein_prompt_assets as model_assets
import klein_prompt_plan as plan
import klein_tokenizer as kt
from klein_stage_codec import START,END,spec,validate_spec
from klein_prompt_plan_check import FixtureTokenizer,refused
from creator_alpha_check import png
from vision_io import canonical,sha

def check(fast_reader,valid_prefix,projected=False,packed=False,backend=0):
    q=dict(schema=plan.SCHEMA,prompt="Un zorro bajo la nieve",width=64,height=64,seed=17,
           budget=dict(wall_seconds=30,max_png_bytes=2097152))
    p=dict(schema=plan.PREPARED,**kt.encode(FixtureTokenizer(),q["prompt"]),asset_manifest_sha256="a"*64,
           publisher=kt.MODEL,revision="b"*40,transformers_version="4.51.0",tokenizers_version="0.21.1",
           inference_executed=False,scope="fixture")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);out=root/"job";runtime=root/"binary";runtime.write_bytes(b"fixture")
        # Exercise the real immutable job preparation/opening from #136.
        with patch.object(prompt,"load_and_encode",return_value=p):
            prompt.prepare_job(out,canonical(q),root,b"fixture")
        assert staged.status(out)["state"]=="prepared"
        _,_,job,record=prompt.open_job(out)
        paths={}
        for name in sorted(model_assets.SHARDS|{"klein-transformer.safetensors","flux2-decoder.safetensors"}):
            path=root/name;path.write_bytes(name.encode());paths[name]=path
        stamps={p:model_assets.stamp(p) for p in paths.values()}
        report=dict(schema="fixture-assets",verified=False,klein={"sha256":"a"*64})
        sidepaths={}
        if packed:
            from klein_stage_packed import SIDECARS
            for name in SIDECARS:
                path=root/name;path.write_bytes(name.encode());sidepaths[name]=path
        proof=dict(checkpoint=report["klein"],sidecars=[dict(verified=True,source_sha256="a"*64)]*2)
        ident=dict(binary_sha256=sha(runtime.read_bytes()),scope="fixture")
        def fake(command,cwd,seconds,limit):
            i=int(command[-1]);assert command[:-1]==[str(runtime),"run",str(ROOT/staged.ENTRY),str(1+2*int(fast_reader)+4*int(valid_prefix)+8*int(projected)+16*int(packed)),str(backend)] and seconds==30
            assert json.loads((cwd/"klein-seeded.json").read_bytes())==job
            assert all((cwd/name).resolve()==path for name,path in {**paths,**sidepaths}.items())
            if 1<=i<=4:assert (cwd/("projected.f64" if projected else "context.f64")).resolve()==out/"stage-000/tensor.f64"
            if i>=2:assert (cwd/"latent.f64").resolve()==out/staged.stage_name(i-1)/"tensor.f64"
            shape=spec(job,i,projected)
            with (cwd/"stdout.txt").open("wb") as f:
                f.write(START)
                if shape:
                    remaining=validate_spec(shape)
                    while remaining:
                        n=min(4096,remaining)
                        f.write(b"["+b" ".join([str(i+0.25).encode()]*n)+b"]\n");remaining-=n
                else:(cwd/"flux2.png").write_bytes(png(64,64))
                f.write(END)
            (cwd/"stderr.txt").write_bytes(b"")
            return dict(reason=None,exit_code=0,seconds=.1,stdout_bytes=(cwd/"stdout.txt").stat().st_size,stderr_bytes=0)
        def interrupt(command,cwd,seconds,limit):
            (cwd/"stdout.txt").write_bytes(START+b"[1")
            (cwd/"stderr.txt").write_bytes(b"timeout")
            return dict(reason="wall-budget",exit_code=-9,seconds=30,stdout_bytes=len(START)+2,stderr_bytes=7)
        args=(out,runtime,root,b"fixture",runtime,backend)
        # Refusal happens before model hashing, run creation, or child execution.
        with patch.object(staged,"assets",side_effect=AssertionError("asset audit must not run")),patch.object(staged,"invoke_stage",side_effect=AssertionError("child must not run")):
            result=staged.advance(*args,max_job_bytes=1)
            assert result["state"]=="storage-refused" and result["completed"]==0
            result=staged.advance(*args,max_stage_macs=1)
            assert result["state"]=="work-refused" and result["completed"]==0
            result=staged.advance_many(*args,max_stages=6,max_stage_macs=1)
            assert result["state"]=="work-refused" and result["batch"]["full_asset_audits"]==0
            assert len(result["batch"]["results"])==1
            assert not (out/staged.RUN).exists() and not list(out.glob("attempt-stage-*"))
        with patch.object(staged,"assets",return_value=(paths,stamps,report)),patch.object(staged,"identity",return_value=ident),patch.object(staged,"verify_packed",return_value=proof) as packaudit:
            with patch.object(staged,"invoke_stage",side_effect=interrupt):
                r=staged.advance(*args,fast_reader=fast_reader,valid_prefix=valid_prefix,projected=projected,packed=packed);assert r["state"]=="interrupted" and r["completed"]==0
            assert staged.status(out)["completed"]==0
            refused(prompt.inspect,out)
            refused(prompt.render,out,runtime,root,b"fixture",runtime,0)
            with patch.object(staged,"invoke_stage",side_effect=fake) as child:
                r=staged.advance(*args,fast_reader=fast_reader,valid_prefix=valid_prefix,projected=projected,packed=packed);assert r["state"]=="paused" and r["completed"]==1
                refused(staged.advance,*args,None,not fast_reader,valid_prefix,projected,packed)
                refused(staged.advance,*args,None,fast_reader,not valid_prefix,projected,packed)
                refused(staged.advance,*args,None,fast_reader,valid_prefix,not projected,packed)
                refused(staged.advance,*args,None,fast_reader,valid_prefix,projected,not packed)
                refused(staged.advance,*args[:-1],1,None,fast_reader,valid_prefix,projected,packed)
                refused(staged.advance,*args[:-1],2 if backend==0 else 0,None,fast_reader,valid_prefix,projected,packed)
                run=json.loads((out/staged.RUN).read_bytes())
                assert run["backend"]==backend
                assert run.get("reader")==("span-f64/1" if fast_reader else None)
                assert run.get("attention")==("valid-prefix/1" if valid_prefix else None)
                assert run.get("conditioning")==("projected-context/1" if projected else None)
                assert run.get("weights_layout")==("feature-major/1" if packed else None)
                assert ("packed" in run["assets"])==packed
                assert child.call_count==1
                tensor=out/"stage-000/tensor.f64";context_hash=staged.digest(tensor)
                with tensor.open("r+b") as f:f.seek(24);v=f.read(1);f.seek(24);f.write(bytes([v[0]^1]))
                refused(staged.status,out)
                with tensor.open("r+b") as f:f.seek(24);f.write(v)
                assert staged.digest(tensor)==context_hash
                if projected:
                    with patch.object(staged,"assets",return_value=(paths,stamps,report)) as audit:
                        r=staged.advance_many(*args,fast_reader=fast_reader,valid_prefix=valid_prefix,projected=projected,packed=packed,max_stages=2)
                        assert r["state"]=="paused" and r["completed"]==3
                        assert r["batch"]["full_asset_audits"]==1 and audit.call_count==1
                        assert child.call_count==3
                        r=staged.advance_many(*args,fast_reader=fast_reader,valid_prefix=valid_prefix,projected=projected,packed=packed,max_stages=6)
                        assert r["batch"]["full_asset_audits"]==1 and audit.call_count==2
                        assert len(r["batch"]["results"])==3
                else:
                    for i in range(1,6):
                        r=staged.advance(*args,fast_reader=fast_reader,valid_prefix=valid_prefix,projected=projected,packed=packed);assert r["completed"]==i+1
                assert r["state"]=="rendered" and r["image"]=="stage-005/image.png"
                assert staged.advance(*args,fast_reader=fast_reader,valid_prefix=valid_prefix,projected=projected,packed=packed)["receipt"]==r["receipt"] and child.call_count==6
                assert staged.digest(tensor)==context_hash
            image=out/r["image"];raw=image.read_bytes();image.write_bytes(raw[:-1]);refused(staged.status,out);image.write_bytes(raw)
            rec=out/"stage-003/receipt.json";raw=rec.read_bytes();obj=json.loads(raw);obj["previous_receipt_sha256"]="0"*64
            rec.write_bytes(canonical(obj)+b"\n");refused(staged.status,out);rec.write_bytes(raw)
            missing=out/"stage-002";held=out/"held";missing.rename(held);refused(staged.status,out);held.rename(missing)
            assert staged.status(out)["state"]=="rendered"
        assert all(model_assets.stamp(path)==s for path,s in stamps.items())
    print("PASS staged host recovery, immutable prefix, cross-route refusal and final PNG integrity (mocked inference)",fast_reader,valid_prefix)

def main():
    if not __debug__:raise SystemExit("assertions required")
    for fast_reader,valid_prefix,projected,packed in ((False,False,False,False),(True,False,False,False),(True,True,False,False),(True,True,True,False),(True,True,True,True)):check(fast_reader,valid_prefix,projected,packed)
    check(True,True,True,True,backend=2)
if __name__=="__main__":main()
