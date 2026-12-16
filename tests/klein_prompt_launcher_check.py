"""Temporary host launcher tests: mocked tokenizer/inference, real file integrity."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import klein_prompt as launcher
import klein_prompt_assets as model_assets
import klein_prompt_plan as plan
import klein_tokenizer as kt
from klein_prompt_plan_check import FixtureTokenizer,refused
from creator_alpha_check import png
from vision_io import canonical,sha

def check(reuse_static):
    q=dict(schema=plan.SCHEMA,prompt="Un zorro bajo la nieve",width=64,height=80,seed=17,
           budget=dict(wall_seconds=30,max_png_bytes=2097152))
    p=dict(schema=plan.PREPARED,**kt.encode(FixtureTokenizer(),q["prompt"]),asset_manifest_sha256="a"*64,
           publisher=kt.MODEL,revision="b"*40,transformers_version="4.51.0",tokenizers_version="0.21.1",
           inference_executed=False,scope="fixture")
    files={k:dict(bytes=1,sha256="a"*64) for k in model_assets.SHARDS}
    m=dict(schema="nex-qwen-bf16-assets/1",publisher="Qwen/Qwen3-4B",revision="c"*40,files=files)
    assert model_assets.qwen_manifest(canonical(m))==m
    refused(model_assets.qwen_manifest,canonical(dict(m,publisher="Qwen/Qwen3-4B-FP8")))
    refused(model_assets.qwen_manifest,canonical(dict(m,files=dict(files,extra=dict(bytes=1,sha256="a"*64)))))
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);out=root/"job";runtime=root/"binary";runtime.write_bytes(b"fixture")
        with patch.object(launcher,"load_and_encode",return_value=p) as prep:
            result=launcher.prepare_job(out,canonical(q),root,b"fixture")
            assert prep.call_args.args==(root,b"fixture",q["prompt"])
            refused(launcher.prepare_job,out,canonical(q),root,b"fixture")
        assert not result["inference_executed"] and launcher.inspect(out)["state"]=="prepared"
        frozen={name:(out/name).read_bytes() for name in ("request.json","prepared.json","job.json","plan.json")}
        paths={}
        for name in sorted(model_assets.SHARDS|{"klein-transformer.safetensors","flux2-decoder.safetensors"}):
            path=root/name;path.write_bytes(name.encode());paths[name]=path
        stamps={p:model_assets.stamp(p) for p in paths.values()}
        report=dict(schema="fixture-assets",verified=False)
        expected_runtime=dict(binary_sha256=sha(runtime.read_bytes()),scope="fixture")
        with patch.object(launcher,"assets",return_value=(paths,stamps,report)),patch.object(launcher,"identity",return_value=expected_runtime):
            timeout=dict(reason="wall-budget",exit_code=-9,seconds=30,stdout=b"",stderr=b"fixture timeout")
            with patch.object(launcher,"invoke",return_value=timeout):
                assert launcher.render(out,runtime,root,canonical(m),runtime,0,reuse_static)["state"]=="interrupted"
            assert launcher.inspect(out)["state"]=="prepared"
            assert not (out/"image.png").exists()
            def fake(command,cwd,seconds):
                assert command==[str(runtime),"run",str(ROOT/launcher.ENTRY),"3" if reuse_static else "1","0","0"] and seconds==30
                assert json.loads((cwd/"klein-seeded.json").read_bytes())==json.loads(frozen["job.json"])
                assert all((cwd/name).resolve()==path for name,path in paths.items())
                (cwd/"flux2.png").write_bytes(png(64,80))
                return dict(reason=None,exit_code=0,seconds=.1,stdout=b"NEX-KLEIN-SEEDED/1\nEND NEX-KLEIN-SEEDED/1\n",stderr=b"")
            with patch.object(launcher,"invoke",side_effect=fake):
                r=launcher.render(out,runtime,root,canonical(m),runtime,0,reuse_static)
                assert r["state"]=="rendered" and launcher.inspect(out)["receipt"]==r["receipt"]
                run=json.loads((out/"run.json").read_bytes())
                assert run.get("conditioning")==("static-projection/1" if reuse_static else None)
                assert r["receipt"]["run_sha256"]==sha(canonical(run))
                refused(launcher.render,out,runtime,root,canonical(m),runtime,0,reuse_static)
            image=out/"image.png";original=image.read_bytes()
            image.write_bytes(original[:-1]);refused(launcher.inspect,out);image.write_bytes(original)
            result=out/"result.json";proof=result.read_bytes();result.unlink()
            refused(launcher.inspect,out);result.write_bytes(proof)
            assert launcher.inspect(out)["state"]=="rendered"
        assert all((out/name).read_bytes()==raw for name,raw in frozen.items())
        assert all(model_assets.stamp(path)==s for path,s in stamps.items())
        assert len(list(out.glob("attempt-*")))==2
    print("PASS mocked launcher: prepared job, timeout, immutable publication and tamper refusal",reuse_static)

def main():
    if not __debug__:raise SystemExit("assertions required")
    for reuse_static in (False,True):check(reuse_static)
if __name__=="__main__":main()
