"""Assistant contract tests; synthetic renderer, no real checkpoint or network."""
import pathlib
import sys
import tempfile
from unittest.mock import patch
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import creator_agent as agent
import creator_alpha
import vision
from creator_alpha_check import fixture, fake_assets, refused
from vision_io import canonical, sha

def main():
    if not __debug__:raise SystemExit("assertions required")
    req=dict(schema=agent.SCHEMA,kind="image",prompt="A red fox in snow.",
             negative="",preset="smoke",seeds=[17,73])
    raw=canonical(req)
    payload,spec=agent.compile_request(raw)
    assert spec["project_sha256"]==sha(payload)
    assert agent.compile_request(raw+b"\n")== (payload,spec)
    assert agent.plan_request(raw)["inference_executed"] is False
    c=agent.capabilities()
    assert not c["installation_verified"] and not c["learned_video"]["available_in_source"]
    assert not c["camera_video"]["learned"] and not c["policy"]["remote_fallback"]
    for change in (dict(kind="learned-video"),dict(kind="image-edit"),dict(kind="camera-video"),
                   dict(kind=[]),dict(extra=True),dict(seeds=[True]),dict(seeds=[17,17]),
                   dict(prompt=""),dict(prompt="niño"),dict(preset="4k"),dict(schema="bad")):
        refused(agent.compile_request,canonical(dict(req,**change)))
    refused(agent.compile_request,b'{"kind":"image",'+raw[1:])
    refused(agent.compile_request,b" "*8193)
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp)
        _,_,_,args=fixture(root,steps=1,variants=1)
        with patch.object(agent.creator_alpha_probe,"probe") as probe:
            def check(path,binary,weights,tokenizer):
                assert path.read_bytes()==payload
                assert (binary,weights,tokenizer)==(args.nex,args.weights,args.tokenizer)
                return {"inference_executed":False}
            probe.side_effect=check
            assert agent.probe_request(raw,args)=={"inference_executed":False}
        with fake_assets(),patch.object(vision,"emit"):
            first=agent.render_request(raw,args)
            assert first["variants"][0]["status"]=="paused"
            assert first==agent.status_request(args.out)
            args.resume=True
            refused(agent.render_request,canonical(dict(req,prompt="different")),args)
            args.max_steps=32
            second=agent.render_request(raw+b"\n",args)
            assert second["variants"][0]["status"]=="rendered"
            assert second["variants"][1]["status"]=="pending"
            third=agent.render_request(raw,args)
            assert third["all_rendered"] and third==agent.status_request(args.out)
    print("PASS assistant contract: plan, refusals, delegated probe, synthetic pause/resume and status")

if __name__=="__main__":main()
