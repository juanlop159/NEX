"""Synthetic tests for the local stdio transport, using the real gallery orchestration."""
import io
import base64
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from creator_alpha_check import fixture,fake_assets
import creator_mcp as m
import vision
from vision_io import canonical

def rpc(bridge,method,params=None,i=1):
    return bridge.handle(dict(jsonrpc="2.0",id=i,method=method,params=params or {}))

def init(b):
    assert rpc(b,"tools/list")["error"]["code"]==-32000
    q=rpc(b,"initialize",{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test","version":"1"}})
    assert q["result"]["protocolVersion"]=="2025-11-25"
    assert b.handle({"jsonrpc":"2.0","method":"notifications/initialized"}) is None

def call(b,name,args,error=False):
    r=rpc(b,"tools/call",{"name":name,"arguments":args})["result"]
    assert r["isError"] is error,r
    return r["content"][0]["text"] if error else json.loads(r["content"][0]["text"])

def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        _,_,_,a=fixture(root)
        request=dict(schema=m.agent.SCHEMA,kind="image",prompt="A red fox in snow.",negative="",preset="smoke",seeds=[17])
        b=m.Bridge(root,a.nex,root,root)
        init(b)
        names={t["name"] for t in rpc(b,"tools/list")["result"]["tools"]}
        assert names=={"nex_capabilities","nex_plan","nex_probe","nex_status"}
        assert not call(b,"nex_capabilities",{})["render_enabled"]
        assert call(b,"nex_plan",{"request":request})["plan"]["total_unet_calls"]==4
        call(b,"nex_render_step",{},True)
        call(b,"nex_plan",{"request":dict(request,kind="learned-video")},True)
        call(b,"nex_status",{"job":"../escape"},True)
        (root/"link").symlink_to(root)
        call(b,"nex_status",{"job":"link"},True)
        b=m.Bridge(root,a.nex,root,root,True)
        init(b)
        assert "nex_render_step" in {t["name"] for t in rpc(b,"tools/list")["result"]["tools"]}
        args=dict(job="fox",request=request,resume=False)
        with fake_assets(),patch.object(vision,"emit"):
            first=call(b,"nex_render_step",args)
            assert first["variants"][0]["status"]=="paused"
            assert call(b,"nex_status",{"job":"fox"})==first
            call(b,"nex_render_step",args,True)
            call(b,"nex_render_step",dict(args,resume=True,request=dict(request,prompt="changed")),True)
            done=call(b,"nex_render_step",dict(args,resume=True))
            assert done["all_rendered"]
            png=Path(done["variants"][0]["local_path"])
            assert png==root/"fox/image-01/sd15.png" and png.is_file()
            assert call(b,"nex_status",{"job":"fox"})==done
            call(b,"nex_preview",{"job":"fox","variant":"image-01"},True)
            preview=m.Bridge(root,a.nex,root,root,allow_preview=True)
            init(preview)
            assert "nex_preview" in {t["name"] for t in rpc(preview,"tools/list")["result"]["tools"]}
            request_preview={"name":"nex_preview","arguments":{"job":"fox","variant":"image-01"}}
            result=rpc(preview,"tools/call",request_preview)["result"]
            assert not result["isError"] and result["content"][1]["mimeType"]=="image/png"
            assert base64.b64decode(result["content"][1]["data"])==png.read_bytes()
            call(preview,"nex_preview",{"job":"fox","variant":"image-02"},True)
            png.write_bytes(b"changed");call(preview,"nex_preview",{"job":"fox","variant":"image-01"},True)
        # Protocol stream preserves one response per request, no notifications.
        b=m.Bridge(root,a.nex,root,root)
        messages=[{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}},
                  {"jsonrpc":"2.0","method":"notifications/initialized"},
                  {"jsonrpc":"2.0","id":2,"method":"ping"},
                  {"jsonrpc":"2.0","id":3,"method":"tools/list"}]
        raw=b"not-json\n"+b"".join(canonical(q)+b"\n" for q in messages)
        output=io.BytesIO()
        m.serve(b,io.BytesIO(raw),output)
        rows=[json.loads(s) for s in output.getvalue().splitlines()]
        assert [q["id"] for q in rows]==[None,1,2,3]
        assert rows[0]["error"]["code"]==-32700
        output=io.BytesIO()
        m.serve(b,io.BytesIO(b"x"*(m.LIMIT+1)+b"\n"),output)
        assert not output.getvalue()
    print("PASS local assistant bridge: handshake, tool catalog, refusal, bounded synthetic render/resume, path checks, stdio framing")

if __name__=="__main__":main()
