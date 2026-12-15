#!/usr/bin/env python3
"""Experimental local MCP stdio adapter for the 2025-11-25 handshake era."""
import argparse
import base64
import contextlib
import re
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import creator_agent as agent
import vision
from vision_io import canonical, parse, read, require, sha

VERSIONS=("2025-11-25","2025-06-18","2025-03-26")
LIMIT=32768
JOB=re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")
ID={"type":"string","pattern":"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"}
REQUEST={"type":"object","properties":{
    "schema":{"const":agent.SCHEMA},"kind":{"const":"image"},
    "prompt":{"type":"string"},"negative":{"type":"string"},
    "preset":{"enum":list(agent.PRESETS)},
    "seeds":{"type":"array","minItems":1,"maxItems":4,"uniqueItems":True,
             "items":{"type":"integer","minimum":1,"maximum":2147483646}}},
    "required":["schema","kind","prompt","negative","preset","seeds"],
    "additionalProperties":False}

def tool(name,desc,props,required,read_only):
    return dict(name=name,description=desc,
                inputSchema=dict(type="object",properties=props,required=required,additionalProperties=False),
                annotations=dict(readOnlyHint=read_only,destructiveHint=False,openWorldHint=False))

def catalog(allow_render,allow_preview=False):
    tools=[
        tool("nex_capabilities","Static catalog; probe actual installation separately.",{},[],True),
        tool("nex_plan","Compile a local image request; no inference.",{"request":REQUEST},["request"],True),
        tool("nex_probe","Verify locally configured assets, tokenizer and host; no inference.",{"request":REQUEST},["request"],True),
        tool("nex_status","Verify stored local gallery and return actual artifact paths.",{"job":ID},["job"],True)]
    if allow_render:
        tools.append(tool("nex_render_step","Advance one variant by one denoising step. May take substantial time. Ask user before starting costly jobs.",
                          {"job":ID,"request":REQUEST,"resume":{"type":"boolean"}},
                          ["job","request","resume"],False))
    if allow_preview:
        tools.append(tool("nex_preview","Return an integrity-checked rendered PNG to the assistant host. Ask before sharing a private asset.",
                          {"job":ID,"variant":{"type":"string","pattern":"^image-0[1-4]$"}},["job","variant"],True))
    return tools

def fields(args,keys):
    require(type(args) is dict and set(args)==set(keys),"invalid tool arguments")

def root_job(root,name):
    require(type(name) is str and JOB.fullmatch(name) is not None,"invalid job id")
    path=root/name
    require(not path.is_symlink() and path.resolve().parent==root,"unsafe job directory")
    return path

def with_paths(status,root):
    result=dict(status)
    rows=[]
    for item in status["variants"]:
        row=dict(item)
        if row["status"]=="rendered":
            expected=row["id"]+"/sd15.png"
            require(row["image"]==expected,"unexpected image path")
            candidate=root/expected
            require(not candidate.is_symlink() and not candidate.parent.is_symlink()
                    and candidate.resolve().is_relative_to(root),"unsafe artifact path")
            row["local_path"]=str(candidate)
        rows.append(row)
    result["variants"]=rows
    return result

class Bridge:
    def __init__(self,root,binary,weights,tokenizer,allow_render=False,allow_preview=False):
        self.root=root.resolve(strict=True)
        require(self.root.is_dir(),"workspace must be an existing private directory")
        self.args=dict(nex=binary.resolve(strict=True),weights=weights.resolve(strict=True),
                       tokenizer=tokenizer.resolve(strict=True))
        self.allow_render=allow_render
        self.allow_preview=allow_preview
        self.state="new"

    def call(self,name,args):
        if name=="nex_capabilities":
            fields(args,[])
            return dict(agent.capabilities(),render_enabled=self.allow_render,preview_enabled=self.allow_preview)
        if name in ("nex_plan","nex_probe"):
            fields(args,["request"])
            raw=canonical(args["request"])
            if name=="nex_plan":return agent.plan_request(raw)
            return agent.probe_request(raw,SimpleNamespace(**self.args))
        if name=="nex_status":
            fields(args,["job"])
            path=root_job(self.root,args["job"])
            return with_paths(agent.status_request(path),path)
        if name=="nex_preview":
            require(self.allow_preview,"image transfer disabled by local configuration")
            fields(args,["job","variant"])
            path=root_job(self.root,args["job"])
            require(type(args["variant"]) is str and re.fullmatch(r"image-0[1-4]",args["variant"]),"invalid variant")
            status=with_paths(agent.status_request(path),path)
            matches=[r for r in status["variants"] if r["id"]==args["variant"] and r["status"]=="rendered"]
            require(len(matches)==1,"variant is not rendered")
            row=matches[0]
            data=read(Path(row["local_path"]),2*1024*1024)
            require(sha(data)==row["png_sha256"],"image changed after verification")
            return dict(metadata=dict(variant=row["id"],sha256=row["png_sha256"],quality="unverified"),
                        png=base64.b64encode(data).decode("ascii"))
        if name=="nex_render_step":
            require(self.allow_render,"render disabled by local configuration")
            fields(args,["job","request","resume"])
            require(type(args["resume"]) is bool,"resume must be boolean")
            path=root_job(self.root,args["job"])
            raw=canonical(args["request"])
            # A single-step synchronous call, not an asynchronous task.
            status=agent.render_request(raw,SimpleNamespace(**self.args,out=path,
                          resume=args["resume"],audit=False,max_steps=1,variants=1))
            return with_paths(status,path)
        raise ValueError("unknown tool")

    def handle(self,msg):
        def error(code,message):
            return dict(jsonrpc="2.0",id=msg.get("id"),error=dict(code=code,message=message))
        if type(msg) is not dict:
            return dict(jsonrpc="2.0",id=None,error=dict(code=-32600,message="invalid request"))
        if msg.get("jsonrpc")!="2.0" or type(msg.get("method")) is not str:
            return error(-32600,"invalid request")
        if "id" in msg and type(msg["id"]) not in (str,int):
            return error(-32600,"invalid request id")
        method=msg["method"];params=msg.get("params",{})
        if "id" not in msg:
            if method=="notifications/initialized" and self.state=="initializing":
                self.state="ready"
            return None
        def reply(result):
            return dict(jsonrpc="2.0",id=msg["id"],result=result)
        if type(params) is not dict:return error(-32602,"invalid params")
        if method=="initialize":
            if self.state!="new":return error(-32600,"already initialized")
            version=params.get("protocolVersion")
            if type(version) is not str:return error(-32602,"missing protocol version")
            self.state="initializing"
            return reply(dict(protocolVersion=version if version in VERSIONS else VERSIONS[0],
                              capabilities={"tools":{}},
                              serverInfo={"name":"nex-creator-local","version":"0.1.0-alpha"},
                              instructions="Local experimental creator. Never substitute procedural video for learned video. Inspect actual outputs."))
        if method=="ping":return reply({})
        if method not in ("tools/list","tools/call"):return error(-32601,"method not supported")
        if self.state!="ready":return error(-32000,"initialize first")
        if method=="tools/list":
            if params:return error(-32602,"pagination not supported")
            return reply({"tools":catalog(self.allow_render,self.allow_preview)})
        if set(params)-{"name","arguments","_meta"} or type(params.get("name")) is not str:
            return error(-32602,"invalid tool call")
        try:
            # NEX progress records belong on stderr, not the protocol stream.
            with contextlib.redirect_stdout(sys.stderr):
                value=self.call(params["name"],params.get("arguments",{}))
            if params["name"]=="nex_preview":
                content=[dict(type="text",text=canonical(value["metadata"]).decode("ascii")),
                         dict(type="image",data=value["png"],mimeType="image/png")]
            else:content=[dict(type="text",text=canonical(value).decode("ascii"))]
            return reply(dict(content=content,isError=False))
        except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError,subprocess.SubprocessError) as exc:
            return reply(dict(content=[dict(type="text",text=str(exc)[:2000])],isError=True))

def serve(bridge,reader,writer):
    while True:
        line=reader.readline(LIMIT+1)
        if not line:return
        if len(line)>LIMIT or not line.endswith(b"\n"):
            # Close rather than desynchronize an oversized request.
            return
        try:msg=parse(line)
        except (ValueError,UnicodeError,RecursionError,OverflowError):
            response=dict(jsonrpc="2.0",id=None,error=dict(code=-32700,message="parse error"))
        else:response=bridge.handle(msg)
        if response is not None:
            writer.write(canonical(response)+b"\n");writer.flush()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("workspace","nex","weights","tokenizer"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--allow-render",action="store_true")
    p.add_argument("--allow-preview",action="store_true")
    a=p.parse_args()
    signal.signal(signal.SIGTERM,vision.interrupted)
    try:
        bridge=Bridge(a.workspace,a.nex,a.weights,a.tokenizer,a.allow_render,a.allow_preview)
        serve(bridge,sys.stdin.buffer,sys.stdout.buffer)
    except KeyboardInterrupt:return 130
    except (OSError,ValueError) as exc:
        print(str(exc),file=sys.stderr);return 1
    return 0

if __name__=="__main__":sys.exit(main())
