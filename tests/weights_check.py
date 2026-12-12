"""Binary fixtures from Python stdlib; no dependency in NEX inference."""
import json
import pathlib
import struct
import subprocess
import sys
import tempfile

def checkpoint(header, payload):
    raw = header if isinstance(header, bytes) else json.dumps(header,separators=(",",":")).encode()
    raw += b" " * (-len(raw)%8)
    return struct.pack("<Q",len(raw))+raw+payload

def ent(dtype,shape,start,end):
    return dict(dtype=dtype,shape=shape,data_offsets=[start,end])

def main(command=None):
    variants = [('native', command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ('run','interpret')]
    source=pathlib.Path(__file__).with_name("weights.nex").resolve()
    p=struct.pack("<4f",1.5,-2.25,0,.125)+struct.pack("<4H",0x3c00,0xc000,1,0x7bff)+struct.pack("<4H",0x3f80,0xc000,1,0x3f00)
    # Deliberately unordered tensor entries and metadata.
    header={"bf16":ent("BF16",[4],24,32),"__metadata__":{"format":"fixture"},
            "f32":ent("F32",[2,2],0,16),"f16":ent("F16",[4],16,24)}
    good=checkpoint(header,p)
    one=ent("F32",[1],0,4)
    bad=[
      ("truncated",good[:-1]),
      ("extra byte",good+b"x"),
      ("huge header",struct.pack("<Q",2**32+16)+b"{}"),
      ("overlap",checkpoint({"a":one,"b":one},b"12345678")),
      ("gap",checkpoint({"a":ent("F32",[1],4,8)},b"12345678")),
      ("wrong count",checkpoint({"a":ent("F32",[2],0,4)},b"1234")),
      ("bad dtype",checkpoint({"a":ent("I32",[1],0,4)},b"1234")),
      ("duplicate tensor",checkpoint(b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}',b"12345678")),
      ("duplicate field",checkpoint(b'{"a":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}',b"1234")),
      ("missing comma",checkpoint(b'{"a":{"dtype":"F32" "shape":[1],"data_offsets":[0,4]}}',b"1234")),
      ("trailing comma",checkpoint(b'{"a":{"dtype":"F32","shape":[1,],"data_offsets":[0,4]}}',b"1234")),
      ("bad metadata",checkpoint({"__metadata__":{"x":1},"a":one},b"1234")),
      ("zero dimension",checkpoint({"a":ent("F32",[0],0,0)},b"")),
      ("leading zero",checkpoint(b'{"a":{"dtype":"F32","shape":[01],"data_offsets":[0,4]}}',b"1234")),
    ]
    nan=checkpoint({"bad":one},struct.pack("<I",0x7fc00001))
    inf=checkpoint({"bad":ent("F16",[1],0,2)},struct.pack("<H",0x7c00))
    with tempfile.TemporaryDirectory() as tmp:
        fixture=pathlib.Path(tmp)/"weights-fixture.safetensors"
        for mode, prefix in variants:
            def invoke(data,selector):
                fixture.write_bytes(data)
                return subprocess.run(prefix+[str(source),str(selector)],cwd=tmp,
                    capture_output=True,text=True,timeout=30)
            r=invoke(good,0)
            assert r.returncode==0 and "PASS safetensors fixture" in r.stdout,(mode,r.stdout,r.stderr)
            for name, data in bad:
                r=invoke(data,1)
                assert r.returncode!=0 and "weights: invalid or unsupported safetensors" in r.stdout+r.stderr,(mode,name,r.stdout,r.stderr)
            for data in (nan,inf):
                r=invoke(data,2)
                assert r.returncode!=0 and "weights: invalid or unsupported safetensors" in r.stdout+r.stderr,(mode,"nonfinite",r.stdout,r.stderr)
    print("PASS checkpoint fixture and 16 malformed/nonfinite cases on all selected VM paths")

if __name__=="__main__":
    main()
