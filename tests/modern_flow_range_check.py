"""Sparse real file-range fixtures: BF16 fused projection row windows and refusal."""
import argparse,json,math,os,pathlib,struct,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=pathlib.Path);p.add_argument("--vision",action="store_true");a=p.parse_args()
    exe=a.nex.resolve(strict=True);di,co,rows=7,19,3
    # Exact dyadic BF16 values; packed OI rows are independent of JSON job.
    w=[(i%17-8)/8 for i in range(di*co)];x=[(i%11-5)/4 for i in range(rows*di)]
    raw=b"".join(struct.pack("<H",struct.unpack("<I",struct.pack("<f",v))[0]>>16) for v in w)
    header=json.dumps({"fused.weight":{"dtype":"BF16","shape":[co,di],"data_offsets":[0,len(raw)]}},separators=(",",":")).encode()
    header+=b" "*(-len(header)%8);weights=struct.pack("<Q",len(header))+header+raw
    j=dict(schema="nex-modern-flow-range/1",rows=rows,input=di,output=co,first=3,count=11,panel=4,x=x)
    want=[math.fsum(x[r*di+k]*w[c*di+k] for k in range(di)) for r in range(rows) for c in range(3,14)]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);job=d/"modern-range.json";asset=d/"modern-weights.safetensors";asset.write_bytes(weights)
        def call(route,obj,backend,ok=True):
            job.write_text(json.dumps(obj));q=subprocess.run([str(exe),route,str(ROOT/"tools/creator_modern_flow_range.nex"),str(backend)],cwd=d,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            if not ok:assert q.returncode!=0;return
            assert q.returncode==0,q.stderr;return json.loads(q.stdout)
        for route in ("run","interpret"):
            for backend in ((0,1) if a.vision else (0,)):
                for panel in (1,4,11):
                    assert call(route,dict(j,panel=panel),backend)==want
                for obj in (dict(j,first=9),dict(j,input=8),dict(j,panel=0),dict(j,count=0)):
                    call(route,obj,backend,False)
                # A nonfinite value in a selected row is rejected; outside-window data isn't read.
                offset=8+len(header)
                bad=bytearray(weights);bad[offset:offset+2]=b"\x80\x7f";asset.write_bytes(bad)
                assert call(route,j,backend)==want
                pos=offset+2*3*di;bad[pos:pos+2]=b"\x80\x7f";asset.write_bytes(bad)
                call(route,j,backend,False);asset.write_bytes(weights)
            print(route,"PASS BF16 OI row windows, uneven panels and selected-range nonfinite rejection",flush=True)
if __name__=="__main__":main()
