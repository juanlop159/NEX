"""Actual BF16 ranges: separate shards, fused offsets, tail panels and refusal."""
import argparse,json,math,os,struct,subprocess,tempfile
from pathlib import Path
from cpu_swiglu_check import oracle,error
ROOT=Path(__file__).resolve().parents[1]
def write(path,name,rows,d,values):
    raw=b''.join(struct.pack('<H',struct.unpack('<I',struct.pack('<f',v))[0]>>16) for v in values)
    header=json.dumps({name:dict(dtype='BF16',shape=[rows,d],data_offsets=[0,len(raw)])},separators=(',',':')).encode()
    header+=b' '*(-len(header)%8)
    path.write_bytes(struct.pack('<Q',len(header))+header+raw)
def case(exe,route,shape,work):
    n,d,h,tile,ff,panel=shape
    g=[((i*17)%37-18)/16 for i in range(h*d)]
    u=[((i*11)%23-11)/16 for i in range(h*d)]
    write(work/'gate.safetensors','gate',h,d,g)
    write(work/'up.safetensors','up',h,d,u)
    write(work/'fused.safetensors','fused',2*h+4,d,[7.]*(2*d)+g+[-7.]*(2*d)+u)
    frozen={p.name:p.read_bytes() for p in work.iterdir()}
    want=oracle(shape,1); ref=None
    for mode in (0,1,2):
        p=subprocess.run([str(exe),route,str(ROOT/'tools/creator_swiglu_range_check.nex'),*map(str,(*shape,mode))],cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=120)
        if mode==2:assert p.returncode!=0,p.stdout;continue
        assert p.returncode==0,p.stderr
        lines=p.stdout.decode().splitlines()
        assert len(lines)==4 and lines[0]=='NEX-SWIGLU-RANGE/1' and lines[-1]=='END NEX-SWIGLU-RANGE/1'
        selected=int(d>=768 and tile<=64 and ff>=64 and h>=4*ff and h>=2*n and n*d<=4194304)
        got=[float(x) for x in lines[2][1:-1].split()]
        assert int(lines[1])==selected and len(got)==n*h and all(math.isfinite(x) for x in got)
        assert error(got,want)<=1e-10
        if ref is None:ref=got
        else:assert got==ref
    assert frozen=={p.name:p.read_bytes() for p in work.iterdir()}
    print(route,shape,'PASS',n*h,'components, fused/separate parity and bounds refusal',flush=True)
def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);a=p.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for route in ('run','interpret'):case(exe,route,(5,9,11,2,4,3),work)
        case(exe,'run',(17,768,257,16,64,32),work)
if __name__=='__main__':main()
