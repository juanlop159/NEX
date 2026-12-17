"""Actual range-backed projection with exact BF16 dot-product oracle."""
import argparse,json,os,struct,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def check(exe,route,shape,work):
    n,di,dout,first,count,tile,panel=shape
    path=work/'weight.safetensors'
    w=[((i*17)%37-18)/16 for i in range(di*dout)]
    raw=b''.join(struct.pack('<H',struct.unpack('<I',struct.pack('<f',v))[0]>>16) for v in w)
    header=json.dumps(dict(weight=dict(dtype='BF16',shape=[dout,di],data_offsets=[0,len(raw)])),separators=(',',':')).encode()
    header+=b' '*(-len(header)%8);frozen=struct.pack('<Q',len(header))+header+raw
    path.write_bytes(frozen)
    x=[((i*13)%31-15)/8 for i in range(n*di)]
    want=[sum(x[r*di+k]*w[o*di+k] for k in range(di)) for r in range(n) for o in range(first,first+count)]
    p=subprocess.run([str(exe),route,str(ROOT/'tools/creator_projection_range_check.nex'),*map(str,shape)],cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=120)
    assert p.returncode==0,p.stderr
    lines=p.stdout.decode().splitlines()
    assert len(lines)==4 and lines[0]=='NEX-RANGE-PROJECTION/1' and lines[-1]=='END NEX-RANGE-PROJECTION/1'
    got=[float(v) for v in lines[2][1:-1].split()]
    block=min(panel,1048576//di,50000000//(tile*di))
    selected=int(di>=768 and tile<=64 and count>=4*block and count>=2*n and n*di<=4194304)
    assert int(lines[1])==selected and got==want and path.read_bytes()==frozen
    print(route,shape,'selected',selected,'PASS',len(got),'exact components',flush=True)

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);a=p.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for route in ('run','interpret'):check(exe,route,(5,9,11,2,7,2,3),work)
        # Nonzero offset, tail tile, tail panel, positive selection.
        check(exe,'run',(17,768,260,3,257,16,64),work)
        # Width too small to amortize the transpose.
        check(exe,'run',(17,768,70,3,65,16,64),work)
if __name__=='__main__':main()
