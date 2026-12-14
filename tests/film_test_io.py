"""Tiny independent RGB8 PNG fixture encoder/decoder and NEX process helpers."""
import os,pathlib,struct,subprocess,zlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
def chunk(tag,data):
    return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
def write(path,w,h,rgb):
    data=bytes(rgb);assert len(data)==w*h*3
    raw=b''.join(b'\0'+data[y*w*3:(y+1)*w*3] for y in range(h))
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
def read(path,w,h):
    data=path.read_bytes();assert data[:8]==b'\x89PNG\r\n\x1a\n';at=8;parts=[]
    while at<len(data):
        n=struct.unpack_from('>I',data,at)[0];tag=data[at+4:at+8];payload=data[at+8:at+8+n]
        assert zlib.crc32(tag+payload)&0xffffffff==struct.unpack_from('>I',data,at+8+n)[0]
        if tag==b'IHDR':assert struct.unpack('>IIBBBBB',payload)==(w,h,8,2,0,0,0)
        if tag==b'IDAT':parts.append(payload)
        at+=12+n
    raw=zlib.decompress(b''.join(parts));stride=w*3;assert len(raw)==(stride+1)*h
    prev=bytearray(stride);out=bytearray()
    for y in range(h):
        offset=y*(stride+1);f=raw[offset];row=bytearray(raw[offset+1:offset+1+stride]);assert f in range(5)
        for i in range(stride):
            a=row[i-3] if i>=3 else 0;b=prev[i];c=prev[i-3] if i>=3 else 0
            if f==1:v=a
            elif f==2:v=b
            elif f==3:v=(a+b)//2
            elif f==4:
                p=a+b-c;pa,pb,pc=abs(p-a),abs(p-b),abs(p-c);v=a if pa<=pb and pa<=pc else b if pb<=pc else c
            else:v=0
            row[i]=(row[i]+v)&255
        out.extend(row);prev=row
    return bytes(out)
def gray(values):return bytes(v for x in values for v in (x,x,x))
def depth(values):return b''.join(int(x).to_bytes(3,'big') for x in values)
def test_timeout():
    # Explicit diagnostic opt-in; default contract remains 180 seconds.
    raw=os.environ.get('NEX_TEST_TIMEOUT_SECONDS','180')
    value=int(raw);assert 1<=value<=1800
    return value
def run(exe,backend,tool,d,*args):
    return subprocess.run([str(exe),backend,str(ROOT/'tools'/tool),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=test_timeout())
def clear(d,names):
    for name in names:(d/name).unlink(missing_ok=True)
