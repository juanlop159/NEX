"""Structural AVI validation independent of render/report dependencies."""
import struct

def chunks(data,start,end):
    while start<end:
        assert end-start>=8
        tag,size=struct.unpack_from("<4sI",data,start)
        body=start+8
        assert body+size+size%2<=end
        yield tag,body,size
        start=body+size+size%2
    assert start==end

def check_avi(path,count,fps,pcm=None):
    from sd15_sequence_audio import sample_count
    samples=sample_count(count,fps)
    if pcm is None: pcm=bytes(samples*4)
    assert len(pcm)==samples*4
    cursor=0
    data=path.read_bytes()
    assert len(data)>=12 and data[:4]==b"RIFF" and data[8:12]==b"AVI "
    assert struct.unpack_from("<I",data,4)[0]==len(data)-8
    movi=[(b,s) for t,b,s in chunks(data,12,len(data)) if t==b"LIST" and s>=4 and data[b:b+4]==b"movi"]
    assert len(movi)==1
    b,s=movi[0]
    packets=list(chunks(data,b+4,b+s))
    assert [t for t,_,_ in packets]==[b"00dc",b"01wb"]*count
    for t,b,s in packets:
        if t==b"00dc":
            assert s>=4 and data[b:b+2]==b"\xff\xd8" and data[b+s-2:b+s]==b"\xff\xd9"
        else:
            assert s==4*48000//fps and data[b:b+s]==pcm[cursor:cursor+s]
            cursor+=s
    assert cursor==len(pcm)

