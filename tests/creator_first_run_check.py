"""Verify actual first-run artifacts and refusal of existing outputs."""
import json,os,pathlib,struct,subprocess,sys,tempfile,wave
ROOT=pathlib.Path(__file__).resolve().parents[1]
def need(ok,msg):
    if not ok:raise AssertionError(msg)
def png(path,w,h):
    raw=path.read_bytes()
    need(raw[:8]==b'\x89PNG\r\n\x1a\n' and raw[12:16]==b'IHDR','PNG signature')
    need(struct.unpack('>II',raw[16:24])==(w,h),'PNG geometry')
def verify(out):
    need((out/'SUCCESS.txt').is_file(),'missing completion marker')
    png(out/'aurora.png',64,40);png(out/'preview.png',64,48)
    frames=sorted(out.glob('frame_*.png'));need(len(frames)==6,'frame count')
    for frame in frames:png(frame,64,48)
    need((out/'preview.png').read_bytes()==frames[2].read_bytes(),'preview parity')
    need(frames[0].read_bytes()!=frames[-1].read_bytes(),'static video')
    with wave.open(str(out/'resonance.wav'),'rb') as w:
        need((w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,24000),'audio geometry')
        need(w.readframes(24000)==bytes(96000),'silence')
    raw=(out/'first-run.avi').read_bytes()
    need(raw[:4]==b'RIFF' and raw[8:12]==b'AVI ' and struct.unpack_from('<I',raw,4)[0]==len(raw)-8,'AVI container')
    def chunks(start,end):
        while start<end:
            need(start+8<=end,'truncated chunk')
            tag=raw[start:start+4];n=struct.unpack_from('<I',raw,start+4)[0];body=start+8
            need(body+n<=end,'chunk overrun')
            yield tag,body,n
            start=body+n+n%2
        need(start==end,'chunk alignment')
    movi=[(body,n) for tag,body,n in chunks(12,len(raw)) if tag==b'LIST' and raw[body:body+4]==b'movi']
    need(len(movi)==1,'AVI movi list')
    body,n=movi[0];packets=list(chunks(body+4,body+n))
    need([tag for tag,_,_ in packets]==[b'00dc',b'01wb']*6,'AVI packet order')
    need(all(n==16000 and raw[body:body+n]==bytes(n) for tag,body,n in packets if tag==b'01wb'),'AVI PCM')

def main():
    if len(sys.argv)==3 and sys.argv[1]=='--verify-existing':
        verify(pathlib.Path(sys.argv[2]).resolve(strict=True))
        print('PASS existing first-run media: independent checks')
        return
    if len(sys.argv)!=2:raise SystemExit('usage: creator_first_run_check.py NEX | --verify-existing DIR')
    exe=pathlib.Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        out=pathlib.Path(tmp)/'first-run'
        cmd=['sh',str(ROOT/'tools'/'creator-first-run.sh'),str(exe),str(out)]
        q=subprocess.run(cmd,capture_output=True,text=True,timeout=900)
        need(q.returncode==0,(q.stdout,q.stderr))
        verify(out)
        before={p.name:p.read_bytes() for p in out.iterdir()}
        retry=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
        need(retry.returncode!=0 and before=={p.name:p.read_bytes() for p in out.iterdir()},'existing output mutation')
    print('PASS first-run: actual PNGs, preview parity, six frames, exact PCM, AVI packets and no overwrite')
if __name__=='__main__':main()
