"""Shared exact WAV metadata/PCM oracle for opt-in string audio tools."""
import json,math,struct,subprocess,wave
def invoke(exe,root,d,tool,backend,mode,jobname,job):
    (d/jobname).write_text(json.dumps(job))
    return subprocess.run([str(exe),backend,str(root/"tools"/tool),str(mode)],cwd=d,capture_output=True,text=True,timeout=180)
def pcm_check(path,count,expected):
    with wave.open(str(path),"rb") as w:
        assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,count)
        raw=w.readframes(count)
    assert len(raw)==count*4 and len(expected)==count*2
    assert all(abs(v[0]-x*32767)<=1.01 for v,x in zip(struct.iter_unpack("<h",raw),expected))
    return path.read_bytes()
def postprocess(rows,count):
    ramp=max(1,(count-1)//2); out=[]
    for i,row in enumerate(rows):
        fade=min(1,i/min(96,ramp),(count-1-i)/min(480,ramp))
        out.extend(v*fade for v in row)
    assert len(out)==2*count
    peak=max(.95,max(map(abs,out)));return [v*.95/peak for v in out]
def ledger(got,want):
    assert got.keys()==want.keys()
    assert all(math.isclose(got[k],v,abs_tol=1e-12,rel_tol=1e-8) for k,v in want.items())
