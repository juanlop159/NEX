"""Verify stiff-string preflight, exact zero-rigidity parity and AVI PCM."""
import argparse,json,pathlib,subprocess,tempfile,wave
from audio_hammer_sequence_check import png,check_avi
from audio_string_pcm import invoke
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    base=dict(string=[650000,400,80000,16,1500],source=[0,5,100000],pickups=[[230000,32767],[670000,32767]],pulses=[[20,12,340000,40]])
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);wavs=[]
        free=dict(base,samples=2400)
        proc=invoke(exe,ROOT,d,"creator_string_audio.nex","run",0,"string-audio.json",free)
        assert proc.returncode==0,proc.stderr
        plain=(d/"string.wav").read_bytes()
        for rigidity in (0,100000):
            audio=dict(free,rigidity_nano_Nm2=rigidity)
            direct=[]
            for backend in ("run","interpret"):
                proc=invoke(exe,ROOT,d,"creator_string_stiff.nex",backend,-1,"string-stiff.json",audio)
                assert proc.returncode==0,proc.stderr
                path=d/"string-stiff.wav";path.unlink(missing_ok=True)
                proc=invoke(exe,ROOT,d,"creator_string_stiff.nex",backend,0,"string-stiff.json",audio)
                assert proc.returncode==0,proc.stderr
                direct.append(path.read_bytes())
            assert direct[0]==direct[1]
            if rigidity==0:assert direct[0]==plain
            else:assert direct[0]!=plain
            wavs.append(direct[0])
        job=dict(base,rigidity_nano_Nm2=100000,frames=3,fps=60)
        path=d/"resonance.wav"
        for backend in ("run","interpret"):
            path.unlink(missing_ok=True)
            def run(mode,j):return invoke(exe,ROOT,d,"creator_string_sequence.nex",backend,mode,"string-sequence.json",j)
            proc=run(-1,job);assert proc.returncode==0,proc.stderr
            manifest=json.loads(proc.stdout);assert not path.exists()
            assert manifest==dict(schema="nex-string-sequence/1",sample_rate=48000,samples_per_channel=2400,frames=3,fps=60,rigidity_nano_Nm2=100000)
            proc=run(0,job);assert proc.returncode==0,proc.stderr
            assert json.loads(proc.stdout)==manifest and path.read_bytes()==wavs[1]
            with wave.open(str(path),"rb") as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,2400)
                pcm=w.readframes(2400);assert len(pcm)==9600 and any(pcm)
            for i in range(3):(d/f"frame_{i:03}.png").write_bytes(png(i))
            avi=d/"sequence.avi";avi.unlink(missing_ok=True)
            proc=subprocess.run([str(exe),"movie",".","60","3",avi.name],cwd=d,capture_output=True,text=True,timeout=180)
            assert proc.returncode==0,proc.stderr;check_avi(avi,pcm)
            for bad in (dict(job,fps=59),dict(job,frames=1),dict(job,frames=120,fps=4)):
                path.unlink(missing_ok=True);proc=run(0,bad);assert proc.returncode!=0 and not path.exists()
    print("PASS string sequence: stiff zero-rigidity WAV parity, exact 3-frame AVI PCM, 6 refusals")
if __name__=="__main__":main()
