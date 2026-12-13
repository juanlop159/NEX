"""Independent finite differences, actual training and temporal PNG parity."""
import argparse,math,pathlib,subprocess,tempfile,wave
from film_test_io import read
ROOT=pathlib.Path(__file__).resolve().parents[1]
def reference_gradient():
    seed=17;w=[]
    for _ in range(75):
        seed=seed*16807%2147483647;w.append((2*seed/2147483647-1)*.2)
    x,y,t=.23,-.41,.5;f=[1,x,y,t,x*y,x*t,y*t,x*x,y*y]
    s=1/(1+5*((x-.55*t)**2+(y+.18*t)**2))
    target=[.08+.78*s,.16+.4*s+.06*y,.46-.3*s+.08*x]
    def loss(w):
        h=[sum(a*b for a,b in zip(w[j*9:j*9+9],f)) for j in range(6)]
        h=[z/(1+abs(z)) for z in h]
        o=[w[54+c*7]+sum(a*b for a,b in zip(w[55+c*7:61+c*7],h)) for c in range(3)]
        return sum((a-b)**2 for a,b in zip(o,target))/3
    g=[]
    for i in range(75):
        a=w.copy();b=w.copy();a[i]+=1e-6;b[i]-=1e-6
        g.append((loss(a)-loss(b))/2e-6)
    return g

def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True);want=reference_gradient()
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[];err=0.
        def call(backend,tool,*args):
            return subprocess.run([str(exe),backend,str(ROOT/"tools"/tool),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        names=[f"frame_{i:03}.png" for i in range(3)]
        for backend in ("run","interpret"):
            p=call(backend,"creator_original_gradient.nex");assert p.returncode==0,p.stderr
            g=list(map(float,p.stdout.splitlines()));assert len(g)==75
            err=max(err,max(abs(a-b) for a,b in zip(g,want)));assert err<1e-8
            for name in names:(d/name).unlink(missing_ok=True)
            p=call(backend,"creator_original_field.nex",-1,17,1200,16);assert p.returncode==0 and not list(d.glob("*.png")),p.stderr
            p=call(backend,"creator_original_field.nex",0,17,1200,16);assert p.returncode==0,p.stderr
            v=list(map(float,p.stdout.splitlines()));assert len(v)==78 and all(map(math.isfinite,v))
            assert v[1]<v[0]*.1 and v[2]<.02
            pixels=[read(d/name,16,16) for name in names];assert len(set(pixels))==3
            routes.append((p.stdout,[(d/name).read_bytes() for name in names]))
            for name in names:(d/name).unlink()
            for mode,seed,steps,side in [(0,0,1200,16),(0,17,4097,16),(0,17,1200,65),(1,17,1200,16)]:
                p=call(backend,"creator_original_field.nex",mode,seed,steps,side)
                assert p.returncode!=0 and not list(d.glob("*.png"))
        assert routes[0]==routes[1]
        for name,data in zip(names,routes[0][1]):(d/name).write_bytes(data)
        p=call("run","creator_original_silence.nex",3,24);assert p.returncode==0,p.stderr
        with wave.open(str(d/"resonance.wav"),"rb") as f:
            assert (f.getnchannels(),f.getframerate(),f.getsampwidth(),f.getnframes())==(2,48000,2,6000)
            assert not any(f.readframes(6000))
        p=subprocess.run([str(exe),"movie",".","24","3","original.avi"],cwd=d,capture_output=True,text=True,timeout=180)
        assert p.returncode==0,p.stderr
        data=(d/"original.avi").read_bytes();assert data[:4]==b"RIFF" and data[8:12]==b"AVI "
    print(f"PASS original field: 150 gradients, maximum absolute error {err:.17g}, exact 75 weights and three PNGs across routes, eight invalid jobs refused")
if __name__=="__main__":main()
