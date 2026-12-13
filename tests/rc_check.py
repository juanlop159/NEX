"""Confidence gate: independent derivatives, fair constant baseline and causal deployment."""
import argparse,json,math,pathlib,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[];err=0.
        def call(b,t,*args):return subprocess.run([str(exe),b,str(ROOT/'tools'/t),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        def vals(b,t,*args):
            p=call(b,t,*args);assert p.returncode==0,p.stderr;return list(map(float,p.stdout.splitlines()))
        for b in ('run','interpret'):
            v=vals(b,'creator_rc_gradient.nex');assert len(v)==9+119*17;rows=[v[i:i+17] for i in range(9,len(v),17)]
            w=[(i-3)/5 for i in range(8)]
            def loss(w):
                e=[]
                for r in rows:
                    z=math.fsum(a*b for a,b in zip(w,r[:8]));alpha=.5+.5*z/(1+abs(z))
                    e.extend((x+alpha*(y-x)-t)**2 for x,y,t in zip(r[8:11],r[11:14],r[14:17]))
                return math.fsum(e)/len(e)
            assert abs(loss(w)-v[0])<1e-12
            for i in range(8):
                a=w.copy();c=w.copy();a[i]+=1e-6;c[i]-=1e-6
                err=max(err,abs((loss(a)-loss(c))/2e-6-v[i+1]))
            assert err<1e-8
            const=vals(b,'creator_rc_constant.nex');assert len(const)==3 and 0<const[0]<1
            dot=math.fsum((y-x)*(t-x) for r in rows for x,y,t in zip(r[8:11],r[11:14],r[14:17]));norm=math.fsum((y-x)**2 for r in rows for x,y in zip(r[8:11],r[11:14]));assert abs(const[0]-dot/norm)<1e-12
            short=vals(b,'creator_rc_probe.nex',8);assert short[:2]==[119,118] and len(short)==20
            ck=d/'rc-weights.json';ck.unlink(missing_ok=True)
            p=call(b,'creator_rc_train.nex',-1,8);assert p.returncode==0 and not ck.exists()
            p=call(b,'creator_rc_train.nex',0,8);assert p.returncode==0,p.stderr;raw=ck.read_bytes();assert json.loads(raw)['weights']==short[12:]
            for f in d.glob('*.png'):f.unlink()
            p=call(b,'creator_rc_apply_probe.nex',-1,1000);assert p.returncode==0 and not list(d.glob('*.png'))
            result=vals(b,'creator_rc_apply_probe.nex',0,1000);assert len(result)==1800;rr=[result[i:i+10] for i in range(0,len(result),10)]
            assert sum(r[1] for r in rr)==28 and sum(r[2]>0 for r in rr)==21
            for i,r in enumerate(rr):
                assert 0<=r[3]<=1
                if r[2]:j=int(r[2])-1;assert j//36<i//36 and rr[j][0] and r[1]
                if not r[1] or not r[2]:assert r[4::2]==r[5::2]
            files=[(p.name,p.read_bytes()) for p in sorted(d.glob('*.png'))];assert len(files)==15
            zero=vals(b,'creator_rc_apply_probe.nex',-1,0);assert all(zero[i+4:i+10:2]==zero[i+5:i+10:2] for i in range(0,len(zero),10))
            for f in d.glob('*.png'):f.unlink()
            for bad in ('{}','{"schema":"nex-confidence-gate/1","updates":8,"weights":[]}'):
                ck.write_text(bad);p=call(b,'creator_rc_apply_probe.nex',0,1000);assert p.returncode!=0 and not list(d.glob('*.png'))
            routes.append((v,const,short,raw,result,files))
        assert routes[0]==routes[1]
        long=vals('run','creator_rc_probe.nex',128);assert long[:2]==[119,118] and long[11]<long[3] and long[11]<long[9]
        print(f'PASS confidence: 16 gradients, max finite difference {err:.17g}, exact 8-update weights and 15 PNG pairs; four invalid checkpoints')
        print(f'held learned {long[11]:.17g}; fitted constant {routes[0][1][2]:.17g}; heuristic {long[9]:.17g}')
if __name__=='__main__':main()
