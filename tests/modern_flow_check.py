"""Joint-flow reference diagnostics on both NEX execution routes."""
import argparse,json,math,pathlib,random,subprocess,tempfile,os
from modern_flow_oracle import stack,rotary,rows,flat,pack
ROOT=pathlib.Path(__file__).resolve().parents[1]
def fixture():
    r=random.Random(219);heads,hd,h,out=2,8,12,6;d=heads*hd;ni,nt=4,3
    def v(n,scale=.15):return [r.uniform(-scale,scale) for _ in range(n)]
    def gains():return [1+x for x in v(hd)]
    def dual():return [v(d*3*d),gains(),gains(),v(d*d),v(d*2*h),v(h*d)]
    def single():return [v(d*(3*d+2*h)),gains(),gains(),v((d+h)*d)]
    ids=[[0,0,0,i] for i in range(nt)]+[[0,i//2,i%2,0] for i in range(ni)]
    return dict(schema='nex-modern-flow-kernel/1',mode='stack',cfg=[heads,hd,h,out,1e-6,2000],axes=[2,2,2,2],
                ids=flat(ids),img=v(ni*d,1),txt=v(nt*d,1),double=[[dual(),dual()] for _ in range(2)],
                single=[single(),single()],imod=v(6*d),tmod=v(6*d),smod=v(3*d),lastmod=v(2*d),lastw=v(d*out))
def near(a,b,eps=1e-9):
    assert len(a)==len(b)
    e=max((abs(x-y) for x,y in zip(a,b)),default=0.)
    assert e<=eps,(e,eps)
    return e
def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=pathlib.Path);p.add_argument('--route',choices=('run','interpret'));a=p.parse_args()
    exe=a.nex.resolve(strict=True);j=fixture();all_routes=[];maxerr=0.
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);path=d/'modern-flow.json'
        def call(route,obj,ok=True):
            path.write_text(json.dumps(obj,allow_nan=False));q=subprocess.run([str(exe),route,str(ROOT/'tools/creator_modern_flow_kernel.nex')],cwd=d,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=180)
            if not ok:assert q.returncode!=0;return
            assert q.returncode==0,q.stderr
            result=json.loads(q.stdout);assert result['schema']=='nex-modern-flow-result/1';return result['values']
        for route in ((a.route,) if a.route else ('run','interpret')):
            results=[]
            for obj in (j,dict(j,txt=j['txt'][16:]+j['txt'][:16]),dict(j,imod=[0.]*96,tmod=[0.]*96,smod=[0.]*48),dict(j,double=[],single=[])):
                v=call(route,obj);maxerr=max(maxerr,near(v,stack(obj)));results.append(v)
            assert results[0]!=results[1]
            near(results[2],results[3],0)
            for shape in ([2,4,6,3,2,2,3],[1,2,2,32,1,2,2]):
                x=list(range(math.prod(shape[:4])));obj=dict(schema=j['schema'],mode='pack',shape=shape,x=x)
                y=call(route,obj);near(y,pack(x,shape),0)
                z=call(route,dict(obj,mode='unpack',x=y));near(z,x,0);results.extend([y,z])
            n,heads,hd=3,24,128;axes=[32]*4;ids=[0,0,0,0,1,2,3,4,5,9,11,13];x=[math.sin(i*.013) for i in range(n*heads*hd)]
            obj=dict(schema=j['schema'],mode='rope',n=n,heads=heads,d=hd,axes=axes,ids=ids,theta=2000,inverse=0,x=x)
            y=call(route,obj);want=flat(rotary(rows(x,heads*hd),rows(ids,4),axes,heads,hd,2000))
            maxerr=max(maxerr,near(y,want));z=call(route,dict(obj,x=y,inverse=1));near(z,x);results.extend([y,z])
            call(route,dict(obj,axes=[32,32,32,30]),False)
            call(route,dict(obj,axes=[31,33,32,32]),False)
            call(route,dict(obj,ids=ids[:-1]),False)
            t=dict(schema=j['schema'],mode='time',t=.731,d=256,scale=1000,period=10000)
            y=call(route,t);phase=[t['t']*1000/10000**(i/128) for i in range(128)]
            maxerr=max(maxerr,near(y,[math.cos(v) for v in phase]+[math.sin(v) for v in phase]));results.append(y)
            call(route,dict(t,d=255),False)
            call(route,dict(j,axes=[4,4,2,2]),False)
            all_routes.append(results);print(route,'joint flow max error',maxerr,flush=True)
        if not a.route:
            for a0,b0 in zip(*all_routes):near(a0,b0)
    print('PASS joint-flow stack, zero-gate identity, context sensitivity, exact patch packing and 24-head four-axis rotary')
if __name__=='__main__':main()
