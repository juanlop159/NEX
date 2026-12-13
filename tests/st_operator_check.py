"""Independent convolution and attention numerical conformance."""
import argparse,pathlib,subprocess
from st_oracle import conv_fixture,network_gradient,sample,predict,mse
from st_attention_oracle import fixture
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    def call(b,t,*args):
        return subprocess.run([str(exe),b,str(ROOT/"tools"/t),*map(str,args)],capture_output=True,text=True,timeout=180)
    total=0;err=0.
    def compare(tool,args,want):
        nonlocal total,err
        results=[]
        for b in ("run","interpret"):
            p=call(b,tool,*args);assert p.returncode==0,p.stderr
            got=list(map(float,p.stdout.splitlines()));assert len(got)==len(want)
            err=max(err,max(abs(a-b) for a,b in zip(got,want)));assert err<1e-8
            total+=len(got);results.append(p.stdout)
        assert results[0]==results[1]
        return list(map(float,results[0].splitlines()))
    for shape,ci,co in [((1,2,3),1,2),((2,3,4),2,3),((3,2,2),4,1),((2,2,2),4,4)]:
        compare("creator_st_conv_probe.nex",(*shape,ci,co),conv_fixture(shape,ci,co))
    compare("creator_st_probe.nex",(0,),network_gradient())
    for case in [(1,1,0,0,1,1),(3,2,1,1,3,2),(3,2,2,0,4,3),(2,3,0,0,2,4)]:
        want,mask=fixture(*case);got=compare("creator_st_attention_probe.nex",case,want)
        n=case[0]*case[1];prob=got[n*case[-1]:n*case[-1]+n*n]
        for i in range(n):
            assert abs(sum(prob[i*n:(i+1)*n])-1)<1e-12
            assert all(prob[i*n+j]==0 for j in range(n) if not mask[i][j])
    routes=[]
    for b in ("run","interpret"):
        p=call(b,"creator_st_probe.nex",1,8);assert p.returncode==0,p.stderr;routes.append(p.stdout)
        for tool,args in [("creator_st_conv_probe.nex",(0,2,2,1,1)),("creator_st_conv_probe.nex",(1,2,2,5,1)),("creator_st_attention_probe.nex",(8,8,1,0,2,2)),("creator_st_attention_probe.nex",(2,2,1,2,2,2))]:
            p=call(b,tool,*args);assert p.returncode!=0 and not p.stdout
    assert routes[0]==routes[1]
    p=call("run","creator_st_probe.nex",1,256);assert p.returncode==0,p.stderr
    vals=list(map(float,p.stdout.splitlines()));assert len(vals)==34
    x,y=sample((3,4,4),71,.35,-.45)
    assert abs(mse(predict((3,4,4),x,vals[3:]),y)-vals[2])<1e-12
    assert vals[2]<.6*vals[1] and vals[2]<.6*vals[0]
    print(f"PASS spatiotemporal operators: {total} independent values, max error {err:.17g}; 8-step exact training parity; 256-step run held error {vals[2]:.17g}")
if __name__=="__main__":main()
