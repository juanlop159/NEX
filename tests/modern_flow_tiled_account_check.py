"""Capacity model executed in NEX without allocating full model or weights."""
import argparse,os,pathlib,subprocess
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=pathlib.Path);a=p.parse_args()
    exe=a.nex.resolve(strict=True);n,heads,hd,h,tile,panel,ff=1280,24,128,9216,128,341,256
    d=heads*hd;w=3*d+2*h
    want=[n,d,w,10,n*w,tile*d,n*hd,tile*ff,min(panel,1048576//d,50000000//(tile*d))*d,
          n*d*w+n*d*(d+h)+2*n*n*d,3*n*d,n*ff]
    for route in ("run","interpret"):
        def call(args):return subprocess.run([str(exe),route,str(ROOT/"tools/creator_modern_tiled_account.nex"),*map(str,args)],
                                     capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
        q=call([n,heads,hd,h,tile,panel,ff]);assert q.returncode==0,q.stderr
        r=[float(v) for v in q.stdout.decode().strip()[1:-1].replace(","," ").split()]
        assert r==want,(r,want)
        assert r[4]>1048576 and max(r[5:9])<=1048576
        for args in ([n,heads,hd,h,512,panel,ff],[n,heads,hd,h,1,panel,ff],[n,heads,hd,h,tile,0,ff],[n,heads,hd,h,tile,panel,0]):
            assert call(args).returncode!=0
        print(route,"capacity",r,flush=True)
    print("PASS declared large geometry capacity; logical counts only, no measured allocation")
if __name__=="__main__":main()
