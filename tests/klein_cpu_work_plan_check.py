"""Count rectangular masked GEMM MACs and enforce exact CPU admission."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from klein_work_plan import qwen_work,plan

def job(w,h,valid):
    return dict(qwen=dict(geometry=[151936,2560,32,8,128,9728,36],taps=[9,18,27],opts=[32,64,128,0],ids=[0]*512,valid=valid),
                klein=dict(geometry=[128,7680,24,128,9216,5,20],steps=4,opts=[w*h//256,512,16,64,128,0]),
                vae=dict(geometry=[32,32,512,512,256,128,3],patch_width=w//16,patch_height=h//16))

def main():
    if not __debug__:raise SystemExit('assertions required')
    count=0
    for n in (1,3,17,512):
        for valid in range(1,n+1):
            g=[99,6,2,1,4,9,5]
            for prefix in (False,True):
                base=qwen_work(g,n,valid,3,prefix,0)
                cpu=qwen_work(g,n,valid,3,prefix,2)
                pairs=sum(min(valid,r+1) for r in range(n));mult=2*3*2*4
                assert cpu['attention']==pairs*mult
                assert cpu['attention_masked_overhead']==sum(max(0,valid-r-1) for r in range(n))*mult
                assert cpu['attention']+cpu['attention_masked_overhead']==n*valid*mult
                assert {k:v for k,v in cpu.items() if k!='attention_masked_overhead'}==base
                assert qwen_work(g,n,valid,3,prefix,1)==base
                count+=1
    for w,h in ((64,64),(128,128),(512,384),(512,512)):
        for valid in (1,64,512):
            j=job(w,h,valid);base=plan(j,3600,0,True,True);cpu=plan(j,3600,0,True,True,backend=2)
            # Independent per-query count of columns in its enclosing panel.
            executed=sum(min(valid,32*(r//32+1)) if valid>=256 else valid for r in range(512))
            logical=sum(min(valid,r+1) for r in range(512))
            overhead=27*2*32*128*(executed-logical)
            assert cpu['backend']==2 and cpu['total_macs']-base['total_macs']==overhead
            assert cpu['stages'][1:]==base['stages'][1:]
            cap=cpu['stages'][0]['macs']
            assert plan(j,3600,0,True,True,cap,2)['next_stage_admitted']
            assert not plan(j,3600,0,True,True,cap-1,2)['next_stage_admitted']
            if overhead:
                assert plan(j,3600,0,True,True,cap-1,0)['next_stage_admitted']
            assert plan(j,3600,1,True,True,backend=2)['remaining_macs']==base['remaining_macs']-base['stages'][0]['macs']
            print(w,h,valid,'masked MACs',overhead,'context MACs',cap)
    for bad in (-1,3,True,2.0):
        try:plan(job(64,64,64),3600,backend=bad)
        except ValueError:pass
        else:raise AssertionError('invalid backend admitted')
    print('PASS',count,'independent causal work configurations; 12 original job admission cases')
if __name__=='__main__':main()
