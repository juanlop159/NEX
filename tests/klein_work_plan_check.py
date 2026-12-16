"""Independent MAC count checks and admission boundary for original jobs."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_work_plan import qwen_work,klein_work,vae_work,plan

def job(w,h,valid):
    return dict(qwen=dict(geometry=[151936,2560,32,8,128,9728,36],taps=[9,18,27],opts=[32,64,128,0],ids=[0]*512,valid=valid),
                klein=dict(geometry=[128,7680,24,128,9216,5,20],steps=4,opts=[w*h//256,512,16,64,128,0]),
                vae=dict(geometry=[32,32,512,512,256,128,3],patch_width=w//16,patch_height=h//16))

def reject(*args):
    try:plan(*args)
    except ValueError:return
    raise AssertionError("expected refusal")

def main():
    if not __debug__:raise SystemExit("assertions required")
    # Independent row-by-row causal pair count.
    for n in (1,3,17,512):
        for valid in {1,n,max(1,n//2)}:
            g=[99,6,2,1,4,9,5]
            for prefix in (False,True):
                actual=qwen_work(g,n,valid,3,prefix)
                expected=sum(2*4*2*min(i+1,valid) for i in range(n))*3
                assert actual["attention"]==expected
                assert actual["key_value"]==sum(2*6*4 for _ in range(valid if prefix else n))*3
    # 1x1 patch, one channel at every level, one residual per level.
    # conv totals derived from per-resolution layer census.
    # 2x2: postquant 1, conv_in 9, two mid residuals 36,
    # four attention projections 4, up-block residual 18.
    # Each upscale convolution is counted at the new spatial size.
    expected=4*(1+9+36+4+18)+16*27+64*27+256*(9+18+27)
    assert vae_work([1,1,1,1,1,1,1],1,1)==dict(convolution=expected,attention=32)
    tiny=klein_work([4,6,1,8,11,1,1],3,2,False)
    assert tiny["input_text"]==96 and tiny["readout"]==96
    assert tiny["time_modulation"]==256*8+18*64
    assert tiny["double_blocks"]==5*(4*64+3*8*11) and tiny["single_blocks"]==tiny["double_blocks"]
    assert tiny["attention"]==2*2*25*8
    for w,h in ((64,64),(128,128),(512,384),(512,512)):
        j=job(w,h,64);base=plan(j,3600);fast=plan(j,3600,0,True,True)
        assert len(fast["stages"])==6
        assert base["total_macs"]-fast["total_macs"]==63417876480+36238786560
        assert base["stages"][-1]==fast["stages"][-1]
        for i,row in enumerate(fast["stages"]):
            cap=row["macs"]
            assert plan(j,3600,i,True,True,cap)["next_stage_admitted"]
            assert not plan(j,3600,i,True,True,cap-1)["next_stage_admitted"]
            assert (row["required_macs_per_second"]-1)*3600<cap<=row["required_macs_per_second"]*3600
        assert plan(j,3600,6,True,True,1)["remaining_macs"]==0
        print(w,h,"reference MACs",base["total_macs"],"optimized MACs",fast["total_macs"],"stages",[r["macs"] for r in fast["stages"]])
    j=job(128,128,64)
    for args in ((j,0),(j,3601),(j,60,7),(j,60,0,1),(j,60,0,False,False,0),(j,60,0,False,False,True)):
        reject(*args)
    j["qwen"]["valid"]=0;reject(j,60)
    print("PASS original reference MAC census, independent small geometry and strict per-stage admission")
if __name__=="__main__":main()
