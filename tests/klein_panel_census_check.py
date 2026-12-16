"""Independent per-row census of the production Qwen panel policy."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from klein_work_plan import qwen_cpu_panel_census,qwen_work

def main():
    if not __debug__:raise SystemExit('assertions required')
    cases=0
    for valid in range(1,513):
        for tile in (16,31,32,64,512):
            for heads,kv,hd in ((32,8,128),(32,8,64),(16,8,128)):
                pairs,used=qwen_cpu_panel_census(512,valid,heads,kv,hd,tile)
                enabled=valid>=256 and tile==32 and hd==128 and heads==4*kv
                ref=sum(min(valid,32*(r//32+1)) if enabled else valid for r in range(512))
                assert pairs==ref
                assert used==(sum(x*256 for x in range(32,valid,32)) if enabled else 0)
                assert used<=1048576
                logical=sum(min(valid,r+1) for r in range(512))
                g=[151936,2560,heads,kv,hd,9728,36]
                assert qwen_work(g,512,valid,27,True,2,tile)['attention_masked_overhead']==(ref-logical)*2*27*heads*hd
                cases+=1
    print('PASS',cases,'independent panel configurations')
    for valid in (256,512):
        pairs,used=qwen_cpu_panel_census(512,valid,32,8,128,32)
        print(valid,512*valid,pairs,used,(512*valid-pairs)*2*27*32*128)
if __name__=='__main__':main()
