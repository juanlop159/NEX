"""Analytical MAC census for the current original-weight staged image route.

Counts dense matrix/conv products and dot/weighted-value attention terms.
Does not estimate elapsed time, memory residency, physical I/O or quality.
"""
from math import prod

def need(ok,message):
    if not ok:raise ValueError(message)

def integer(x,lo,hi):
    need(type(x) is int and lo<=x<=hi,"invalid work plan dimension")
    return x

def qwen_cpu_panel_census(n,valid,heads,kv,hd,tile):
    """Match the bounded NEX policy; count GEMM pairs and additional cached elements."""
    if not (n==512 and 256<=valid<=512 and hd==128 and tile==32 and heads==4*kv):
        return n*valid,0
    cap=min(1048576//valid,1048576//hd,50000000//(2*valid*hd))
    need(cap>=1,"invalid CPU query cap")
    first=used=pairs=0
    while first<n:
        take=min(tile-first%tile,cap,n-first)
        width=min(valid,first+take)
        cost=width*2*hd
        if width<valid and used+cost<=1048576:used+=cost
        else:width=valid
        pairs+=take*width
        first+=take
    return pairs,used

def qwen_work(g,n,valid,depth,prefix,backend=0,tile=None):
    integer(backend,0,2)
    _,d,heads,kv,hd,h,layers=g
    integer(valid,1,n);integer(depth,1,layers)
    tile=integer(min(32,n) if tile is None else tile,1,n)
    need(type(prefix) is bool,"invalid prefix mode")
    pairs=valid*(valid+1)//2+(n-valid)*valid
    out=dict(query_output=depth*2*n*d*heads*hd,
                key_value=depth*2*(valid if prefix else n)*d*kv*hd,
                feedforward=depth*3*n*d*h,
                attention=depth*2*pairs*heads*hd)
    if backend==2:
        # Count only executed rectangular panel columns, including masked
        # future entries inside each panel. Cropped columns are not computed.
        executed,_=qwen_cpu_panel_census(n,valid,heads,kv,hd,tile)
        out['attention_masked_overhead']=depth*2*(executed-pairs)*heads*hd
    return out

def klein_work(g,ni,nt,projected):
    v,c,heads,hd,h,nd,ns=g;d=heads*hd;n=ni+nt
    need(type(projected) is bool,"invalid projected mode")
    # Time embedding -> two projections -> 6+6+3+2 modulation outputs.
    return dict(input_image=ni*v*d,input_text=0 if projected else nt*c*d,
                time_modulation=256*d+18*d*d,
                double_blocks=nd*n*(4*d*d+3*d*h),
                single_blocks=ns*n*(4*d*d+3*d*h),
                attention=(nd+ns)*2*n*n*d,readout=ni*d*v)

def vae_work(g,ph,pw):
    z,groups,*rest=g;stages=rest[:4];blocks=rest[4]
    h,w=2*ph,2*pw;ci=stages[0];conv=0
    def cv(i,o,k=3):return h*w*i*o*k*k
    def res(i,o):return cv(i,o)+cv(o,o)+(cv(i,o,1) if i!=o else 0)
    conv+=cv(z,z,1)+cv(z,ci)+res(ci,ci)
    # Four attention projections plus full spatial score/value products.
    conv+=4*cv(ci,ci,1);attention=2*(h*w)**2*ci
    conv+=res(ci,ci)
    for i,co in enumerate(stages):
        for _ in range(blocks):
            conv+=res(ci,co);ci=co
        if i<3:
            h*=2;w*=2;conv+=cv(ci,ci)
    conv+=cv(ci,3)
    return dict(convolution=conv,attention=attention)

def plan(job,wall_seconds,next_stage=0,prefix=False,projected=False,max_stage_macs=None,backend=0):
    integer(backend,0,2)
    need(type(prefix) is bool and type(projected) is bool,"invalid work plan modes")
    integer(wall_seconds,1,3600)
    if max_stage_macs is not None:integer(max_stage_macs,1,10**16)
    q,k,v=(job[x] for x in ("qwen","klein","vae"))
    need(q["geometry"]==[151936,2560,32,8,128,9728,36] and q["taps"]==[9,18,27] and
         k["geometry"]==[128,7680,24,128,9216,5,20] and
         v["geometry"]==[32,32,512,512,256,128,3],"original reference geometry required")
    ph=integer(v["patch_height"],4,32);pw=integer(v["patch_width"],4,32)
    ni=ph*pw;nt=512;steps=integer(k["steps"],4,4)
    need(k["opts"][:2]==[ni,nt] and len(q["ids"])==nt,"invalid original job geometry")
    valid=integer(q["valid"],1,nt);integer(next_stage,0,steps+2)
    tile=integer(q["opts"][0],1,nt)
    context=qwen_work(q["geometry"],nt,valid,q["taps"][-1],prefix,backend,tile)
    if projected:context["klein_text_projection"]=nt*k["geometry"][1]*k["geometry"][2]*k["geometry"][3]
    flow=klein_work(k["geometry"],ni,nt,projected)
    counts=[context]+[flow]*steps+[vae_work(v["geometry"],ph,pw)]
    rows=[]
    for i,parts in enumerate(counts):
        macs=sum(parts.values())
        rows.append(dict(stage=i,kind="context" if i==0 else "decode" if i==steps+1 else "euler",
                         components=parts,macs=macs,required_macs_per_second=(macs+wall_seconds-1)//wall_seconds,
                         admitted=max_stage_macs is None or macs<=max_stage_macs))
    remaining=rows[next_stage:]
    return dict(schema="nex-klein-work-plan/1",width=16*pw,height=16*ph,valid_tokens=valid,
                prefix=prefix,projected=projected,backend=backend,wall_seconds_per_child=wall_seconds,
                max_stage_macs=max_stage_macs,next_stage=next_stage if remaining else None,
                next_stage_admitted=not remaining or remaining[0]["admitted"],
                remaining_admitted=all(x["admitted"] for x in remaining),
                total_macs=sum(x["macs"] for x in rows),remaining_macs=sum(x["macs"] for x in remaining),
                stages=rows,inference_executed=False,
                scope="logical matrix, padded convolution and attention MACs only; not a time, RSS, physical I/O or quality estimate")
