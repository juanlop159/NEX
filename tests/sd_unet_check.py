"""Independent scalar NCHW U-Net oracle, original SD1.5 topology at reduced widths."""
import math,pathlib,struct,subprocess,sys,tempfile
from weights_check import checkpoint,ent
WIDTHS=(4,6,8,8); G=2; HEADS=2; CD=5; TD=16
def fixture():
    specs=[]
    def affine(n,di,do,k=0,bias=True):
        specs.append((n+".weight",(do,di,k,k) if k else (do,di)))
        if bias: specs.append((n+".bias",(do,)))
    def norm(n,c):
        specs.extend(((n+".weight",(c,)),(n+".bias",(c,))))
    def res(n,ci,co):
        norm(n+".norm1",ci); affine(n+".conv1",ci,co,3)
        affine(n+".time_emb_proj",TD,co); norm(n+".norm2",co)
        affine(n+".conv2",co,co,3)
        if ci!=co: affine(n+".conv_shortcut",ci,co,1)
    def att(n,c):
        norm(n+".norm",c); affine(n+".proj_in",c,c,1)
        b=n+".transformer_blocks.0."
        for j in (1,2,3): norm(b+f"norm{j}",c)
        for j,ctx in ((1,c),(2,CD)):
            a=b+f"attn{j}."
            affine(a+"to_q",c,c,bias=False)
            for k in ("to_k","to_v"): affine(a+k,ctx,c,bias=False)
            affine(a+"to_out.0",c,c)
        affine(b+"ff.net.0.proj",c,8*c); affine(b+"ff.net.2",4*c,c)
        affine(n+".proj_out",c,c,1)
    affine("time_embedding.linear_1",WIDTHS[0],TD); affine("time_embedding.linear_2",TD,TD)
    c=WIDTHS[0]; affine("conv_in",2,c,3); skips=[c]
    for level,co in enumerate(WIDTHS):
        p=f"down_blocks.{level}."
        for j in range(2):
            res(p+f"resnets.{j}",c,co); c=co
            if level<3: att(p+f"attentions.{j}",c)
            skips.append(c)
        if level<3: affine(p+"downsamplers.0.conv",c,c,3); skips.append(c)
    res("mid_block.resnets.0",c,c); att("mid_block.attentions.0",c); res("mid_block.resnets.1",c,c)
    for level,co in enumerate(reversed(WIDTHS)):
        p=f"up_blocks.{level}."
        for j in range(3):
            res(p+f"resnets.{j}",c+skips.pop(),co); c=co
            if level>0: att(p+f"attentions.{j}",c)
        if level<3: affine(p+"upsamplers.0.conv",c,c,3)
    assert not skips
    norm("conv_norm_out",c); affine("conv_out",c,2,3)
    assert len(specs)==686,len(specs)
    header={}; payload=bytearray(); p={}
    for i,(name,shape) in enumerate(specs):
        values=[1+((j+i)%7-3)/32 if "norm" in name and name.endswith(".weight") else ((i*13+j*7+j*j*3)%41-20)/128 for j in range(math.prod(shape))]
        start=len(payload); payload.extend(struct.pack("<"+"e"*len(values),*values))
        header[name]=ent("F16",list(shape),start,len(payload)); p[name]=(shape,values)
    return checkpoint(header,payload),p
def reference(p,change,initial=None,timestep=21,context=None,side=8):
    def vals(n): return p[n][1]
    def silu(v): return v/(1+math.exp(-v))
    def lin(rows,n):
        sh,w=p[n+".weight"]; do,di=sh[:2]; b=vals(n+".bias") if n+".bias" in p else [0]*do
        return [[math.fsum(r[j]*w[i*di+j] for j in range(di))+b[i] for i in range(do)] for r in rows]
    def add(a,b): return [[x+y for x,y in zip(r,s)] for r,s in zip(a,b)]
    def norm(rows,n,groups=None,eps=1e-5,activation=False):
        c=len(rows[0]); out=[[0]*c for _ in rows]; g=vals(n+".weight"); b=vals(n+".bias")
        regions=([[(r,j) for r in range(len(rows)) for j in range(k*c//groups,(k+1)*c//groups)] for k in range(groups)]
                 if groups else [[(r,j) for j in range(c)] for r in range(len(rows))])
        for ids in regions:
            mean=math.fsum(rows[r][j] for r,j in ids)/len(ids)
            den=math.sqrt(math.fsum((rows[r][j]-mean)**2 for r,j in ids)/len(ids)+eps)
            for r,j in ids:
                z=(rows[r][j]-mean)/den*g[j]+b[j]; out[r][j]=silu(z) if activation else z
        return out
    def conv(a,n,h,stride=1):
        (co,ci,k,_),w=p[n+".weight"]; b=vals(n+".bias"); out=[]
        for y in range(0,h,stride):
            for x in range(0,h,stride):
                row=[]
                for o in range(co):
                    row.append(b[o]+math.fsum(a[yy*h+xx][i]*w[((o*ci+i)*k+dy)*k+dx]
                        for i in range(ci) for dy in range(k) for dx in range(k)
                        for yy,xx in [(y+dy-k//2,x+dx-k//2)] if 0<=yy<h and 0<=xx<h))
                out.append(row)
        return out
    t=[math.cos(timestep*math.exp(-math.log(10000)*i/2)) for i in range(2)]+[math.sin(timestep*math.exp(-math.log(10000)*i/2)) for i in range(2)]
    time=lin([[silu(v) for v in lin([t],"time_embedding.linear_1")[0]]],"time_embedding.linear_2")[0]
    ctx=[[(i*11%23-11)/16 for i in range(r*5,r*5+5)] for r in range(3)]
    if context is not None: ctx=[list(r) for r in context]
    if change: ctx[0][4]+=1
    def res(a,n,h):
        y=conv(norm(a,n+".norm1",G,activation=True),n+".conv1",h)
        z=lin([[silu(v) for v in time]],n+".time_emb_proj")[0]
        y=conv(norm([[a+b for a,b in zip(r,z)] for r in y],n+".norm2",G,activation=True),n+".conv2",h)
        return add(y,conv(a,n+".conv_shortcut",h) if n+".conv_shortcut.weight" in p else a)
    def attention(a,context,n):
        q,k,v=lin(a,n+".to_q"),lin(context,n+".to_k"),lin(context,n+".to_v"); hd=len(q[0])//HEADS; out=[]
        for row in q:
            z=[]
            for head in range(HEADS):
                ix=range(head*hd,(head+1)*hd)
                scores=[math.fsum(row[j]*key[j] for j in ix)/math.sqrt(hd) for key in k]
                e=[math.exp(s-max(scores)) for s in scores]; den=math.fsum(e)
                z.extend(math.fsum(e[i]*v[i][j] for i in range(len(e)))/den for j in ix)
            out.append(z)
        return lin(out,n+".to_out.0")
    def att(a,n,h):
        y=conv(norm(a,n+".norm",G,1e-6),n+".proj_in",h); b=n+".transformer_blocks.0."
        u=norm(y,b+"norm1"); y=add(y,attention(u,u,b+"attn1"))
        y=add(y,attention(norm(y,b+"norm2"),ctx,b+"attn2"))
        ff=lin(norm(y,b+"norm3"),b+"ff.net.0.proj"); half=len(ff[0])//2
        ff=[[r[j]*r[j+half]*.5*math.erfc(-r[j+half]/math.sqrt(2)) for j in range(half)] for r in ff]
        return add(a,conv(add(y,lin(ff,b+"ff.net.2")),n+".proj_out",h))
    trace=[]
    def mark(a): trace.extend((len(a)*len(a[0]),a[0][0],a[-1][-1]))
    mark([time]); h=side
    x=[[(i*7%31-15)/16 for i in range(r*2,r*2+2)] for r in range(side*side)]
    if initial is not None: x=[initial[i:i+2] for i in range(0,len(initial),2)]
    y=conv(x,"conv_in",h); mark(y); skips=[y]
    for level in range(4):
        b=f"down_blocks.{level}."
        for j in range(2):
            y=res(y,b+f"resnets.{j}",h)
            if level<3: y=att(y,b+f"attentions.{j}",h)
            skips.append(y); mark(y)
        if level<3:
            y=conv(y,b+"downsamplers.0.conv",h,2); h//=2; skips.append(y); mark(y)
    y=res(y,"mid_block.resnets.0",h); mark(y)
    y=att(y,"mid_block.attentions.0",h); mark(y)
    y=res(y,"mid_block.resnets.1",h); mark(y)
    for level in range(4):
        b=f"up_blocks.{level}."
        for j in range(3):
            skip=skips.pop(); y=res([a+b for a,b in zip(y,skip)],b+f"resnets.{j}",h)
            if level>0: y=att(y,b+f"attentions.{j}",h)
            mark(y)
        if level<3:
            y=[y[(r//2)*h+x//2] for r in range(2*h) for x in range(2*h)]; h*=2
            y=conv(y,b+"upsamplers.0.conv",h); mark(y)
    assert not skips and h==side
    y=conv(norm(y,"conv_norm_out",G,activation=True),"conv_out",h); mark(y)
    assert len(trace)==96
    return trace+[v for r in y for v in r]
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_unet.nex").resolve(); data,p=fixture()
    a,b=reference(p,False),reference(p,True); assert len(a)==len(b)==224
    assert sum(abs(x-y) for x,y in zip(a[96:],b[96:]))>1e-6
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr,r.stdout[-1000:])
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD complete bounded topology"
            got=list(map(float,lines[:-1])); assert len(got)==448
            for i,(x,y) in enumerate(zip(got,a+b)): assert math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8),(mode,i,x,y)
            opt=subprocess.run(prefix+[str(src),"6"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert opt.returncode==0,(mode,opt.stderr)
            assert opt.stdout==r.stdout,"shared backend changed full U-Net output"
            for policy in (8,9):
                cached=subprocess.run(prefix+[str(src),str(policy)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert cached.returncode==0,(mode,policy,cached.stderr)
                assert cached.stdout==r.stdout,"packed cache changed full U-Net output"
            for n in (1,2,3,4,7):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS SD U-Net: 686 original-layout synthetic tensors, 64 stage records, 256 epsilon values, five refusals; exact full-graph shared-backend and packed-cache parity")
if __name__=="__main__": main()
