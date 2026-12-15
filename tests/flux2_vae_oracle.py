"""Independent small dense FLUX.2 decoder oracle; HWC input/output."""
import math

def rows(a,c):
    return [a[i:i+c] for i in range(0,len(a),c)]
def flat(a):
    return [v for row in a for v in row]
def add(a,b):
    return [x+y for x,y in zip(a,b)]
def silu(a):
    return [x/(1+math.exp(-x)) for x in a]

def unpatch(x,ph,pw,z,mean,var):
    return [x[((y//2)*pw+xx//2)*4*z+4*c+2*(y%2)+xx%2]
            * math.sqrt(var[4*c+2*(y%2)+xx%2]+1e-4)+mean[4*c+2*(y%2)+xx%2]
            for y in range(2*ph) for xx in range(2*pw) for c in range(z)]

def groupnorm(x,h,w,c,groups,gain,bias):
    width=c//groups
    sections=[[x[p*c+ch] for ch in range(g*width,(g+1)*width) for p in range(h*w)] for g in range(groups)]
    mean=[math.fsum(s)/len(s) for s in sections]
    den=[math.sqrt(math.fsum((v-m)**2 for v in s)/len(s)+1e-6) for m,s in zip(mean,sections)]
    return [(v-mean[(i%c)//width])/den[(i%c)//width]*gain[i%c]+bias[i%c] for i,v in enumerate(x)]

def conv(x,h,w,ci,co,k,weight,bias):
    pad=k//2
    return [math.fsum(x[((y+dy-pad)*w+xx+dx-pad)*ci+j]*weight[((ch*ci+j)*k+dy)*k+dx]
                      for j in range(ci) for dy in range(k) for dx in range(k)
                      if 0<=y+dy-pad<h and 0<=xx+dx-pad<w)+bias[ch]
            for y in range(h) for xx in range(w) for ch in range(co)]

def attention(q,k,v,c):
    q,k,v=rows(q,c),rows(k,c),rows(v,c);out=[]
    for row in q:
        scores=[math.fsum(a*b for a,b in zip(row,key))/math.sqrt(c) for key in k]
        top=max(scores);p=[math.exp(s-top) for s in scores];den=math.fsum(p)
        out.extend(math.fsum(a*b[j] for a,b in zip(p,v))/den for j in range(c))
    return out

def up(x,h,w,c):
    return [x[((y//2)*w+xx//2)*c+j] for y in range(2*h) for xx in range(2*w) for j in range(c)]

def decode(x,ph,pw,g,params):
    z,groups,*rest=g;stages=rest[:4];blocks=rest[4]
    def cv(x,name,h,w,ci,co,k):
        return conv(x,h,w,ci,co,k,params[name+".weight"],params[name+".bias"])
    def norm(x,name,h,w,c):
        return groupnorm(x,h,w,c,groups,params[name+".weight"],params[name+".bias"])
    def res(x,name,h,w,ci,co):
        a=cv(silu(norm(x,name+".norm1",h,w,ci)),name+".conv1",h,w,ci,co,3)
        a=cv(silu(norm(a,name+".norm2",h,w,co)),name+".conv2",h,w,co,co,3)
        return add(a,x if ci==co else cv(x,name+".conv_shortcut",h,w,ci,co,1))
    h,w=2*ph,2*pw;ci=stages[0]
    x=unpatch(x,ph,pw,z,params["bn.running_mean"],params["bn.running_var"])
    x=cv(x,"post_quant_conv",h,w,z,z,1);x=cv(x,"decoder.conv_in",h,w,z,ci,3)
    x=res(x,"decoder.mid_block.resnets.0",h,w,ci,ci)
    name="decoder.mid_block.attentions.0";a=norm(x,name+".group_norm",h,w,ci)
    q,k,v=[cv(a,name+"."+part,h,w,ci,ci,1) for part in ("to_q","to_k","to_v")]
    x=add(x,cv(attention(q,k,v,ci),name+".to_out.0",h,w,ci,ci,1))
    x=res(x,"decoder.mid_block.resnets.1",h,w,ci,ci)
    for i,co in enumerate(stages):
        root=f"decoder.up_blocks.{i}."
        for j in range(blocks):
            x=res(x,root+f"resnets.{j}",h,w,ci,co);ci=co
        if i<3:
            x=up(x,h,w,ci);h*=2;w*=2
            x=cv(x,root+"upsamplers.0.conv",h,w,ci,ci,3)
    return cv(silu(norm(x,"decoder.conv_norm_out",h,w,ci)),"decoder.conv_out",h,w,ci,3,3)

def rgb8(x):
    return bytes(int((max(-1,min(1,v))+1)*127.5) for v in x)
