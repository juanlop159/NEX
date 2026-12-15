"""Independent dense Qwen-style encoder oracle; fixture only, no pretrained weights."""
import math

def linear(x,w,out):
    d=len(x[0]);return [[math.fsum(row[i]*w[j*d+i] for i in range(d)) for j in range(out)] for row in x]
def rms(x,g,eps=1e-6):
    return [[a*b/math.sqrt(math.fsum(v*v for v in row)/len(row)+eps) for a,b in zip(row,g)] for row in x]
def add(x,y):
    return [[a+b for a,b in zip(u,v)] for u,v in zip(x,y)]
def rotate(x,g,positions,heads,hd):
    out=[]
    for row,pos in zip(x,positions):
        z=[]
        for head in range(heads):
            a=rms([row[head*hd:(head+1)*hd]],g)[0];half=hd//2
            angles=[pos*1000000**(-2*j/hd) for j in range(half)]
            z.extend([a[j]*math.cos(t)-a[j+half]*math.sin(t) for j,t in enumerate(angles)])
            z.extend([a[j+half]*math.cos(t)+a[j]*math.sin(t) for j,t in enumerate(angles)])
        out.append(z)
    return out
def attention(q,k,v,heads,kv,hd,valid):
    out=[]
    for r,row in enumerate(q):
        z=[];end=min(valid,r+1)
        for h in range(heads):
            a=h*hd;b=(h//(heads//kv))*hd
            scores=[math.fsum(row[a+j]*key[b+j] for j in range(hd))/math.sqrt(hd) for key in k[:end]]
            peak=max(scores);p=[math.exp(s-peak) for s in scores];den=math.fsum(p)
            z.extend(math.fsum(prob*value[b+j] for prob,value in zip(p,v[:end]))/den for j in range(hd))
        out.append(z)
    return out
def context(job,weights):
    vocab,d,heads,kv,hd,hidden,depth=job["geometry"]
    emb=weights["model.embed_tokens.weight"];x=[emb[i*d:(i+1)*d] for i in job["ids"]]
    captures=[]
    for i in range(job["taps"][-1]):
        root=f"model.layers.{i}."
        def p(name):return weights[root+name+".weight"]
        a=rms(x,p("input_layernorm"))
        q=rotate(linear(a,p("self_attn.q_proj"),heads*hd),p("self_attn.q_norm"),job["positions"],heads,hd)
        k=rotate(linear(a,p("self_attn.k_proj"),kv*hd),p("self_attn.k_norm"),job["positions"],kv,hd)
        v=linear(a,p("self_attn.v_proj"),kv*hd)
        r=add(x,linear(attention(q,k,v,heads,kv,hd,job["valid"]),p("self_attn.o_proj"),d))
        a=rms(r,p("post_attention_layernorm"))
        gate=linear(a,p("mlp.gate_proj"),hidden);up=linear(a,p("mlp.up_proj"),hidden)
        z=[[a/(1+math.exp(-a))*b for a,b in zip(u,v)] for u,v in zip(gate,up)]
        x=add(r,linear(z,p("mlp.down_proj"),d))
        if i+1 in job["taps"]:captures.append(x)
    return [a+b+c for a,b,c in zip(*captures)]
