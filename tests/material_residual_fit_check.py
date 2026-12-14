"""Independent dense projected least squares oracle; paired held evaluation."""
import argparse,copy,json,math,pathlib,tempfile
from film_test_io import run,read
from material_patches_oracle import fit,hats,render
from material_heldout_eval_check import fixture,point

def oracle_fit(m,j,steps,rate):
    s=m['side']; n=s*s; cols=m['rgb'][:]; rows=[]
    for i,chart in enumerate(j['ids']):
        x,y=[v/1000 for v in j['xy_q1000'][2*i:2*i+2]]
        rows.append(((chart-1)*n,hats(s,x,y),j['weight_q1000'][i]/1000,[v/1000 for v in j['rgb_q1000'][3*i:3*i+3]]))
    history=[]
    for step in range(steps+1):
        g=[0.0]*len(cols); terms=[]
        for off,h,w,target in rows:
            for c in range(3):
                e=math.fsum(a*cols[3*(off+k)+c] for k,a in enumerate(h))-target[c]
                terms.append(w*e*e)
                for k,a in enumerate(h):
                    g[3*(off+k)+c]+=w*a*e
        history.append(math.fsum(terms))
        if step<steps:
            cols=[max(0,min(1,v-rate*g[i]/m['mass'][i//3])) if m['mass'][i//3]>0 else v for i,v in enumerate(cols)]
    return dict(m,rgb=cols),history

def paired(base,models,held,mass,count,var):
    out=[0.0]*21
    for i,id in enumerate(held['ids']):
        x,y=[v/1000 for v in held['xy_q1000'][2*i:2*i+2]]
        target=[v/1000 for v in held['rgb_q1000'][3*i:3*i+3]]
        for o in (0,7*id):out[o]+=1
        for k in range(len(base)-1,-1,-1):
            a=point(base[k],id,x,y,mass,count,var)
            b=point(models[k],id,x,y,mass,count,var)
            assert (a is None)==(b is None)
            if a is not None:
                t=1 if k==len(base)-1 else 4
                for o in (0,7*id):
                    out[o+t]+=1
                    out[o+t+1]+=math.fsum((v-z)**2 for v,z in zip(a,target))
                    out[o+t+2]+=math.fsum((v-z)**2 for v,z in zip(b,target))
                break
    return out

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);train,held=fixture();steps=4;rate=0.5
    base=[fit(dict(train,side=s)) for s in (3,5,9)]
    expected,losses=zip(*(oracle_fit(m,train,steps,rate) for m in base))
    assert all(all(y<=x+1e-12 for x,y in zip(l,l[1:])) for l in losses)
    assert any(l[-1]<l[0]-1e-5 for l in losses)
    metrics=paired(base,expected,held,.1,1,1)
    assert metrics[1]>0 and metrics[4]>0 and metrics[1]+metrics[4]<metrics[0]
    outputs=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);sample=d/'patch-samples.json';obs=d/'material-heldout.json';ck=d/'material-pyramid.json';res=d/'material-residual-pyramid.json';report=d/'material-residual-report.json';compare=d/'material-residual-compare.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            for f in (ck,res,report,compare):f.unlink(missing_ok=True)
            sample.write_text(json.dumps(train));obs.write_text(json.dumps(held))
            p=run(exe,route,'creator_material_pyramid_train.nex',d,0,3,3);assert p.returncode==0,p.stderr
            frozen=ck.read_bytes()
            p=run(exe,route,'creator_material_residual_train.nex',d,-1,3,3,steps,500);assert p.returncode==0 and not res.exists() and not report.exists(),p.stderr
            p=run(exe,route,'creator_material_residual_train.nex',d,0,3,3,0,500);assert p.returncode==0,p.stderr
            assert res.read_bytes()==frozen
            p=run(exe,route,'creator_material_residual_train.nex',d,0,3,3,steps,500);assert p.returncode==0,p.stderr
            raw=res.read_bytes();rr=report.read_bytes();got=json.loads(raw);history=json.loads(rr)
            assert got['schema']=='nex-material-pyramid/1' and len(got['levels'])==3
            assert history['schema']=='nex-material-residual-report/1' and history['steps']==steps and history['rate_q1000']==500
            for actual,m,l,h in zip(got['levels'],expected,losses,history['losses']):
                assert len(h)==steps+1 and all(abs(x-y)<1e-10 for x,y in zip(h,l))
                assert all(y<=x+1e-12 for x,y in zip(h,h[1:]))
                for key in ('side','charts','count'):assert actual[key]==m[key]
                for key in ('mass','rgb','variance'):
                    assert len(actual[key])==len(m[key]) and all(abs(x-y)<1e-10 for x,y in zip(actual[key],m[key]))
            sample.unlink()
            p=run(exe,route,'creator_material_residual_compare.nex',d,-1,100,1,1000000);assert p.returncode==0 and not compare.exists(),p.stderr
            p=run(exe,route,'creator_material_residual_compare.nex',d,0,100,1,1000000);assert p.returncode==0,p.stderr
            cr=compare.read_bytes();result=json.loads(cr)
            assert result['schema']=='nex-material-residual-compare/1' and result['charts']==2
            assert len(result['metrics'])==len(metrics) and all(abs(x-y)<1e-10 for x,y in zip(result['metrics'],metrics))
            names=('residual-material.png','residual-coverage.png','residual-level.png')
            for name in names:(d/name).unlink(missing_ok=True)
            args=(2,8,8,100,1,1000000,1)
            p=run(exe,route,'creator_material_residual_render.nex',d,-1,*args)
            assert p.returncode==0 and not any((d/name).exists() for name in names),p.stderr
            p=run(exe,route,'creator_material_residual_render.nex',d,0,*args);assert p.returncode==0,p.stderr
            rrenders=[render(m,2,8,8,.1,1,1) for m in expected]
            rgb=[];mask=[];levels=[]
            for i in range(64):
                k=next((k for k in range(2,-1,-1) if rrenders[k][1][3*i]),-1)
                rgb.extend(rrenders[k][0][3*i:3*i+3] if k>=0 else (0,0,0))
                mask.extend([255*(k>=0)]*3);levels.extend([k+1]*3)
            pixels=tuple(read(d/name,8,8) for name in names)
            assert pixels[1:]==(bytes(mask),bytes(levels))
            assert all(abs(x-y)<=1 for x,y in zip(pixels[0],rgb))
            rendered=tuple((d/name).read_bytes() for name in names)
            bad=copy.deepcopy(got);bad['levels'][0]['variance'][0]=.75;res.write_text(json.dumps(bad))
            p=run(exe,route,'creator_material_residual_compare.nex',d,0,100,1,1000000);assert p.returncode!=0 and compare.read_bytes()==cr
            res.write_bytes(raw);sample.write_text(json.dumps(dict(train,weight_q1000=[0]+train['weight_q1000'][1:])))
            p=run(exe,route,'creator_material_residual_train.nex',d,0,3,3,steps,500);assert p.returncode!=0 and res.read_bytes()==raw and report.read_bytes()==rr
            assert ck.read_bytes()==frozen
            outputs.append((raw,rr,cr,rendered))
        if not a.route:assert outputs[0]==outputs[1]
    print('PASS residual fit: independent coefficients/losses, zero-step identity, paired held error and immutable baseline')
    print('oracle training SSE:',[(l[0],l[-1]) for l in losses])
    print('oracle held aggregate [n,fine,base,fitted,fallback,base,fitted]:',metrics[:7])
if __name__=='__main__':main()
