"""Exact hosted context descriptors, reuse, call counts and synthetic embeddings."""
import argparse,json,pathlib,random,subprocess,tempfile
from sd15_conditioning_path import plan,validate,signature,manifest_fields,blend
from sd15_camera_path import reuse_sources,verify_camera_manifest

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/sd_conditioning_path_probe.nex"
TOOL=ROOT/"tools/creator_sd15_transition.nex"
def sources(job):
    base=job["base"]; mode=job["reuse"]; plans=validate(job)
    out=[]; seen={}
    for i,crop in enumerate(base):
        key=(crop,signature(plans,job["guidance"],i))
        if mode==2: out.append(seen.setdefault(key,i))
        elif mode==1 and i and (base[i-1],signature(plans,job["guidance"],i-1))==key: out.append(out[-1])
        else: out.append(i)
    return out

def expected(job):
    plans=validate(job); p,n=plans; src=sources(job)
    m=dict(schema="nex-conditioning-probe/1",**manifest_fields(job,src,0,True),sources=src)
    bank=[[v for i,t in enumerate(ids) for v in (t/32,(i+1)*t/64)] for ids in p[0]]
    values=[]
    for a,b,q in p[1]: values.extend(blend(bank[a],bank[b],q))
    return m,values

def refused(fn):
    try: fn()
    except (AssertionError,KeyError): return
    raise AssertionError("invalid context plan accepted")

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path); ap.add_argument("--probe-only",action="store_true")
    a=ap.parse_args(); assert not a.probe_only or a.nex is not None
    fixed=dict(frames=5,guidance=7.5,positive_ids=[1,2,3],negative_ids=[4,5],
               positive_context_keys=[[0,[1,2,3]],[2,[7,8,9]],[4,[1,2,3]]],
               base=[0,1,0,1,0],reuse=2)
    p,n=validate(fixed); assert p[1]==[(0,0,0),(0,1,128),(1,1,0),(1,0,128),(0,0,0)]
    assert sources(fixed)==[0,1,2,3,0]
    assert sources(dict(fixed,guidance=0))==fixed["base"]
    assert expected(fixed)[0]["clip_calls"]==3
    assert expected(fixed)[0]["sequence_cold_clip_calls"]==10
    jobs=[]
    for scale in (0,1,7.5):
        for ease in (0,1):
            jobs.append(dict(fixed,guidance=scale,conditioning_ease=ease))
            jobs.append(dict(fixed,guidance=scale,conditioning_ease=ease,
                             negative_context_keys=[[0,[4,5]],[4,[6,5]]]))
    invalid=[dict(fixed,positive_context_keys=[[0,[1,2,3]],[4,[1,2]]]),
             dict(fixed,positive_context_keys=[[0,[1,2,3]],[4,[1,2,49408]]]),
             dict(fixed,positive_context_keys=[[0,[9,2,3]],[4,[1,2,3]]]),
             dict(fixed,positive_context_keys=[[0,[1,2,3]],[3,[1,2,3]]]),
             dict(fixed,positive_context_keys=[[0,[1,2,3]],[0,[1,2,3]],[4,[1,2,3]]]),
             dict(fixed,conditioning_ease=2)]
    for j in invalid+[dict(fixed,kv_across_frames=1),dict(fixed,prompt_files=1),
                      dict(fixed,positive_context_keys=[[0,[1,2,3]],[4,[1,2,True]]])]:
        refused(lambda:validate(j))
    rng=random.Random(9001)
    for _ in range(128):
        frames=rng.randint(2,120)
        anchors=sorted(rng.sample(range(1,frames-1),min(6,frames-2)))+[frames-1]
        keys=[[0,[1,2,3]]]+[[i,[rng.randint(0,100),2,3]] for i in anchors]
        for ease in (0,1):
            unique,desc=plan(frames,[1,2,3],keys,ease)
            assert len(desc)==frames and len(unique)<=8
            for i,ids in keys: assert desc[i]==(unique.index(tuple(ids)),)*2+(0,)
    print("PASS context host oracle: 256 randomized paths, 9 invalid contracts",flush=True)
    if a.nex is None: return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=300)
        count=0
        for backend in ("run","interpret"):
            for j in jobs:
                (d/"conditioning-fixture.json").write_text(json.dumps(j))
                r=run(backend,PROBE); assert r.returncode==0,(backend,r.stderr)
                lines=r.stdout.splitlines(); m,v=expected(j)
                assert json.loads(lines[0])==m
                assert list(map(float,lines[1:]))==v
                count+=len(v)
            for j in invalid:
                (d/"conditioning-fixture.json").write_text(json.dumps(j))
                r=run(backend,PROBE); assert r.returncode!=0 and not r.stdout
        print(f"PASS NEX conditioning probe: 24 manifests, {count} exact synthetic embedding values, 12 refusals",flush=True)
        if a.probe_only: return
        job=dict(fixed,seed=17,end_seed=17,steps=2,latent_side=8,
                 camera_path_q8=[[0,0,0],[1,0,128],[2,0,0],[3,0,128],[4,0,0]],reuse_identical=2)
        del job["base"]; del job["reuse"]
        assert reuse_sources(job)==[0,1,2,3,0]
        for backend in ("run","interpret"):
            for i in range(5):
                (d/"sd15-transition.json").write_text(json.dumps(job))
                r=run(backend,TOOL,-1,i); assert r.returncode==0,r.stderr
                m=json.loads(r.stdout); verify_camera_manifest(job,m,i)
                assert m["camera_source_frames"]==[0,1,2,3,0] and m["sequence_unet_calls"]==16
            r=run(backend,TOOL,-2,12); assert r.returncode==0,r.stderr
            m=json.loads(r.stdout); verify_camera_manifest(job,m)
            assert m["clip_calls"]==3 and m["sequence_cold_clip_calls"]==10
            for j in (dict(job,kv_across_frames=1,kv_cache_bytes=65536),dict(job,conditioning_ease=2),
                      dict(job,positive_context_keys=[[0,[1,2,3]],[4,[1,2]]])):
                (d/"sd15-transition.json").write_text(json.dumps(j))
                r=run(backend,TOOL,-1,0); assert r.returncode!=0 and not r.stdout
            (d/"sd15-transition.json").write_text(json.dumps(job))
            r=run(backend,TOOL,7,0); assert r.returncode!=0 and not r.stdout
        assert not list(d.glob("*.png")) and not list(d.glob("*.wav"))
    print("PASS combined context transition: 12 manifests, 8 refusals, no model access")
if __name__=="__main__": main()
