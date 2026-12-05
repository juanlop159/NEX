#!/usr/bin/env python3
"""Independent differential oracle + benchmark. Python is a test dependency only."""
import json, math, pathlib, platform, random, statistics, subprocess, tempfile
root=pathlib.Path(__file__).resolve().parents[1]
bin=root/'bin'/('nex-darwin-arm64' if platform.system()=='Darwin' else 'nex-linux-amd64')
def run(*args):
    return subprocess.check_output([str(bin),*map(str,args)],text=True,timeout=45).strip()
def compile_pair(name, folder):
    src=root/'tests'/f'{name}.nex'; paths=[folder/f'{name}-{i}.nxb' for i in range(2)]
    run('build-raw',src,'-o',paths[0]); run('build',src,'-o',paths[1]); return paths
with tempfile.TemporaryDirectory() as tmp:
    folder=pathlib.Path(tmp); raw,opt=compile_pair('semantic',folder)
    r=json.loads(raw.read_text())['Functions']; o=json.loads(opt.read_text())['Functions']
    changed=sorted(k for k in r if r[k]!=o[k]); assert changed==['squares','union_squares'],changed
    rng=random.Random(4831)
    cases=[(0,3,5),(1,1,1),(100000,3,5),(100000,1,1),(100000,99991,100000),(100001,3,5),(10,0,3),(-3,2,3),(15.5,2.5,3),(30,-3,5),(99,4,6),(100,7,7),(100,100001,1),(100000,46340,46349),(0,0,0),(1,100000,100000)]
    cases += [(rng.randrange(0,1201),rng.randrange(1,160),rng.randrange(1,160)) for _ in range(140)]
    for n,a,b in cases:
        expected=[sum(i*i for i in range(1,max(0,int(n))+1)),sum(i*i for i in range(1,max(0,int(n))+1) if (a!=0 and math.fmod(i,a)==0) or (b!=0 and math.fmod(i,b)==0)),60]
        old=run('exec',raw,n,a,b); new=run('exec',opt,n,a,b)
        assert old==new and [float(x) for x in new.splitlines()]==expected,(n,a,b,old,new,expected)
    refcases=[(0,3,5),(1,1,1),(30,4,6),(20,2.5,3),(20,0,3),(1000,7,11)]
    for n,a,b in refcases:
        assert run('interpret-bc',raw,n,a,b)==run('interpret-bc',opt,n,a,b)==run('exec',opt,n,a,b)
    raw2,opt2=compile_pair('semantic_fallback',folder)
    assert run('exec',raw2)==run('exec',opt2)==run('interpret-bc',opt2)
    raw3,opt3=compile_pair('semantic_bench',folder)
    samples={'raw':[],'optimized':[]}; count=4
    for path in [raw3,opt3]: run('exec',path,100000,count)
    order=['raw','optimized']*7; rng.shuffle(order)
    for mode in order:
        result,elapsed=run('exec',raw3 if mode=='raw' else opt3,100000,count).splitlines(); assert int(float(result))==sum(i*i for i in range(1,100001) if i%3==0 or i%5==0)
        samples[mode].append(float(elapsed)/count)
    med={k:statistics.median(v) for k,v in samples.items()}
    data={'platform':platform.platform(),'machine':platform.machine(),'python':platform.python_version(),'inputs':{'n':100000,'a':3,'b':5,'calls_per_run':count},'differential_cases':len(cases),'reference_cases':len(refcases),'fallback_fixture':'pass','changed_functions':changed,'time_scope':'internal elapsed seconds per call, includes surrounding loop; excludes compile and process startup','seconds_per_call':samples,'median_seconds_per_call':med,'median_speedup':med['raw']/med['optimized']}
    print(json.dumps(data,indent=2)); (root/'benchmarks/results/semantic.json').write_text(json.dumps(data,indent=2)+'\n')
