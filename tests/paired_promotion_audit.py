#!/usr/bin/env python3
"""Opt-in two-phase promotion evidence. Python is audit tooling only; NEX computes all scores.
No network, no default changes, no automatic promotion. An unsigned manifest is not a signature.
"""
import argparse,hashlib,json,math,pathlib,subprocess,tempfile
from film_test_io import ROOT,test_timeout

SCHEMA='nex-paired-promotion-audit/1'
SPLITS=('token-training.json','token-heldout.json','token-calibration.json')
MODEL='factorized-flow.json'

def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def need(ok,msg):
    if not ok:raise ValueError(msg)
def load(raw):
    def unique(pairs):
        o={}
        for k,v in pairs:
            need(k not in o,'duplicate JSON key');o[k]=v
        return o
    return json.loads(raw,object_pairs_hook=unique,parse_constant=lambda s: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
def split(raw):
    need(len(raw)<=16777216,'split exceeds byte bound')
    j=load(raw)
    need(set(j)=={'schema','encoder','clips','frames','width','height','contexts','rgb8'} and j['schema']=='nex-token-clips/1','bad split schema')
    n,f,w,h=(j[k] for k in ('clips','frames','width','height'))
    need(all(type(x) is int for x in (n,f,w,h)) and 1<=n<=8 and 1<=f<=4 and 2<=w<=16 and 2<=h<=16 and not w%2 and not h%2 and f*w*h//4<=256 and n*f*w*h//4<=512,'bad geometry')
    rgb=j['rgb8'];ctx=j['contexts'];stride=f*w*h*3
    need(len(rgb)==n*stride and len(ctx)==n and all(type(x) is int and 0<=x<=255 for x in rgb),'bad clip payload')
    meta=j['encoder'];cfg=meta['cfg'];need(len(cfg)==7 and all(type(v) is int and v>0 for v in cfg),'bad encoder config')
    positions=cfg[1];e=cfg[2]*cfg[3];need(3<=positions<=77 and 1<=e<=1024,'bad text shape')
    for context in ctx:
        need(len(context)%e==0 and 3<=len(context)//e<=positions,'bad context length')
        need(all(type(v) in (int,float) and math.isfinite(v) and abs(v)<=1.000000001 for v in context),'bad context values')
        for i in range(0,len(context),e):need(abs(math.fsum(v*v for v in context[i:i+e])-1)<=1e-9,'non-unit context')
    # Target identity ignores caption, JSON formatting, and row order.
    target=[sha(canonical([f,w,h])+bytes(rgb[i*stride:(i+1)*stride])) for i in range(n)]
    need(len(set(target))==len(target),'duplicate target inside split')
    return dict(sha256=sha(raw),targets=sorted(target),contexts=sorted(sha(canonical(v)) for v in ctx),
                encoder_sha256=sha(canonical(j['encoder'])),clips=n)

def disjoint(splits):
    targets={};seen=set();enc=None
    for name,s in splits.items():
        need(s['sha256'] not in seen,'reused split file: '+name);seen.add(s['sha256'])
        if enc is None:enc=s['encoder_sha256']
        need(s['encoder_sha256']==enc,'encoder metadata mismatch: '+name)
        for v in s['targets']:
            need(v not in targets,'reused RGB target across '+targets.get(v,'')+' and '+name)
            targets[v]=name
    # Same text can be legitimate for different target clips; do not treat it as distinct semantics.
    names=list(splits);overlap={}
    for i,a in enumerate(names):
        for b in names[i+1:]:
            overlap[a+' / '+b]=len(set(splits[a]['contexts'])&set(splits[b]['contexts']))
    return overlap

def model_identity(raw):
    j=load(raw);need(j.get('schema')=='nex-factorized-flow/1','invalid model schema')
    return dict(sha256=sha(raw),encoder_sha256=sha(canonical(j['encoder'])))
def snapshot(root,candidate):
    base=(root/MODEL).read_bytes();fit=candidate.read_bytes()
    data={name:(root/name).read_bytes() for name in SPLITS};splits={k:split(v) for k,v in data.items()}
    models=dict(base=model_identity(base),candidate=model_identity(fit))
    need(all(v['encoder_sha256']==models['base']['encoder_sha256'] for v in [models['candidate'],*splits.values()]),'model/split encoder mismatch')
    return base,fit,data,models,splits

def write_new(path,obj):
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def executable_id(exe):return sha(exe.read_bytes())
def source_id():
    # Hash the exact audit script and tool/library sources used by the NEX invocation.
    paths=[pathlib.Path(__file__).resolve(),ROOT/'tests'/'film_test_io.py']
    paths+=sorted((ROOT/'lib').rglob('*.nex'))
    paths += [ROOT/'tools'/('creator_paired_alignment_'+v+'.nex') for v in ('calibrate','confirm')]
    return sha(canonical([(str(p.relative_to(ROOT)),sha(p.read_bytes())) for p in paths]))
def run_stage(exe,route,base,fit,data,phase,args):
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);(d/MODEL).write_bytes(base);(d/'paired-factorized-flow.json').write_bytes(fit)
        (d/('token-calibration.json' if phase=='calibrate' else 'token-confirmation.json')).write_bytes(data)
        command=[str(exe),route,str(ROOT/'tools'/('creator_paired_alignment_'+phase+'.nex')),'0',*map(str,args)]
        q=subprocess.run(command,cwd=d,capture_output=True,timeout=test_timeout())
        if q.returncode:raise RuntimeError(q.stderr.decode(errors='replace'))
        name='paired-alignment-calibration'+('-confirmation' if phase=='confirm' else '')+'.json'
        raw=(d/name).read_bytes()
        need(load(raw)==load(q.stdout),'report/stdout mismatch')
        need((d/MODEL).read_bytes()==base and (d/'paired-factorized-flow.json').read_bytes()==fit,'model changed during scoring')
        return raw
def settings(args):
    # Seed excluded: confirmation must use a different seed.
    return [args.steps,args.method,args.spatial,args.temporal,args.pair]
def parse_report(raw,phase):
    r=load(raw);need(r['schema']=='nex-paired-alignment-calibration'+('-confirmation' if phase=='confirm' else '')+'/1','wrong report schema')
    need(type(r['choice_q1000']) is int and r['choice_q1000'] in (-1,0,250,500,750,1000),'invalid selection')
    return r

def calibrate(exe,route,root,candidate,manifest,seed,policy):
    need(not manifest.exists(),'manifest already exists')
    base,fit,data,models,splits=snapshot(root,candidate);overlap=disjoint(splits)
    eid=executable_id(exe);sid=source_id()
    raw=run_stage(exe,route,base,fit,data[SPLITS[-1]],'calibrate',[seed,*policy]);r=parse_report(raw,'calibrate')
    need(executable_id(exe)==eid and source_id()==sid,'runtime/source changed during scoring')
    out=dict(schema=SCHEMA,phase='calibration',route=route,executable_sha256=eid,source_sha256=sid,
             timeout_seconds=test_timeout(),models=models,splits=splits,shared_context_counts=overlap,
             policy=policy,calibration_seed=seed,choice_q1000=r['choice_q1000'],
             report_sha256=sha(raw),report_utf8=raw.decode('utf-8'))
    write_new(manifest,out);return out

def confirm(exe,route,root,candidate,manifest,output,seed,expected_manifest_sha256):
    need(not output.exists(),'confirmation report already exists')
    mraw=manifest.read_bytes();need(sha(mraw)==expected_manifest_sha256,'calibration manifest SHA-256 mismatch');m=load(mraw)
    need(m['schema']==SCHEMA and m['phase']=='calibration' and m['route']==route,'invalid calibration manifest or route')
    eid=executable_id(exe);sid=source_id()
    need(m['executable_sha256']==eid and m['source_sha256']==sid and m['timeout_seconds']==test_timeout(),'execution identity changed')
    need(seed!=m['calibration_seed'],'confirmation seed must differ')
    craw=m['report_utf8'].encode();r=parse_report(craw,'calibrate')
    need(sha(craw)==m['report_sha256'] and r['choice_q1000']==m['choice_q1000'],'calibration selection/report mismatch')
    base,fit,data,models,splits=snapshot(root,candidate)
    need(models==m['models'] and splits==m['splits'],'calibration inputs changed')
    raw=(root/'token-confirmation.json').read_bytes();splits['token-confirmation.json']=split(raw);overlap=disjoint(splits)
    result=run_stage(exe,route,base,fit,raw,'confirm',[seed,*m['policy'],m['choice_q1000']]);q=parse_report(result,'confirm')
    need(q['choice_q1000']==m['choice_q1000'],'confirmation changed selection')
    need(executable_id(exe)==eid and source_id()==sid and manifest.read_bytes()==mraw,'runtime/source/manifest changed during scoring')
    # Numerical guard is not a quality/semantic certification. Fallback is not a promotion.
    flags=q['guard_pass'];chosen=q['chosen'][0];eligible=q['choice_q1000']>0 and flags==[1,1] and q['alignment'][0]==1 and chosen<q['neutral'][0] and chosen<q['prior'][0]
    out=dict(schema=SCHEMA,phase='confirmation',calibration_manifest_sha256=sha(mraw),route=route,
             executable_sha256=eid,source_sha256=sid,timeout_seconds=test_timeout(),models=models,splits=splits,
             shared_context_counts=overlap,policy=m['policy'],calibration_seed=m['calibration_seed'],confirmation_seed=seed,
             choice_q1000=q['choice_q1000'],guard_pass=flags,alignment=q['alignment'],numerical_candidate_eligible=eligible,
             report_sha256=sha(result),report_utf8=result.decode('utf-8'))
    write_new(output,out);return out

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('calibrate','confirm'));p.add_argument('nex',type=pathlib.Path)
    p.add_argument('directory',type=pathlib.Path);p.add_argument('manifest',type=pathlib.Path)
    p.add_argument('--candidate',type=pathlib.Path);p.add_argument('--route',choices=('run','interpret'),required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=pathlib.Path);p.add_argument('--calibration-sha256')
    p.add_argument('--steps',type=int);p.add_argument('--method',type=int,choices=(0,1))
    for k in ('spatial','temporal','pair'):p.add_argument('--'+k,type=int)
    a=p.parse_args();exe=a.nex.resolve(strict=True);root=a.directory.resolve(strict=True)
    candidate=(a.candidate or root/'paired-factorized-flow.json').resolve(strict=True)
    need(1<=a.seed<=2147483646,'invalid seed')
    if a.phase=='calibrate':
        need(a.output is None and a.calibration_sha256 is None,'calibrate does not accept confirmation arguments')
        policy=[default if v is None else v for v,default in zip(settings(a),(1,1,750,1000,500))]
        need(1<=policy[0]<=8 and all(0<=v<=4000 for v in policy[2:]),'invalid policy')
        r=calibrate(exe,a.route,root,candidate,a.manifest,a.seed,policy)
        r['manifest_sha256']=sha(a.manifest.read_bytes())
    else:
        need(a.output is not None and a.calibration_sha256 is not None,'confirmation output and previously recorded calibration SHA-256 required')
        need(all(v is None for v in settings(a)),'confirmation uses sealed calibration policy, no overrides')
        r=confirm(exe,a.route,root,candidate,a.manifest,a.output,a.seed,a.calibration_sha256)
    print(json.dumps({k:v for k,v in r.items() if k!='report_utf8'},sort_keys=True))
if __name__=='__main__':main()
