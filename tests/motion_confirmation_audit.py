"""Motion confirmation sealed by the existing two-phase semantic calibration audit.

The calibrated candidate and policy are immutable. Only the confirmation
split is sent to the native scorer; exact hash disjointness is not a
guarantee of semantic independence. Never promotes or deploys a model.
"""
import argparse,json,os,pathlib,subprocess,tempfile
from paired_promotion_audit import (ROOT,SCHEMA,sha,canonical,need,load,split,disjoint,
    snapshot,executable_id,source_id,parse_report,write_new,test_timeout)

def motion_source_id():
    files=[pathlib.Path(__file__).resolve(),ROOT/'tools'/'creator_motion_confirm.nex']
    return sha(canonical([source_id(),[(str(p.relative_to(ROOT)),sha(p.read_bytes())) for p in files]]))

def confirm(exe,route,root,candidate,manifest,expected_digest,output,seed):
    need(not output.exists(),'output exists')
    raw=manifest.read_bytes();need(sha(raw)==expected_digest,'calibration manifest SHA-256 mismatch')
    m=load(raw);need(m['schema']==SCHEMA and m['phase']=='calibration' and m['route']==route,'invalid calibration manifest')
    eid=executable_id(exe);sid=motion_source_id()
    need(m['executable_sha256']==eid and m['source_sha256']==source_id() and m['timeout_seconds']==test_timeout(),'execution identity changed')
    need(1<=seed<=2147483646 and seed!=m['calibration_seed'],'independent confirmation seed required')
    report=m['report_utf8'].encode();r=parse_report(report,'calibrate');choice=m['choice_q1000']
    need(sha(report)==m['report_sha256'] and r['choice_q1000']==choice and choice in (250,500,750,1000),'positive sealed gain required')
    policy=m['policy'];need(len(policy)==5 and all(type(v) is int for v in policy) and
        1<=policy[0]<=8 and policy[1] in (0,1) and all(0<=v<=4000 for v in policy[2:]),'invalid policy')
    base,fit,_,models,splits=snapshot(root,candidate)
    need(models==m['models'] and splits==m['splits'],'calibration inputs changed')
    data=(root/'token-confirmation.json').read_bytes();splits['token-confirmation.json']=split(data)
    overlap=disjoint(splits)
    # Fixed research evaluation weights, not user-tuned on confirmation.
    motion=[700,1250]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);inputs={'factorized-flow.json':base,'motion-factorized-flow.json':fit,'token-confirmation.json':data}
        for name,value in inputs.items():(d/name).write_bytes(value)
        cmd=[str(exe),route,str(ROOT/'tools'/'creator_motion_confirm.nex'),*map(str,[seed,*policy,*motion,choice])]
        q=subprocess.run(cmd,cwd=d,capture_output=True,timeout=test_timeout(),env=dict(os.environ,NEX_NO_UPDATE='1'))
        need(q.returncode==0,'native confirmation failed: '+q.stderr.decode(errors='replace')[-2000:])
        result=load(q.stdout)
        need(all((d/k).read_bytes()==v for k,v in inputs.items()),'native scoring mutated inputs')
    need(result['schema']=='nex-motion-confirmation/1' and result['choice_q1000']==choice,'unexpected native report')
    flags=result['flags'];need(len(flags)==7 and all(type(v) is int and v in (0,1) for v in flags),'invalid flags')
    need(type(result['eligible']) is int and result['eligible']==int(all(flags)),'inconsistent verdict')
    need(executable_id(exe)==eid and motion_source_id()==sid and manifest.read_bytes()==raw,'execution identity changed')
    out=dict(schema='nex-motion-confirmation-audit/1',calibration_manifest_sha256=sha(raw),
        executable_sha256=eid,motion_source_sha256=sid,route=route,models=models,splits=splits,
        shared_context_counts=overlap,policy=policy,motion_weights_q1000=motion,seed=seed,
        calibration_seed=m['calibration_seed'],report_sha256=sha(q.stdout),report=result,
        numerical_candidate_eligible=bool(result['eligible']))
    write_new(output,out);return out

def main():
    p=argparse.ArgumentParser();p.add_argument('nex',type=pathlib.Path);p.add_argument('directory',type=pathlib.Path)
    p.add_argument('manifest',type=pathlib.Path);p.add_argument('output',type=pathlib.Path)
    p.add_argument('--candidate',type=pathlib.Path);p.add_argument('--route',choices=('run','interpret'),required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--calibration-sha256',required=True)
    a=p.parse_args();root=a.directory.resolve(strict=True)
    result=confirm(a.nex.resolve(strict=True),a.route,root,(a.candidate or root/'motion-factorized-flow.json').resolve(strict=True),
                   a.manifest,a.calibration_sha256,a.output,a.seed)
    print(json.dumps(result,sort_keys=True))
if __name__=='__main__':main()
