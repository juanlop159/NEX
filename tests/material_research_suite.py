#!/usr/bin/env python3
"""Opt-in reproducible material research suite; no default IMAGE/CI changes."""
import argparse,hashlib,json,pathlib,subprocess,sys,time

ROOT=pathlib.Path(__file__).resolve().parents[1]
CURRENT=('material_joint_spacetime_check.py','material_joint_spacetime_eval_check.py')
PARENTS=('material_patches_check.py','material_patch_import_check.py','material_pyramid_check.py',
         'material_heldout_eval_check.py','material_residual_fit_check.py','material_seam_check.py',
         'material_seam_cross_check.py','material_causal_chart_check.py','material_causal_chart_mesh_check.py',
         'material_online_chart_check.py','material_online_eval_check.py','material_online_mesh_check.py',
         'material_seam_local_check.py','material_temporal_trend_check.py','material_temporal_eval_check.py')

def digest(data):return hashlib.sha256(data).hexdigest()

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--parents',action='store_true');ap.add_argument('--report',type=pathlib.Path);a=ap.parse_args()
    exe=a.nex.resolve(strict=True)
    git=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    dirty=subprocess.run(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,capture_output=True,text=True,check=True).stdout
    report=dict(schema='nex-material-research-suite/1',source=git,tracked_tree_clean=not bool(dirty),executable_sha256=digest(exe.read_bytes()),tests=[])
    for name in ((*PARENTS,*CURRENT) if a.parents else CURRENT):
        start=time.monotonic()
        q=subprocess.run([sys.executable,'-Bu',str(ROOT/'tests'/name),str(exe)],cwd=ROOT,capture_output=True)
        elapsed=time.monotonic()-start
        print(name,'exit',q.returncode,'seconds',f'{elapsed:.3f}',flush=True)
        sys.stdout.buffer.write(q.stdout);sys.stdout.buffer.flush()
        sys.stderr.buffer.write(q.stderr);sys.stderr.buffer.flush()
        report['tests'].append(dict(name=name,exit=q.returncode,wall_seconds=elapsed,stdout_sha256=digest(q.stdout),stderr_sha256=digest(q.stderr)))
        if q.returncode:break
    report['complete']=len(report['tests'])==(len(PARENTS)+len(CURRENT) if a.parents else len(CURRENT)) and all(x['exit']==0 for x in report['tests'])
    if a.report:
        # Explicit path; do not overwrite a prior run accidentally.
        with a.report.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report,sort_keys=True),flush=True)
    if not report['complete']:raise SystemExit(1)
if __name__=='__main__':main()
