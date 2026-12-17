#!/usr/bin/env python3
"""Opt-in reproducible neural generation audit; does not alter the default IMAGE registry."""
import argparse,hashlib,json,pathlib,subprocess,sys,time
from film_test_io import test_timeout
ROOT=pathlib.Path(__file__).resolve().parents[1]
CURRENT=('neural_semantic_anchor_check.py','neural_paired_positive_calibration_check.py',
         'neural_paired_alignment_calibration_check.py','neural_paired_promotion_audit_check.py',
         'neural_motion_stencil_check.py','neural_motion_rollout_check.py',
         'neural_motion_confirmation_check.py','neural_identity_correspondence_check.py',
         'neural_identity_rollout_check.py')
PARENTS=('neural_latent_flow_check.py','neural_latent_joint_check.py',
         'neural_residual_attention_grad_check.py','neural_residual_attention_check.py',
         'neural_residual_attention_quality_check.py','neural_attention_rollout_check.py',
         'neural_heun_detail_check.py','neural_heun_calibration_check.py',
         'neural_stream_attention_kernel_check.py','neural_stream_attention_video_check.py',
         'neural_stream_rollout_check.py','neural_stream_rollout_calibration_check.py',
         'neural_caption_adapter_check.py','neural_caption_adapter_wide_check.py',
         'neural_token_cross_kernel_check.py','neural_token_cross_flow_check.py',
         'neural_factorized_kernel_check.py','neural_factorized_flow_check.py',
         'neural_factorized_cached_kernel_check.py','neural_factorized_cached_sample_check.py',
         'neural_paired_trajectory_check.py','neural_paired_calibration_check.py')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--parents',action='store_true');ap.add_argument('--route',choices=('run','interpret'));ap.add_argument('--report',type=pathlib.Path);a=ap.parse_args()
    exe=a.nex.resolve(strict=True);names=PARENTS+CURRENT if a.parents else CURRENT
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    clean=not bool(subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT))
    report=dict(schema='nex-neural-generation-audit/1',head=head,tracked_tree_clean=clean,executable_sha256=sha(exe.read_bytes()),route=a.route or 'both',subprocess_timeout_seconds=test_timeout(),tests=[])
    for name in names:
        start=time.monotonic();args=[sys.executable,'-Bu',str(ROOT/'tests'/name),str(exe)]
        if a.route:args.extend(['--route',a.route])
        q=subprocess.run(args,cwd=ROOT,capture_output=True)
        elapsed=time.monotonic()-start;print(name,'exit',q.returncode,'seconds',f'{elapsed:.3f}',flush=True)
        sys.stdout.buffer.write(q.stdout);sys.stdout.buffer.flush();sys.stderr.buffer.write(q.stderr);sys.stderr.buffer.flush()
        report['tests'].append(dict(name=name,exit=q.returncode,wall_seconds=elapsed,stdout_sha256=sha(q.stdout),stderr_sha256=sha(q.stderr)))
        if q.returncode:break
    report['complete']=len(report['tests'])==len(names) and all(x['exit']==0 for x in report['tests'])
    if a.report:
        with a.report.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report,sort_keys=True),flush=True)
    if not report['complete']:raise SystemExit(1)
if __name__=='__main__':main()
