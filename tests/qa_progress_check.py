"""Weight-free tests of interrupted QA evidence and terminal verdict."""
import copy
import json
import subprocess
import sys
import pathlib
import tempfile
from qa_progress import publish,verdict

PHASES=("host_run","host_interpret","hosted_process_oracles","native_build_and_image")
def main():
    if not __debug__: raise SystemExit("assertions required")
    report=dict(state="running",active_phase=None,phases=[],native_requested=True,
                selected_tests_pass=False,all_three_paths_pass=False)
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"qa.json"
        publish(p,report,first=True)
        assert json.loads(p.read_text())==report
        for i,name in enumerate(PHASES):
            report["active_phase"]=name
            publish(p,report)
            current=json.loads(p.read_text())
            assert current["active_phase"]==name and len(current["phases"])==i
            assert verdict(current,PHASES)==(False,False)
            report["phases"].append(dict(name=name,status="pass"))
            report["active_phase"]=None
            publish(p,report)
            assert verdict(json.loads(p.read_text()),PHASES)==(False,False)
        report.update(state="finished",source_unchanged=True,host_binary_unchanged=True)
        assert verdict(report,PHASES)==(True,True)
        report["selected_tests_pass"],report["all_three_paths_pass"]=verdict(report,PHASES)
        publish(p,report)
        final=p.read_bytes()
        try: publish(p,dict(state="other"),first=True)
        except FileExistsError: pass
        else: raise AssertionError("overwrote prior audit")
        assert p.read_bytes()==final
        try: publish(p,dict(bad=float("nan")))
        except ValueError: pass
        else: raise AssertionError("nonfinite report accepted")
        assert p.read_bytes()==final and list(p.parent.iterdir())==[p]
        for field,value in (("state","running"),("source_unchanged",False),
                            ("host_binary_unchanged",False),("phases",report["phases"][:-1]),
                            ("phases",report["phases"][::-1]),("phases",[report["phases"][0]]*4),
                            ("native_requested",False),("native_requested",1),
                            ("active_phase","host_run"),("active_oracle","weights_check")):
            bad=copy.deepcopy(report); bad[field]=value
            assert verdict(bad,PHASES)==(False,False)
        for i in range(4):
            for status in ("fail","not_run","unknown"):
                bad=copy.deepcopy(report); bad["phases"][i]["status"]=status
                assert verdict(bad,PHASES)==(False,False)
        hosted=copy.deepcopy(report); hosted["native_requested"]=False
        hosted["phases"][-1]["status"]="not_run"
        assert verdict(hosted,PHASES)==(True,False)
        interrupted=p.parent/"interrupted.json"
        child="""import os,sys,signal\nfrom qa_progress import publish\np=sys.argv[1]\nr=dict(state=\'running\',active_phase=\'host_interpret\',active_oracle=\'weights_check\',phases=[dict(name=\'host_run\',status=\'pass\')],native_requested=True,selected_tests_pass=False,all_three_paths_pass=False)\npublish(p,r,first=True)\nos.kill(os.getpid(),signal.SIGTERM)\n"""
        proc=subprocess.run([sys.executable,"-c",child,str(interrupted)],cwd=pathlib.Path(__file__).resolve().parent,timeout=30)
        assert proc.returncode==-15
        saved=json.loads(interrupted.read_text())
        assert saved["active_oracle"]=="weights_check" and saved["phases"]==[dict(name="host_run",status="pass")]
        assert verdict(saved,PHASES)==(False,False)
    print("PASS QA progress: 8 incomplete snapshots, 2 terminal paths, 22 invalid verdicts, exclusive and atomic report checks, real SIGTERM interruption")
if __name__=="__main__": main()
