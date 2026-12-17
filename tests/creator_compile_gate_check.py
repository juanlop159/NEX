#!/usr/bin/env python3
"""Host-only gate tests; fake compiler is NOT native NEX evidence."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from creator_compile_gate import gate,git,sha

def refuse(fn):
    try:fn()
    except (ValueError,FileExistsError,FileNotFoundError,subprocess.CalledProcessError):return
    raise AssertionError("unsafe input accepted")

def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);root=work/"repo";root.mkdir()
        git(root,"init","-q")
        git(root,"config","user.name","Fixture")
        git(root,"config","user.email","fixture@example.invalid")
        for name in ("ok","bad","slow"):
            (root/(name+".nex")).write_text("fn main() { print(1); }\n")
        git(root,"add",".");git(root,"commit","-qm","fixture")
        head=git(root,"rev-parse","HEAD")
        binary=work/"fake-nex"
        binary.write_text("#!/usr/bin/env python3\nimport os,sys,time\nfrom pathlib import Path\n"
                          "assert sys.argv[1]=='check' and os.environ['NEX_NO_UPDATE']=='1'\n"
                          "assert Path.cwd()!=Path(sys.argv[2]).parent\n"
                          "name=Path(sys.argv[2]).stem\n"
                          "if name=='slow': time.sleep(5)\n"
                          "if name=='bad': print('duplicate variable i',file=sys.stderr);sys.exit(1)\n"
                          "print('OK: 1 functions')\n")
        binary.chmod(0o755)
        out=work/"report.json"
        assert not gate(root,binary,head,["ok.nex","bad.nex","slow.nex"],out,1)
        report=json.loads(out.read_text())
        assert report["head"]==head and report["executable_sha256"]==sha(binary)
        assert [x["status"] for x in report["entries"]]==["pass","fail","timeout"]
        assert report["entries"][1]["stderr"].strip()=="duplicate variable i"
        assert report["passed"] is False
        good=work/"good.json"
        assert gate(root,binary,head,["ok.nex"],good,5)
        assert json.loads(good.read_text())["passed"] is True
        refused=work/"refused.json"
        (root/"untracked.nex").write_text("fn main() {}")
        (work/"outside.nex").write_text("fn main() {}")
        (root/"escape.nex").symlink_to(work/"outside.nex")
        for entries in ([],["ok.nex","./ok.nex"],["untracked.nex"],["escape.nex"],["../outside.nex"],["missing.nex"]):
            refuse(lambda:gate(root,binary,head,entries,refused,5))
        refuse(lambda:gate(root,binary,"0"*40,["ok.nex"],refused,5))
        refuse(lambda:gate(root,binary,head,["ok.nex"],out,5))
        refuse(lambda:gate(root,binary,head,["ok.nex"],refused,0))
        (root/"ok.nex").write_text("dirty")
        refuse(lambda:gate(root,binary,head,["ok.nex"],refused,5))
        assert not refused.exists()
    print("PASS compile gate: pass/fail/timeout reports and ten refusal paths")
if __name__=="__main__":main()
