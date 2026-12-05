"""Run every marked public README example, with independent expected output."""
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile
from native_bootstrap import BIN, ROOT

def run():
    count=0
    for name in ("README.md","README.es.md"):
        text=(ROOT/name).read_text()
        examples=re.findall(r"<!-- nex-example (.*?) -->\n"+r"\x60{3}nex\n(.*?)\n\x60{3}",text,re.S)
        assert len(examples)>=4, (name,"missing public examples")
        with tempfile.TemporaryDirectory() as tmp:
            d=pathlib.Path(tmp)
            shutil.copytree(ROOT/"lib",d/"lib")
            (d/"examples").mkdir()
            for i,(expected,code) in enumerate(examples):
                src=d/"examples"/f"readme-{i}.nex"
                src.write_text(code+"\n")
                for mode in ("run","interpret"):
                    if expected.startswith("png="):
                        file,w,h=expected[4:].split(":")
                        p=d/file
                        if p.exists():p.unlink()
                    r=subprocess.run([BIN,mode,src],cwd=d,capture_output=True,text=True,timeout=60)
                    assert r.returncode==0,(name,i,mode,r.stderr)
                    if expected.startswith("stdout="):
                        assert r.stdout.strip()==expected[7:],(name,i,mode,r.stdout)
                    elif expected.startswith("png="):
                        raw=p.read_bytes()
                        assert raw[:8]==b"\x89PNG\r\n\x1a\n"
                        assert raw[12:16]==b"IHDR" and struct.unpack(">II",raw[16:24])==(int(w),int(h))
                    else:raise AssertionError(expected)
                    count+=1
    print(f"PASS {count} public README executions across both VM paths")

if __name__=="__main__":run()
