"""Metadata inventory controls with real temporary files; no model download."""
import os
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_asset_inventory import inspect_files

def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        a=root/"a";a.write_bytes(b"abc")
        b=root/"b";b.write_bytes(b"1234")
        alias=root/"alias";os.link(a,alias)
        zero=root/"zero";zero.touch()
        folder=root/"folder";folder.mkdir()
        files={"a":(a,3),"b":(b,5),"c":(root/"missing",9),"d":(alias,3),
               "e":(zero,None),"f":(folder,None),"g":(b,4)}
        r=inspect_files(files);states={x["name"]:x["state"] for x in r["files"]}
        assert states==dict(a="present",b="wrong-size",c="missing",d="alias",e="wrong-size",f="not-regular",g="alias")
        assert r["known_expected_bytes"]==24 and r["known_missing_or_wrong_bytes"]==21
        assert not r["all_present_and_known_sizes_match"] and not r["hash_audit_performed"]
        assert r["unbounded_files"]==["e","f"]
        assert inspect_files({"a":(a,3),"b":(b,None)})["all_present_and_known_sizes_match"]
        assert a.read_bytes()==b"abc" and b.read_bytes()==b"1234"
    print("PASS metadata inventory: missing, wrong-size, zero-length, directory and alias refusal")
if __name__=="__main__":main()
