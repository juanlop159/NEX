#!/usr/bin/env python3
"""Compile the IMAGE native runtime and moving-GC fixture with hosted stage 0.

This is an early compiler gate, not a native execution or self-hosting gate.
It deliberately does not require QEMU, a native seed binary or model weights.
"""
import os
import pathlib
import platform
import subprocess
import tempfile

import bootstrap_native as bn

def main():
    if not __debug__:
        raise SystemExit("assertions must be enabled")
    target=bn.HOST_TARGET
    # Keep exactly the source files used by the later native build and
    # GC fixture. A successful compile is insufficient to certify runtime.
    sources=(("nexvm",bn.BOOT/"vm"/"main.nex"),
             ("tensor-gc",bn.BOOT/"tests"/"tensor_gc.nex"))
    with tempfile.TemporaryDirectory(prefix="nex-native-preflight-") as tmp:
        for name,source in sources:
            work=pathlib.Path(tmp)/name
            work.mkdir()
            (work/"nexc0.args").write_text("\n".join(["nexc0",target,"image",str(source)])+"\n")
            r=subprocess.run([bn.NEX,"run",str(bn.BOOT/"stage0.nex")],
                             cwd=work,capture_output=True,text=True,
                             env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=1800)
            assert r.returncode==0,(name,target,r.stdout,r.stderr)
            image=(work/"image").read_bytes()
            bn.parse_image(image,target)
            print(f"PASS early NEX-0 compile: {name}, {target}, {len(image)} bytes",flush=True)
    print("PASS native compile preflight; execution and self-hosting remain separate mandatory gates")

if __name__=="__main__":
    main()
