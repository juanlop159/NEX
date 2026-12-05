import hashlib, pathlib, random, subprocess, tempfile, platform
ROOT=pathlib.Path(__file__).resolve().parents[1]
BIN=ROOT/"bin"/("nex-darwin-arm64" if platform.system()=="Darwin" else "nex-linux-amd64")
rng=random.Random(413)
lengths=[0,1,2,3,31,55,56,57,63,64,65,119,120,127,128,129,255,256,511,512,1024,4095,4096,4097,16384]
with tempfile.TemporaryDirectory() as tmp:
    d=pathlib.Path(tmp)
    vectors=[b"",b"abc"]+[bytes(rng.randrange(256) for _ in range(n)) for n in lengths]
    for raw in vectors:
        (d/"input.bin").write_bytes(raw)
        got=subprocess.check_output([BIN,"run",ROOT/"tests/sha256_file.nex"],cwd=d,text=True).strip()
        assert got==hashlib.sha256(raw).hexdigest(),(len(raw),got)
print("PASS",len(vectors),"SHA-256 vectors")
