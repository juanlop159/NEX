import pathlib,subprocess,tempfile,platform,struct,hashlib,xml.etree.ElementTree as ET
root=pathlib.Path(__file__).resolve().parents[1]
exe=root/"bin"/("nex-darwin-arm64" if platform.system()=="Darwin" else "nex-linux-amd64")
with tempfile.TemporaryDirectory() as tmp:
    d=pathlib.Path(tmp)
    (d/"native-input.nex").write_bytes((root/"examples/native_calls.nex").read_bytes())
    subprocess.run([exe,"run",root/"core/native_image.nex"],cwd=d,check=True)
    raw=(d/"native-macos").read_bytes()
    subprocess.run([exe,"run",root/"examples/anvil.nex"],cwd=d,check=True)
    first=(d/"anvil.svg").read_bytes()
    subprocess.run([exe,"run",root/"examples/anvil.nex"],cwd=d,check=True)
    assert first==(d/"anvil.svg").read_bytes()
    svg=ET.fromstring(first);ns="{http://www.w3.org/2000/svg}"
    labels=[x.text for x in svg.iter(ns+"text")]
    assert not list(svg.iter(ns+"image"))
    assert "SHA-256  "+hashlib.sha256(raw).hexdigest() in labels
    p=32;nc=struct.unpack_from("<I",raw,16)[0]
    for _ in range(nc):
        cmd,size=struct.unpack_from("<II",raw,p)
        if cmd==25 and raw[p+8:p+14]==b"__TEXT":
            codeoff=struct.unpack_from("<I",raw,p+120)[0]
            codesize=struct.unpack_from("<Q",raw,p+112)[0]
        if cmd==29: sigoff,sigsize=struct.unpack_from("<II",raw,p+8)
        p+=size
    words=[f"{x:08x}" for x in struct.unpack_from("<"+"I"*(codesize//4),raw,codeoff)]
    actual=[x for x in labels if x is not None and len(x)==8 and all(c in "0123456789abcdef" for c in x)]
    assert actual==words[:72]
    edges=[]
    shown=min(len(words),72)
    for i,w in enumerate(map(lambda x:int(x,16),words[:shown])):
        kind=None
        if w&0xfc000000 in (0x14000000,0x94000000):
            kind="BL" if w&0xfc000000==0x94000000 else "B"
            off=w&0x3ffffff
            if off&0x2000000: off-=0x4000000
        elif w&0xff000010==0x54000000 or w&0x7e000000==0x34000000:
            if w&0xff000010==0x54000000: kind="B.cond"
            else: kind="CBNZ" if w&0x01000000 else "CBZ"
            off=(w>>5)&0x7ffff
            if off&0x40000: off-=0x80000
        if kind and 0<=i+off<shown: edges.append((i,i+off,kind))
    plotted=[(int(x.get("data-from")),int(x.get("data-to")),x.get("data-kind")) for x in svg.iter(ns+"path") if x.get("data-kind")]
    assert plotted==edges
    assert f"{len(edges)} direct transfers within shown range; {sum(k=='BL' for _,_,k in edges)} BL calls. Returns and indirect transfers are not shown." in labels
    assert "FILE SIZE   "+str(len(raw))+" bytes" in labels
    assert "MACHINE CODE   "+str(len(words))+" ARM64 words" in labels
    assert "SIGNED BYTES   "+str(sigoff) in labels
    for i in range(min(5,(sigoff+4095)//4096)):
        assert hashlib.sha256(raw[i*4096:min(sigoff,(i+1)*4096)]).hexdigest()[:16] in labels
    dest=root/"dist";dest.mkdir(exist_ok=True)
    (dest/"anvil-study.svg").write_bytes(first)
print("PASS ANVIL: actual file, instruction words and page hash evidence")
