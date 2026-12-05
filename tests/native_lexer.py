"""Compare every scanner result with an independent bytes-regex oracle."""
import pathlib
import re
import shutil
import subprocess
import tempfile
import time
import statistics
from native_bootstrap import BIN, ROOT, MAC

TOKEN = re.compile(rb'(?P<skip>[\x00-\x20]+|\#[^\n]*)|(?P<name>[A-Za-z_\x80-\xff][\w\x80-\xff]*)|(?P<num>(?:[0-9]|\.(?=[0-9]))[.0-9]*(?:[eE][+-]?[0-9]*)?)|(?P<string>"(?:\\.|[^"\\])*")|(?P<op>==|!=|<=|>=|&&|\|\||.)', re.S)
KINDS = {"name": 1, "num": 2, "string": 3, "op": 0}


def tokens(raw):
    line = 1
    for m in TOKEN.finditer(raw):
        if m.lastgroup == "skip":
            line += m[0].count(b"\n")
        else:
            yield KINDS[m.lastgroup], m.start(), m.end(), line
    yield 4, len(raw), len(raw), line


def literal(raw):
    return '"' + ''.join(f'\\x{b:02x}' for b in raw) + '"'


def run():
    raw = ('# sample\nfn café_2(a){\n let x=.25e-3 + 19E+2; # skip\n'
           'if a>=x && a!=0 || x<=1 {return "a\\\\";} }\n'
           '== | ! >> & . 1..2e \x00 "λ"\n#end').encode()
    expected = list(tokens(raw))
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        # Confirm the independent oracle agrees with the existing hosted lexer
        # on token kinds, raw spellings and source lines before testing native.
        shutil.copy(ROOT / "core/compiler.nex", d)
        (d / "input.txt").write_bytes(raw)
        (d / "hosted.nex").write_text('use "compiler.nex"; fn main(){let ts=lex_nex(read("input.txt"));let i=0;while i<len(ts){let t=ts[i];print(t[0]);print(t[2]);print(len(t[1]));let j=0;while j<len(t[1]){print(t[1][j]);j=j+1;}i=i+1;}}')
        reference = subprocess.check_output([BIN,"run",d/"hosted.nex"],cwd=d,text=True)
        values = []
        for kind, begin, end, line in expected:
            spelling = b"<EOF>" if kind == 4 else raw[begin:end]
            values.extend([kind, line, len(spelling), *spelling])
        assert list(map(int, reference.splitlines())) == values
        shutil.copy(ROOT / "core/native_lexer.nex", d)
        # Compare full offsets and kinds inside the executable. Unix status only
        # communicates the verdict, never a truncated token or offset.
        lines = ['use "native_lexer.nex";', 'fn main(){',
                 f'let s={literal(raw)};let b=byte_buffer(i64(len(s)));',
                 'let i=i64(0);while i<i64(len(s)){b[i]=i64(s[i]);i=i+i64(1);}',
                 'let state=list();push(state,i64(0));push(state,i64(1));push(state,i64(0));']
        for kind,start,end,line in expected:
            lines.append(f'if lex_next(b,state)!=i64({kind}) || state[i64(0)]!=i64({end}) || state[i64(1)]!=i64({line}) || state[i64(2)]!=i64({start}) {{return i64(1);}}')
        lines += ['state[i64(0)]=i64(-1);if lex_next(b,state)!=i64(-2){return i64(2);}',
                  'let broken=byte_buffer(i64(2));broken[i64(0)]=i64(34);broken[i64(1)]=i64(92);state[i64(0)]=i64(0);',
                  'if lex_next(broken,state)!=i64(-1){return i64(3);}',
                  'let r=i64(0);while r<i64(1000){state[i64(0)]=i64(0);state[i64(1)]=i64(1);while lex_next(b,state)!=i64(4){}r=r+i64(1);}return i64(0);}']
        (d / "native-input.nex").write_text('\n'.join(lines))
        start = time.monotonic()
        subprocess.run([BIN, "run", ROOT/"core/native_image.nex"], cwd=d, check=True)
        compile_seconds = time.monotonic() - start
        exe = d / ("native-macos" if MAC else "native-linux")
        exe.chmod(0o755)
        if MAC:
            subprocess.run(["codesign","--verify","--strict",exe],check=True)
        cmd = [exe] if MAC else ["qemu-aarch64",exe]
        subprocess.run(cmd, check=True)
        samples = []
        for _ in range(7):
            start=time.monotonic()
            subprocess.run(cmd,check=True)
            samples.append(time.monotonic()-start)
        print(f"PASS lexer: {len(raw)} bytes, {len(expected)} tokens including EOF, invalid cursor and unterminated string.")
        print(f"Dual-image build {compile_seconds:.3f}s. 1000 scans including process startup and assertions: median {statistics.median(samples):.6f}s (range {min(samples):.6f}–{max(samples):.6f}s).")


if __name__=="__main__":
    run()
