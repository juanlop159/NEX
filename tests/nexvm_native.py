"""nexvm: the NEX virtual machine written in NEX-0 and compiled by nexc0.

`nexvm run core.json FILE.nex` compiles FILE with the NEX compiler (itself NEX
bytecode) inside the native VM and executes it: no Go host in the loop.

Checks:
  1. Numbers: shortest binary64 formatting and correctly rounded parsing
     against Python (independent implementation).
  2. Corpus: every program in tests/ and examples/ run by the Go host and by
     nexvm; exit status, stderr, stdout and written files must agree
     (PNG by decoded pixels: nexvm stores, Go compresses). Elapsed-time
     lines are masked.
  3. Golden hashes: nexvm's own outputs are identical on every platform.
     The Go host is not (its exp/sin/cos/log differ between ARM64 and
     x86-64), so the Go comparison of math-dependent programs runs on ARM64
     hosts and the goldens carry that result to other hosts.
  4. Errors: failing programs produce the Go host's exact message and status.
  5. Hostile bytecode is rejected at load time; nothing crashes.
  6. Collector: allocation churn equals the Go host; exhaustion ends with
     "nex: out of memory", not a fault.
  7. Go-free cycle: nexvm runs the seed compiler's stage 0, the seed compiler
     rebuilds nexvm, nexvm regenerates core.json; all byte-identical.

    python3 tests/nexvm_native.py [--update-golden]
"""
import hashlib
import json
import math
import os
import pathlib
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from decimal import Decimal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bootstrap_native as bn  # noqa: E402

ROOT = bn.ROOT
VMDIR = ROOT / "bootstrap" / "vm"
CORE = ROOT / "cmd" / "nex" / "core.json"
GOLDEN = VMDIR / "tests" / "golden.json"
ENV = dict(os.environ, NEX_NO_UPDATE="1")
ARGS = {"examples/aurora.nex": ["32", "20"], "examples/cinema.nex": ["32", "24", "3"], "examples/glass.nex": ["32", "32", "1"],
        "examples/planet.nex": ["32", "32", "1"], "tests/semantic_bench.nex": ["1000", "10"]}
MATH = ("sin(", "cos(", "exp(", "log(")


def run(cmd, cwd, timeout=1800):
    return subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, timeout=timeout, env=ENV)


def nexvm_cmd(vm, *args):
    return bn.EXEC + [str(vm), *map(str, args)]


def build(work):
    nexc, _ = bn.bootstrap(work / "boot")
    vm = work / "nexvm"
    r = bn.compile_program(nexc, bn.HOST_TARGET, vm, [VMDIR / "main.nex"])
    assert r.returncode == 0, r.stderr
    return nexc, vm


# ------------------------------------------------------------------ numbers
def go_g(x):
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "+Inf" if x > 0 else "-Inf"
    neg = math.copysign(1, x) < 0
    if x == 0:
        return "-0" if neg else "0"
    t = Decimal(repr(abs(x))).as_tuple()
    digits = "".join(map(str, t.digits)).rstrip("0") or "0"
    dp = len(t.digits) + t.exponent
    nd = len(digits)
    e = dp - 1
    if e < -4 or e >= 6:
        s = digits[0] + ("." + digits[1:] if nd > 1 else "") + "e" + ("-" if e < 0 else "+") + "%02d" % abs(e)
    elif dp <= 0:
        s = "0." + "0" * (-dp) + digits
    elif dp >= nd:
        s = digits + "0" * (dp - nd)
    else:
        s = digits[:dp] + "." + digits[dp:]
    return ("-" if neg else "") + s


def check_numbers(nexc, work):
    exe = work / "numfmt"
    r = bn.compile_program(nexc, bn.HOST_TARGET, exe, [VMDIR / "tests" / "numfmt_test.nex"])
    assert r.returncode == 0, r.stderr
    rng = random.Random(5)
    vals = [0.0, -0.0, 1.0, 0.1, 0.30000000000000004, 1e21, 1e20, 123456.0, 1234567.0, 1e-5, 1e-4, 5e-324, 2.2250738585072014e-308,
            1.7976931348623157e308, float("inf"), float("-inf"), float("nan"), 9007199254740993.0, 1e100, 1e-100, 4.35]
    for _ in range(6000):
        k = rng.random()
        if k < 0.5:
            vals.append(struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0])
        elif k < 0.8:
            vals.append(rng.uniform(-1e6, 1e6))
        else:
            vals.append(float(rng.randrange(-10**18, 10**18)) / 10 ** rng.randrange(0, 20))
    (work / "nums.bin").write_bytes(b"".join(struct.pack("<d", v) for v in vals))
    out = subprocess.run(bn.EXEC + [str(exe), "fmt", "nums.bin"], cwd=work, capture_output=True, text=True, timeout=900).stdout.splitlines()
    assert len(out) == len(vals)
    for v, o in zip(vals, out):
        assert o == go_g(v), (v, o, go_g(v))
    strs = [repr(v) for v in vals if math.isfinite(v) and v != 0][:3000]
    strs += ["0", "-0", "1e-400", "2.4703282292062327e-324", "2.4703282292062328e-324", "1e309", "1.5e308", "9007199254740993",
             "0.1000000000000000055511151231257827021181583404541015625", "0.10000000000000000555111512312578270211815834045410156250001",
             "1.", ".5", "5.", "abc", "1e", "+3.25", "-7e-3", "123456789012345678901234567890e-20", "4.9406564584124654e-324",
             "1" + "0" * 400 + "e-400", "0." + "0" * 350 + "1" + "5" * 500 + "e350"]
    (work / "strs.txt").write_text("\n".join(strs) + "\n")
    out = subprocess.run(bn.EXEC + [str(exe), "parse", "strs.txt"], cwd=work, capture_output=True, text=True, timeout=900).stdout.splitlines()
    assert len(out) == len(strs)
    for s, o in zip(strs, out):
        status, bits = o.split()
        try:
            v = float(s)
            want = ("2", None) if math.isinf(v) else ("0", struct.unpack("<q", struct.pack("<d", v))[0])
        except ValueError:
            want = ("1", None)
        assert status == want[0] and (want[1] is None or int(bits) == want[1]), (s, o, want)
    print(f"PASS numbers: {len(vals)} shortest binary64 formats and {len(strs)} correctly rounded parses match Python")


# ------------------------------------------------------------------ corpus
def png_pixels(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    i, idat, hdr = 8, b"", None
    while i < len(data):
        n, t = struct.unpack(">I4s", data[i:i + 8])
        body = data[i + 8:i + 8 + n]
        assert zlib.crc32(t + body) & 0xFFFFFFFF == struct.unpack(">I", data[i + 8 + n:i + 12 + n])[0]
        if t == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", body)
        if t == b"IDAT":
            idat += body
        i += 12 + n
    w, h, depth, ctype = hdr[:4]
    assert depth == 8 and ctype in (2, 6)
    bpp = 3 if ctype == 2 else 4
    raw = zlib.decompress(idat)
    stride = w * bpp
    out, prev = bytearray(), bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0
            b = prev[x]
            c = prev[x - bpp] if x >= bpp else 0
            if f == 1: line[x] = (line[x] + a) & 255
            elif f == 2: line[x] = (line[x] + b) & 255
            elif f == 3: line[x] = (line[x] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        prev = line
        for x in range(w):
            out += line[x * bpp:x * bpp + 3]
    return (w, h, bytes(out))


def uses(path, needles, seen=None):
    seen = seen if seen is not None else set()
    if path in seen or not path.exists():
        return False
    seen.add(path)
    text = path.read_text(errors="replace")
    if any(n in text for n in needles):
        return True
    for line in text.split('use "')[1:]:
        if uses((path.parent / line.split('"')[0]).resolve(), needles, seen):
            return True
    return False


def mask_timing(text):
    out = []
    for line in text.splitlines():
        try:
            float(line)
            out.append("<number>")
        except ValueError:
            out.append(line)
    return "\n".join(out)


def execute(cmd, src_tree, rel, args):
    """Run in a fresh copy of the tree; return status, stdout, stderr, files."""
    with tempfile.TemporaryDirectory() as tmp:
        tree = pathlib.Path(os.path.realpath(tmp)) / "tree"
        shutil.copytree(src_tree, tree)
        cwd = tree / pathlib.Path(rel).parent
        before = {p for p in cwd.iterdir()}
        r = run(cmd + [pathlib.Path(rel).name] + args, cwd)
        files = {}
        for p in sorted(cwd.iterdir()):
            if p not in before and p.is_file():
                data = p.read_bytes()
                files[p.name] = ("png", png_pixels(data)) if p.suffix == ".png" else ("raw", data)
        return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace").replace(str(tree), "<tree>"), files


def digest(status, out, err, files):
    h = hashlib.sha256()
    h.update(repr((status, out, err)).encode())
    for name, (kind, value) in sorted(files.items()):
        h.update(name.encode() + kind.encode())
        h.update(repr(value[:2]).encode() + value[2] if kind == "png" else value)
    return h.hexdigest()


# STUDIO's whole-image and audio kernels are Go-host primitives; nexvm does not have them (docs/STUDIO.md).
# Programs that call them, directly or through a library, are not part of this differential corpus; their
# correctness is checked against NEX references and independent oracles by the studio suites instead.
HOST_KERNELS = ("img_", "image_read", "png_rgba(", "wav_read(", "audio_biquad(", "audio_compress(", "audio_limit(",
                "audio_lufs(", "audio_bands(", "audio_envelope(", "audio_onsets(", "audio_voice(", "audio_mix(", "lut_read_cube(", "audio_flux(", "audio_chroma(", "audio_delay(", "audio_reverb(", "audio_gate(", "audio_gate2(", "audio_convolve(", "audio_modfx(", "vec_")


# IMAGE cases have explicit inputs, binary fixtures, mathematical oracles and
# success/refusal contracts. They run separately on the actual native VM below,
# rather than admitting a missing-file/error hash as their baseline.
# All historical corpus entries remain subject to their original exact goldens.
IMAGE_ORACLE_PROGRAMS = {
    "examples/image_lab.nex", "tests/image_foundation.nex", "tests/image_invalid.nex",
    "tests/video_model.nex", "tests/weights.nex", "tests/transformer.nex",
    "tests/memory_compute.nex", "tests/conditioning.nex", "tests/latent_decoder.nex", "tests/generative.nex", "tests/taesd_primitives.nex", "tests/taesd_kernels.nex", "tests/weight_ranges.nex", "tests/range_weights.nex", "tests/range_matmul.nex", "tests/tensor_gemm.nex", "tests/tensor_conv3.nex", "tests/tensor_mha.nex", "tests/tensor_cache.nex", "tests/online_attention.nex", "tests/tensor_widen.nex", "tests/conv_tiles.nex", "tests/byte_bpe.nex", "tests/text_encoder.nex", "tests/text_conditioned.nex", "tests/bert_gelu.nex", "tests/wordpiece.nex", "tests/ddpm.nex", "tests/unet_ops.nex", "tests/unet_spatial.nex", "tests/tensor_down2.nex", "tests/tensor_crows.nex", "tests/tensor_gsilu.nex", "tests/stream_decoder.nex", "tests/adaptive_flow.nex", "tests/motion_transport.nex", "tests/rain_transport.nex", "tests/address_noise.nex", "tests/multiscale.nex", "tests/sparse_multiscale.nex", "tests/sparse_edit.nex", "tests/activation_plan.nex", "tests/tensor_graph.nex", "tests/incremental_canvas.nex", "tests/dirty_propagation.nex", "tests/tensor_csel.nex", "tests/packed_conv.nex", "tests/conv_session.nex", "tests/conv_chain.nex", "tests/pixel_conv_session.nex", "tests/tensor_memory.nex", "tests/incremental_graph.nex",
    "tests/pixel_saturated_support.nex", "tests/incremental_graph_budget.nex", "tests/incremental_graph_live.nex", "tests/incremental_graph_local.nex", "tests/incremental_graph_calibrated.nex", "tests/incremental_graph_grouped.nex", "tests/recompute_plan.nex", "tests/incremental_graph_norm_calibrated.nex", "tests/recompute_astar.nex", "tests/recompute_hybrid.nex", "tests/recompute_generated.nex", "tests/creator_noise.nex", "tests/camera_plane.nex", "tests/creator_stream_sample.nex", "tests/depth_project.nex", "tests/depth_repair.nex", "tests/harmonic_fill.nex", "tests/masked_diffusion.nex", "tests/clip_text.nex", "tests/sd_schedule.nex", "tests/sd_transformer.nex", "tests/sd_resnet.nex", "tests/sd_unet.nex", "tests/sd_sampler.nex", "tests/clip_tokenizer.nex", "tests/sd_kv_cache.nex", "tests/sd_downsample.nex", "tests/oi_linear.nex", "tests/sd_geglu_rows.nex", "tests/sd_plan.nex", "tests/sd_cache_opt.nex", "tests/sd_journey.nex", "tests/taesd_extended.nex", "tests/sd_conv_gemm.nex", "tests/sd_linear_shared.nex",
}


def check_corpus(vm, work, update):
    tree = work / "corpus"
    for d in ("lib", "tests", "examples", "core"):
        shutil.copytree(ROOT / d, tree / d)
    programs = sorted(str(p.relative_to(tree)) for d in ("tests", "examples") for p in (tree / d).glob("*.nex"))
    import image_hosted_check
    assert IMAGE_ORACLE_PROGRAMS <= set(programs), "missing IMAGE oracle source"
    image_hosted_check.check_registration(IMAGE_ORACLE_PROGRAMS,programs)
    excluded=IMAGE_ORACLE_PROGRAMS | image_hosted_check.PROGRAMS
    programs = [p for p in programs if p not in excluded]
    host_only = [p for p in programs if uses(tree / p, HOST_KERNELS)]
    programs = [p for p in programs if p not in host_only]
    golden = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    if not update:
        old=set(golden.get("corpus",{})); current=set(programs)
        assert old==current,("historical corpus membership",sorted(current-old),sorted(old-current))
    fresh, compared, skipped = {}, 0, 0
    for rel in programs:
        timing = uses(tree / rel, ("seconds(",))
        mathy = uses(tree / rel, MATH)
        args = ARGS.get(rel, [])
        vs, vo, ve, vf = execute(nexvm_cmd(vm, "run", CORE), tree, rel, args)
        assert vs in (0, 1), (rel, vs, ve)
        if timing:
            vo = mask_timing(vo)
        if bn.ARM or not mathy:
            gs, go, ge, gf = execute([bn.NEX, "run"], tree, rel, args)
            if timing:
                go = mask_timing(go)
            assert (gs, go, ge) == (vs, vo, ve), (rel, gs, vs, ge, ve, [a for a in zip(go.splitlines(), vo.splitlines()) if a[0] != a[1]][:3])
            assert gf.keys() == vf.keys(), (rel, sorted(gf), sorted(vf))
            for name in gf:
                assert gf[name] == vf[name], (rel, name)
            compared += 1
        else:
            skipped += 1
        fresh[rel] = digest(vs, vo, ve, vf)
    if update:
        assert bn.ARM, "goldens are recorded on an ARM64 host, where the Go comparison covers every program"
        golden["corpus"] = fresh
        GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
    else:
        assert golden.get("corpus") == fresh, sorted(k for k in fresh if golden.get("corpus", {}).get(k) != fresh[k])
    note = "" if not skipped else f"; {skipped} math-dependent programs checked against ARM64 goldens only (the Go host's math differs on this CPU)"
    host_note = f"; {len(host_only)} programs that call host-only STUDIO kernels are left to their own suites" if host_only else ""
    print(f"PASS corpus: {compared} of {len(programs)} programs identical to the Go host (status, stderr, stdout, files); all match goldens{note}{host_note}")


def check_math(vm, work, update):
    src = VMDIR / "tests" / "math_check.nex"
    out = run(nexvm_cmd(vm, "run", CORE, src), work)
    assert out.returncode == 0, out.stderr
    if bn.ARM:
        go = run([bn.NEX, "run", src], work)
        assert go.stdout == out.stdout
    h = hashlib.sha256(out.stdout).hexdigest()
    golden = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    if update:
        golden["math"] = h
        GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
    assert golden.get("math") == h, h
    lines = out.stdout.count(b"\n")
    print(f"PASS math: {lines} sin/cos/exp/log results" + (" bit-identical to the Go ARM64 host and" if bn.ARM else "") + " equal to the golden hash")


# ------------------------------------------------------------------ errors
ERRORS = [
    'fn main(){ let l=list(); print(l[0]); }',
    'fn main(){ print(1 + "a"); }',
    'fn main(){ print(i64(1) + 1); }',
    'fn main(){ print(i64("9223372036854775807") + i64(1)); }',
    'fn main(){ print(i64("-9223372036854775808") - i64(1)); }',
    'fn main(){ print(i64("4611686018427387904") * i64(2)); }',
    'fn main(){ print(i64("-4611686018427387904") * i64(2)); print(i64("-4611686018427387904") * i64(3)); }',
    'fn main(){ print(-i64("-9223372036854775808")); }',
    'fn main(){ print(i64(5) / i64(0)); }',
    'fn main(){ print(i64(5) % i64(0)); }',
    'fn main(){ print(i64("-9223372036854775808") / i64(-1)); }',
    'fn f(n){ return f(n+1); } fn main(){ f(0); }',
    'fn main(){ print("before"); assert(0); }',
    'fn main(){ error("custom message"); }',
    'fn main(){ print(slice("abc", 2, 1)); }',
    'fn main(){ print(len(5)); }',
    'fn main(){ let s="abc"; s[0]=1; }',
    'fn main(){ print(pop(list())); }',
    'fn main(){ print(i64("12x")); }',
    'fn main(){ print(i64("")); }',
    'fn main(){ print(i64(1.5)); }',
    'fn main(){ print(i64(list())); }',
    'fn main(){ print(f64(i64("9007199254740993"))); }',
    'fn main(){ print(f64("a")); }',
    'fn main(){ print(parse_number("abc")); }',
    'fn main(){ print(parse_number("1e999")); }',
    'fn main(){ print(unquote("abc")); }',
    'fn main(){ print(unquote("\\"\\\\q\\"")); }',
    'fn main(){ print(array(-1)); }',
    'fn main(){ print(array(16000001)); }',
    'fn main(){ print(arg(0)); }',
    'fn main(){ let a=array(2); let b=array(2); print(a==b); }',
    'fn main(){ print(undefined_fn(1)); }',
    'fn main(){ print(1 }',
    'fn main(){ if "s" { print(1); } }',
    'fn main(){ print(-"a"); }',
    'fn main(){ print(!"a"); }',
    'fn main(){ print(primitive("nope", list())); }',
    'fn main(){ print(min(1, "a")); }',
    'fn main(){ print(concat("a", 1)); }',
    'fn main(){ push(1, 2); }',
    'fn main(){ let a=array(2); a[0]="x"; }',
    'fn main(){ let a=array(2); print(a[2]); }',
    'fn main(){ print("abc"[1.5]); }',
    'fn main(){ print(text("a")); }',
    'fn helper(){ return 1; }',
    'fn main(){ return 0; } fn main(){ return 1; }',
    'fn print(x){ return x; } fn main(){ return 0; }',
    'fn f(a){ return a; } fn main(){ print(f(1, 2)); }',
    'fn main(){ let x = 1; let x = 2; print(x); }',
    'fn main(){ print(y); }',
    'use "/abs.nex"; fn main(){ return 0; }',
    'fn main(){ print(read("missing-file.txt")); }',
]


def check_errors(vm, work):
    d = pathlib.Path(os.path.realpath(work)) / "errors"
    d.mkdir()
    for i, src in enumerate(ERRORS):
        (d / f"e{i}.nex").write_text(src + "\n")
        go = run([bn.NEX, "run", f"e{i}.nex"], d)
        me = run(nexvm_cmd(vm, "run", CORE, f"e{i}.nex"), d)
        assert go.returncode == 1 and (go.returncode, go.stdout, go.stderr) == (me.returncode, me.stdout, me.stderr), (src, go.stderr, me.stderr, me.returncode)
    print(f"PASS errors: {len(ERRORS)} failing programs give the Go host's exact message, output and status")


# ------------------------------------------------------------------ hostile bytecode
def fn(code, params=0, slots=0, name="main"):
    return {"Name": name, "Params": params, "Slots": slots, "Code": [{"Op": o, "A": a, "N": n, "S": s} for o, a, n, s in code]}


def check_hostile(vm, work):
    ok = {"Magic": "NEXBC1", "Functions": {"main": fn([(0, 0, 7, ""), (20, 0, 0, "")])}}
    cases = [
        ("stack underflow", {"main": fn([(21, 0, 0, ""), (0, 0, 0, ""), (20, 0, 0, "")])}),
        ("return underflow", {"main": fn([(20, 0, 0, "")])}),
        ("bad jump", {"main": fn([(17, 99, 0, ""), (0, 0, 0, ""), (20, 0, 0, "")])}),
        ("negative jump", {"main": fn([(17, -1, 0, ""), (0, 0, 0, ""), (20, 0, 0, "")])}),
        ("bad opcode", {"main": fn([(26, 0, 0, ""), (0, 0, 0, ""), (20, 0, 0, "")])}),
        ("negative opcode", {"main": fn([(-1, 0, 0, ""), (0, 0, 0, ""), (20, 0, 0, "")])}),
        ("bad slot", {"main": fn([(2, 5, 0, ""), (20, 0, 0, "")], slots=1)}),
        ("negative slot", {"main": fn([(3, -1, 0, ""), (0, 0, 0, ""), (20, 0, 0, "")], slots=1)}),
        ("fallthrough", {"main": fn([(0, 0, 0, "")])}),
        ("inconsistent height", {"main": fn([(0, 0, 0, ""), (18, 3, 0, ""), (0, 0, 1, ""), (0, 0, 2, ""), (20, 0, 0, "")])}),
        ("unknown call", {"main": fn([(19, 0, 0, "ghost"), (20, 0, 0, "")])}),
        ("wrong arity", {"main": fn([(19, 0, 0, "len"), (20, 0, 0, "")])}),
        ("call underflow", {"main": fn([(19, 2, 0, "concat"), (20, 0, 0, "")])}),
        ("main with params", {"main": fn([(0, 0, 0, ""), (20, 0, 0, "")], params=1, slots=1)}),
        ("no main", {"other": fn([(0, 0, 0, ""), (20, 0, 0, "")], name="other")}),
        ("reserved name", {"main": fn([(0, 0, 0, ""), (20, 0, 0, "")]), "len": fn([(0, 0, 0, ""), (20, 0, 0, "")], name="len")}),
        ("slots below params", {"main": fn([(0, 0, 0, ""), (20, 0, 0, "")]), "f": fn([(0, 0, 0, ""), (20, 0, 0, "")], params=3, slots=1, name="f")}),
        ("huge slots", {"main": fn([(0, 0, 0, ""), (20, 0, 0, "")], slots=100001)}),
        ("empty code", {"main": fn([])}),
        ("name mismatch", {"main": fn([(0, 0, 0, ""), (20, 0, 0, "")], name="other")}),
    ]
    d = work / "hostile"
    d.mkdir()
    (d / "ok.nxb").write_text(json.dumps(ok))
    r = run(nexvm_cmd(vm, "exec", "ok.nxb"), d)
    assert r.returncode == 0 and r.stdout == b"" and r.stderr == b"", r
    raw = [("truncated", json.dumps(ok)[:60]), ("not json", "hello"), ("wrong magic", json.dumps(dict(ok, Magic="NEXBC2"))),
           ("empty", ""), ("unknown key", json.dumps(dict(ok, Extra=1))), ("fractional op", json.dumps(ok).replace('"Op": 0', '"Op": 0.5')),
           ("deep garbage", "{" * 5000)]
    for i, (name, funcs) in enumerate(cases):
        raw.append((name, json.dumps({"Magic": "NEXBC1", "Functions": funcs})))
    for i, (name, text) in enumerate(raw):
        (d / f"h{i}.nxb").write_text(text)
        r = run(nexvm_cmd(vm, "exec", f"h{i}.nxb"), d)
        assert r.returncode == 1 and r.stdout == b"" and r.stderr.startswith(b"nex: "), (name, r.returncode, r.stderr)
    r = run(nexvm_cmd(vm, "exec", "absent.nxb"), d)
    assert r.returncode == 1 and b"no such file" in r.stderr
    r = run(nexvm_cmd(vm), d)
    assert r.returncode == 1 and b"usage" in r.stderr
    print(f"PASS hostile bytecode: {len(raw)} malformed programs rejected at load with a message; none reaches execution")


def check_collector(vm, work):
    d = pathlib.Path(os.path.realpath(work)) / "gc"
    d.mkdir()
    src = VMDIR / "tests" / "gc_stress.nex"
    go = run([bn.NEX, "run", src], d)
    me = run(nexvm_cmd(vm, "run", CORE, src), d)
    assert go.returncode == 0 and (go.stdout, go.stderr) == (me.stdout, me.stderr), (go.stdout, me.stdout, me.stderr)
    (d / "oom.nex").write_text('fn main(){ let l=list(); print("growing"); while 1 { push(l, array(1000000)); } }\n')
    r = run(nexvm_cmd(vm, "run", CORE, "oom.nex"), d)
    assert r.returncode == 1 and r.stdout == b"growing\n" and r.stderr == b"nex: out of memory\n", (r.returncode, r.stderr)
    print("PASS collector: allocation churn equals the Go host; exhaustion ends with 'nex: out of memory'")


def check_cycle(vm, work):
    """The toolchain regenerates itself with no Go process: see bootstrap/cycle.sh."""
    out = work / "cycle"
    env = dict(os.environ, NEX_EXEC=" ".join(bn.EXEC), PATH=os.environ["PATH"])
    r = subprocess.run(["sh", str(ROOT / "bootstrap" / "cycle.sh"), bn.HOST_TARGET, str(vm), str(out)], env=env,
                       capture_output=True, text=True, timeout=7200)
    assert r.returncode == 0, r.stdout + r.stderr
    # The seed compiler produced by nexvm equals the one the Go-hosted stage 0 produced.
    assert (out / "nexc-a").read_bytes() == (work / "boot" / "nexc1").read_bytes()
    assert (out / "nexvm-b").read_bytes() == vm.read_bytes()
    assert (out / "core-b.json").read_bytes() == CORE.read_bytes()
    print("PASS Go-free cycle: nexvm rebuilds the seed compiler (= Go stage 0 bytes), the seed compiler rebuilds nexvm, "
          "and nexvm regenerates core.json byte for byte")


def main():
    update = "--update-golden" in sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(os.path.realpath(tmp))
        nexc, vm = build(work)
        print(f"PASS nexvm built by the self-hosted seed compiler ({vm.stat().st_size} bytes, {bn.HOST_TARGET})")
        check_numbers(nexc, work)
        check_math(vm, work, update)
        check_errors(vm, work)
        check_hostile(vm, work)
        check_collector(vm, work)
        check_corpus(vm, work, update)
        import image_native_check
        assert image_native_check.PROGRAMS == IMAGE_ORACLE_PROGRAMS
        image_native_check.check(nexvm_cmd(vm, "run", CORE), png_pixels)
        check_cycle(vm, work)


if __name__ == "__main__":
    main()
