"""Native self-hosting bootstrap of the NEX seed compiler (nexc0).

Independent checks, none of which trust the compiler under test:
  1. Fixed point: VM stage 0 -> nexc1 -> nexc2 -> nexc3, byte-identical.
  2. Cross-target determinism: macOS and Linux images from both kinds of host.
  3. Differential conformance: the same NEX-0 program on the VM and natively.
  4. Random expressions against a Python i64 oracle (truncating division).
  5. Traps: every checked operation and every arena bound, plus the edges
     that must still succeed.
  6. Diagnostics: messages, file and line, status, and no output file.
  7. Image structure parsed here; Mach-O page hashes recomputed with hashlib.

Linux x86-64 runs generated ARM64 programs with qemu-aarch64 (NEX_EXEC).
"""
import hashlib
import math
import os
import pathlib
import platform
import random
import signal
import struct
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
BOOT = ROOT / "bootstrap"
MAC = platform.system() == "Darwin"
ARM = platform.machine() in ("arm64", "aarch64")
HOST_TARGET = "macos" if MAC else "linux"
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if MAC else ("nex-linux-arm64" if ARM else "nex-linux-amd64")))
EXEC = os.environ.get("NEX_EXEC", "" if ARM else "qemu-aarch64").split()
SOURCES = [BOOT / "main.nex"]
MEM = 1073741824
WIN = 536870912  # address space reserved above the arena for sys_map
TRAP = (-signal.SIGTRAP, 128 + signal.SIGTRAP)


def run_native(exe, *args, **kw):
    return subprocess.run(EXEC + [str(exe), *map(str, args)], capture_output=True, timeout=120, **kw)


def bootstrap(work):
    env = dict(os.environ, NEX=NEX, NEX_EXEC=" ".join(EXEC))
    # Exercise actual native self-compilation through a spaced source path.
    alias = work.parent / "source with space"
    alias.symlink_to(ROOT, target_is_directory=True)
    r = subprocess.run(["sh", str(alias / "bootstrap" / "bootstrap.sh"), HOST_TARGET, str(work)], env=env,
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    images = [(work / n).read_bytes() for n in ("nexc1", "nexc2", "nexc3")]
    assert images[0] == images[1] == images[2]
    return work / "nexc3", hashlib.sha256(images[0]).hexdigest()


def compile_program(nexc, target, out, files, cwd=None):
    return run_native(nexc, target, out, *files, cwd=cwd)


def check_cross_targets(nexc, work):
    # The compiler running on this host emits both targets; each must be a
    # fixed point of the compiler built for that target.
    for target in ("macos", "linux"):
        a = work / f"cross-{target}-1"
        b = work / f"cross-{target}-2"
        assert compile_program(nexc, target, a, SOURCES).returncode == 0
        assert compile_program(nexc, target, b, SOURCES).returncode == 0
        assert a.read_bytes() == b.read_bytes(), target
        parse_image(a.read_bytes(), target)
    # Stage 0 on the VM must agree with the native compiler for the other
    # target too, so both platforms' images derive from one semantics.
    other = "linux" if HOST_TARGET == "macos" else "macos"
    vm_dir = work / "vm-cross"
    vm_dir.mkdir()
    (vm_dir / "nexc0.args").write_text("\n".join(["nexc0", other, "image"] + [str(p) for p in SOURCES]) + "\n")
    r = subprocess.run([NEX, "run", str(BOOT / "stage0.nex")], cwd=vm_dir, capture_output=True,
                       env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=1800)
    assert r.returncode == 0, r.stderr
    assert (vm_dir / "image").read_bytes() == (work / f"cross-{other}-1").read_bytes(), other
    print(f"PASS cross-target images deterministic, structurally valid, and VM stage 0 = native for {other}")


def parse_image(data, target):
    if target == "linux":
        assert data[:4] == b"\x7fELF" and data[4] == 2 and data[5] == 1
        e_type, machine = struct.unpack_from("<HH", data, 16)
        entry, phoff = struct.unpack_from("<QQ", data, 24)
        phnum = struct.unpack_from("<H", data, 56)[0]
        assert (e_type, machine, phoff, phnum) == (2, 183, 64, 3)
        loads = []
        for i in range(phnum):
            p_type, flags, off, vaddr, _, filesz, memsz, align = struct.unpack_from("<IIQQQQQQ", data, 64 + 56 * i)
            if p_type == 1:
                loads.append((flags, off, vaddr, filesz, memsz))
        text, arena = loads
        assert text[0] == 5 and text[3] == text[4] == len(data) and text[2] <= entry < text[2] + len(data)
        assert arena[0] == 6 and arena[3] == 0 and arena[4] >= MEM + WIN and arena[2] >= text[2] + len(data)
        return
    magic, cpu, _, ftype, ncmds, sizeofcmds = struct.unpack_from("<IIIIII", data, 0)
    assert (magic, cpu, ftype) == (0xFEEDFACF, 0x0100000C, 2)
    off = 32
    segs = {}
    sig = None
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd == 0x19:
            name = data[off + 8:off + 24].rstrip(b"\0").decode()
            vmaddr, vmsize, fileoff, filesize, maxprot, initprot = struct.unpack_from("<QQQQII", data, off + 24)
            segs[name] = (vmaddr, vmsize, fileoff, filesize, initprot)
        if cmd == 0x1D:
            sig = struct.unpack_from("<II", data, off + 8)
        off += size
    assert off == 32 + sizeofcmds
    assert segs["__TEXT"][4] == 5 and segs["__DATA"][4] == 3 and segs["__DATA"][3] == 0
    assert segs["__DATA"][1] >= MEM + WIN and segs["__DATA"][0] == segs["__TEXT"][0] + segs["__TEXT"][1]
    # Recompute every CodeDirectory page hash independently.
    dataoff, datasize = sig
    assert dataoff + datasize == len(data)
    cd = dataoff + struct.unpack_from(">I", data, dataoff + 16)[0]
    assert struct.unpack_from(">I", data, cd)[0] == 0xFADE0C02
    hash_off, ident_off, special, slots, limit = struct.unpack_from(">IIIII", data, cd + 16)
    hsize, htype, _, page = struct.unpack_from(">BBBB", data, cd + 36)
    assert (special, hsize, htype, page, limit) == (0, 32, 2, 12, dataoff)
    for i in range(slots):
        chunk = data[i * 4096:min(limit, (i + 1) * 4096)]
        assert data[cd + hash_off + 32 * i:cd + hash_off + 32 * (i + 1)] == hashlib.sha256(chunk).digest(), i


def check_conformance(nexc, work):
    tests = BOOT / "tests"
    vm = subprocess.run([NEX, "run", str(tests / "vm_runner.nex")], capture_output=True, text=True,
                        env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=600)
    assert vm.returncode == 0, vm.stderr
    shared = work / "conformance"
    r = compile_program(nexc, HOST_TARGET, shared, [tests / "conformance.nex", BOOT / "rt_native.nex", tests / "native_shared.nex"])
    assert r.returncode == 0, r.stderr
    native = run_native(shared)
    assert native.returncode == 0 and native.stdout.decode() == vm.stdout, (native.stdout, vm.stdout)
    assert "FAIL" not in vm.stdout and vm.stdout.endswith("failures = 0\n")
    full = work / "conformance-full"
    r = compile_program(nexc, HOST_TARGET, full, [tests / "conformance.nex", tests / "native_extra.nex", BOOT / "rt_native.nex", tests / "native_full.nex"])
    assert r.returncode == 0, r.stderr
    extra = run_native(full)
    assert extra.returncode == 0 and b"FAIL" not in extra.stdout, extra.stdout
    lines = vm.stdout.count("\n")
    wide = extra.stdout.count(b"\n") - lines
    print(f"PASS differential conformance: {lines} identical VM/native lines, {wide} native 64-bit checks")


# ------------------------------------------------------------------ oracle
I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1


class Skip(Exception):
    pass


def tdiv(a, b):
    if b == 0:
        raise Skip
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def checked(v):
    if not I64_MIN <= v <= I64_MAX:
        raise Skip
    return v


def gen(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        v = rng.choice([0, 1, 2, 3, 7, 10, 255, 1000, 65536, 2147483647, 4294967296, 9223372036854775807, rng.randrange(0, 1 << rng.choice([4, 16, 32, 62]))])
        return str(v), v
    op = rng.choice(["+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!=", "&&", "||", "neg", "not"])
    if op in ("neg", "not"):
        s, v = gen(rng, depth - 1)
        if op == "neg":
            return f"-({s})", checked(-v)
        return f"!({s})", int(v == 0)
    ls, lv = gen(rng, depth - 1)
    rs, rv = gen(rng, depth - 1)
    if op == "+": v = checked(lv + rv)
    elif op == "-": v = checked(lv - rv)
    elif op == "*": v = checked(lv * rv)
    elif op == "/": v = checked(tdiv(lv, rv))
    elif op == "%":
        q = tdiv(lv, rv)
        v = lv - q * rv
    elif op == "&&": v = int(lv != 0 and rv != 0)
    elif op == "||": v = int(lv != 0 or rv != 0)
    else: v = int(eval(f"lv {op} rv"))
    return f"({ls} {op} {rs})", v


def check_fuzz(nexc, work, count=400, seed=20261205):
    rng = random.Random(seed)
    exprs = []
    while len(exprs) < count:
        try:
            exprs.append(gen(rng, rng.randint(1, 5)))
        except Skip:
            pass
    body = "\n".join(f'  check(m, "e{i}", {s}, 0);' for i, (s, _) in enumerate(exprs))
    prog = work / "fuzz.nex"
    prog.write_text("fn fuzz(m) {\n  st64(m, 15990000, 0);\n" + body + "\n  return 0;\n}\nfn main() { let m = mem_new(); return fuzz(m); }\n")
    exe = work / "fuzz"
    r = compile_program(nexc, HOST_TARGET, exe, [BOOT / "tests" / "conformance.nex", BOOT / "rt_native.nex", prog])
    assert r.returncode == 0, r.stderr
    got = run_native(exe).stdout.decode().splitlines()
    assert len(got) == count, len(got)
    for i, ((src, want), line) in enumerate(zip(exprs, got)):
        value = int(line.split(" = ")[1].split()[0])
        assert value == want, (src, value, want)
    print(f"PASS {count} random i64 expressions match an independent Python oracle")


# ------------------------------------------------------------------ f64 oracle
def bits(x):
    return struct.unpack("<q", struct.pack("<d", x))[0]


def unbits(v):
    return struct.unpack("<d", struct.pack("<q", v))[0]


def f_floor(x):
    if x != x or x in (float("inf"), float("-inf")) or x == int(x):
        return x
    return float(math.floor(x))


def f_op(op, a, b):
    inf = float("inf")
    if op == "f_add": return a + b
    if op == "f_sub": return a - b
    if op == "f_mul":
        if (a == 0 and abs(b) == inf) or (b == 0 and abs(a) == inf): return float("nan")
        return a * b
    if op == "f_div":
        if b == 0:
            if a == 0 or a != a: return float("nan")
            return math.copysign(inf, a) * math.copysign(1.0, b)
        if abs(a) == inf and abs(b) == inf: return float("nan")
        return a / b
    if op == "f_sqrt":
        if a != a or (a < 0): return float("nan")
        return math.sqrt(a)
    if op == "f_floor": return f_floor(a)
    if op == "f_neg": return -a
    if op == "f_abs": return math.copysign(a, 1.0)
    raise ValueError(op)


def check_float_fuzz(nexc, work, count=600, seed=7):
    rng = random.Random(seed)
    specials = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, 1e-308, 5e-324, -5e-324, 2.2250738585072014e-308, 1.7976931348623157e308,
                float("inf"), float("-inf"), float("nan"), 9007199254740993.0, 0.1, 1 / 3]
    def operand():
        if rng.random() < 0.35:
            return rng.choice(specials)
        return unbits(rng.getrandbits(63) * rng.choice([1, -1]))
    lines, cases = [], []
    for i in range(count):
        op = rng.choice(["f_add", "f_sub", "f_mul", "f_div", "f_sqrt", "f_floor", "f_neg", "f_abs", "f_lt", "f_le", "f_eq", "f_int"])
        a, b = operand(), operand()
        if op == "f_int":
            v = rng.choice([rng.getrandbits(63), -rng.getrandbits(63), rng.getrandbits(20), (1 << 53) + 1, -(1 << 63)])
            lines.append(f'  check(m, "x{i}", f_int({v if v >= 0 else "0 - " + str(-v - 1) + " - 1"}), 0);')
            cases.append(("bits", float(v)))
        elif op in ("f_lt", "f_le", "f_eq"):
            lines.append(f'  check(m, "x{i}", {op}({bits(a)}{"" if bits(a) >= 0 else ""}, {bits(b)}), 0);')
            cases.append(("int", int({"f_lt": a < b, "f_le": a <= b, "f_eq": a == b}[op])))
        elif op in ("f_sqrt", "f_floor", "f_neg", "f_abs"):
            lines.append(f'  check(m, "x{i}", {op}({bits(a)}), 0);')
            cases.append(("bits", f_op(op, a, 0.0)))
        else:
            lines.append(f'  check(m, "x{i}", {op}({bits(a)}, {bits(b)}), 0);')
            cases.append(("bits", f_op(op, a, b)))
    # Negative bit patterns are written as 0 - n - 1 so the literal stays in range.
    text = "\n".join(lines)
    import re
    text = re.sub(r"(?<![\w-])-(\d+)", lambda mo: f"(0 - {int(mo.group(1)) - 1} - 1)", text)
    prog = work / "ffuzz.nex"
    prog.write_text("fn ffuzz(m) {\n  st64(m, 15990000, 0);\n" + text + "\n  return 0;\n}\nfn main() { let m = mem_new(); return ffuzz(m); }\n")
    exe = work / "ffuzz"
    r = compile_program(nexc, HOST_TARGET, exe, [BOOT / "tests" / "conformance.nex", BOOT / "rt_native.nex", prog])
    assert r.returncode == 0, r.stderr
    got = run_native(exe).stdout.decode().splitlines()
    assert len(got) == count, (len(got), got[-3:])
    for (kind, want), line, src in zip(cases, got, lines):
        value = int(line.split(" = ")[1].split()[0])
        if kind == "int":
            assert value == want, (src, value, want)
        elif want != want:
            assert (value >> 52) & 0x7FF == 0x7FF and value & ((1 << 52) - 1), (src, hex(value))
        else:
            assert value == bits(want), (src, unbits(value), want)
    print(f"PASS {count} IEEE-754 binary64 operations bit-identical to a Python oracle")


# ------------------------------------------------------------------ wide and fused operations
def check_wide(nexc, work, count=400, seed=23):
    from fractions import Fraction
    rng = random.Random(seed)
    M = 1 << 64

    def signed(v):
        v %= M
        return v - M if v >= 1 << 63 else v

    def lit(v):
        return str(v) if v >= 0 else f"(0 - {-v - 1} - 1)"

    lines, want = [], []
    for i in range(count):
        a, b = signed(rng.getrandbits(64)), signed(rng.getrandbits(64))
        op = rng.choice(["wadd", "wsub", "wmul", "umulh", "ult", "clz", "f_fma"])
        if op == "clz":
            a = signed(rng.getrandbits(rng.randrange(0, 65)))
            lines.append(f'  check(m, "w{i}", clz({lit(a)}), 0);')
            want.append(64 - (a % M).bit_length())
        elif op == "f_fma":
            x, y, z = (rng.uniform(-1e3, 1e3) * 10.0 ** rng.randrange(-200, 200) for _ in range(3))
            if rng.random() < 0.3:
                z = -x * y  # cancellation exposes the single rounding
            if not all(map(math.isfinite, (x, y, z))):
                continue
            exact = Fraction(x) * Fraction(y) + Fraction(z)
            try:
                r = float(exact)
            except OverflowError:
                continue
            if r == 0 or abs(r) < 2.3e-308:
                continue  # signed zero and subnormal ties are covered by the Go-identical math suite
            lines.append(f'  check(m, "w{i}", f_fma({lit(bits(x))}, {lit(bits(y))}, {lit(bits(z))}), 0);')
            want.append(bits(r))
        else:
            ua, ub = a % M, b % M
            value = {"wadd": signed(ua + ub), "wsub": signed(ua - ub), "wmul": signed(ua * ub), "umulh": signed((ua * ub) >> 64), "ult": int(ua < ub)}[op]
            lines.append(f'  check(m, "w{i}", {op}({lit(a)}, {lit(b)}), 0);')
            want.append(value)
    prog = work / "wide.nex"
    prog.write_text("fn main() {\n  let m = mem_new();\n  st64(m, 15990000, 0);\n" + "\n".join(lines) + "\n  return 0;\n}\n")
    exe = work / "wide"
    r = compile_program(nexc, HOST_TARGET, exe, [BOOT / "tests" / "conformance.nex", BOOT / "rt_native.nex", prog])
    assert r.returncode == 0, r.stderr
    got = run_native(exe).stdout.decode().splitlines()
    assert len(got) == len(want), (len(got), len(want))
    for src, line, value in zip(lines, got, want):
        assert int(line.split(" = ")[1].split()[0]) == value, (src, line, value)
    # Clock and working directory: monotonic ticks, a real absolute path.
    probe = work / "probe.nex"
    probe.write_text("fn main() {\n  let m = mem_new();\n  let a = sys_ticks(m);\n  let b = sys_ticks(m);\n"
                     "  if b < a || sys_tick_hz(m) < 1000 { return 1; }\n  if sys_cwd(m, 1000, 2000) < 0 { return 2; }\n"
                     "  let n = 0;\n  while ld8(m, 1000 + n) != 0 { n = n + 1; }\n  sys_write(m, 1, 1000, n);\n  return 0;\n}\n")
    exe = work / "probe"
    assert compile_program(nexc, HOST_TARGET, exe, [probe]).returncode == 0
    r = run_native(exe, cwd=os.path.realpath(work))
    assert r.returncode == 0 and r.stdout.decode() == os.path.realpath(work), (r.returncode, r.stdout)
    print(f"PASS {len(want)} wrapping, unsigned and fused multiply-add results match exact Python arithmetic; clock and cwd intrinsics work")


# ------------------------------------------------------------------ heap
HEAP_FAULTS = [
    # stale: an unrooted reference survives a moving collection
    "let o = heap_alloc(m, h, 0, 1); let i = 0; while i < 5000 { heap_alloc(m, h, 0, 8); i = i + 1; } return heap_raw(m, h, o, 0);",
    # forged: an aligned address inside an object
    "let o = heap_alloc(m, h, 1, 3); heap_set_raw(m, h, o, 0, 99); return heap_raw(m, h, o + 8, 0);",
    "let o = heap_alloc(m, h, 1, 1); let p = heap_alloc(m, h, 1, 1); return heap_set_ref(m, h, o, 0, p + 8);",
    "let o = heap_alloc(m, h, 1, 1); return heap_set_ref(m, h, o, 0, 123456);",
    "let o = heap_alloc(m, h, 1, 1); return heap_ref(m, h, o, 1);",
    "let o = heap_alloc(m, h, 1, 1); return heap_raw(m, h, o, 1);",
    "let o = heap_alloc(m, h, 1, 1); return heap_raw(m, h, o, 0 - 1);",
    "let o = heap_alloc(m, h, 0 - 1, 5); return heap_byte(m, h, o, 5);",
    "let o = heap_alloc(m, h, 0 - 1, 5); return heap_raw(m, h, o, 0);",
    "let o = heap_alloc(m, h, 2, 0); return heap_len(m, h, o);",
    "return heap_root(m, h, 0);",
    "heap_push_root(m, h, 0); return heap_root(m, h, 1);",
    "return heap_set_root(m, h, 0, 8);",
    "return heap_alloc(m, h, 0 - 2, 1);",
]


def check_heap(nexc, work):
    tests = BOOT / "tests"
    vm = subprocess.run([NEX, "run", str(tests / "heap_vm.nex")], capture_output=True, text=True,
                        env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=1200)
    assert vm.returncode == 0, vm.stderr
    exe = work / "heap"
    r = compile_program(nexc, HOST_TARGET, exe, [tests / "heap_native.nex"])
    assert r.returncode == 0, r.stderr
    native = run_native(exe)
    assert native.returncode == 0 and native.stdout.decode() == vm.stdout, (native.stdout, vm.stdout)
    assert "FAIL" not in vm.stdout
    for i, body in enumerate(HEAP_FAULTS):
        src = work / f"hfault{i}.nex"
        src.write_text('fn main() {\n  let m = mem_new();\n  let h = heap_init(m, 1000000, 100000, 4, 1);\n  ' + body + "\n}\n")
        exe = work / f"hfault{i}"
        r = compile_program(nexc, HOST_TARGET, exe, [BOOT / "heap.nex", src])
        assert r.returncode == 0, (body, r.stderr)
        assert run_native(exe).returncode in TRAP, body
    stats = dict(line.split(" = ") for line in vm.stdout.splitlines())
    print(f"PASS heap: VM = native over {stats['total collections']} moving collections; {len(HEAP_FAULTS)} stale, forged or out-of-range accesses trap")
    print(f"     pacing on one steady workload: fixed {stats['fixed collections']} collections, peak limit {stats['fixed peak limit']} B;"
          f" adaptive {stats['adaptive collections']} collections, peak limit {stats['adaptive peak limit']} B")


# ------------------------------------------------------------------ OS-backed memory
# Every body runs after: m = mem_new(); base = sys_limit(m); sys_cap(m, base + 4 MiB).
OS_TRAPS = [
    # memory that was never mapped
    "return ld8(m, base);",
    "return ld64(m, base);",
    "return st8(m, base, 1);",
    "return st64(m, base, 1);",
    "sys_map(m, 1); return ld8(m, base + 65536);",
    "sys_map(m, 1); return ld64(m, base + 65529);",
    "sys_map(m, 1); return st8(m, base + 65528, 1);",
    "sys_map(m, 1); return st64(m, base + 65521, 1);",
    "sys_map(m, 4194304); return ld8(m, base + 4194304);",
    # use after release
    "let a = sys_map(m, 65536); st8(m, a, 1); sys_unmap(m, a, 65536); return ld8(m, a);",
    "let a = sys_map(m, 65536); sys_unmap(m, a, 65536); return st64(m, a, 1);",
    "let a = sys_map(m, 65536); sys_unmap(m, a, 65536); return ld8(m, a + 65535);",
    "let a = sys_map(m, 131072); sys_unmap(m, a + 65536, 65536); return ld8(m, a + 65536);",
    "let a = sys_map(m, 131072); sys_unmap(m, a + 65536, 65536); return ld64(m, a + 65529);",
    # the kernel interface goes through the same limit
    "return sys_write(m, 1, sys_limit(m) - 4, 8);",
    "sys_map(m, 65536); return sys_read(m, 0, sys_limit(m) - 12, 8);",
    "let a = sys_map(m, 65536); sys_unmap(m, a, 65536); return sys_write(m, 1, a, 1);",
    "return sys_open(m, sys_limit(m), 0);",
    "return sys_arg(m, 0, sys_limit(m) - 8, 10);",
    "return sys_cwd(m, sys_limit(m) - 8, 1024);",
    # heap lifetimes
    "let h = heap_open(m, 100000, 4, 1); let o = heap_alloc(m, h, 0, 1); heap_close(m, h); return heap_raw(m, h, o, 0);",
    "let h = heap_open(m, 100000, 4, 1); let o = heap_alloc(m, h, 1, 1); heap_close(m, h); return heap_ref(m, h, o, 0);",
    "let h = heap_open(m, 100000, 4, 1); let o = heap_alloc(m, h, 0 - 1, 5); heap_close(m, h); return heap_byte(m, h, o, 0);",
    "let h = heap_open(m, 100000, 4, 1); heap_close(m, h); return heap_alloc(m, h, 1, 1);",
    "let h = heap_open(m, 100000, 4, 1); heap_close(m, h); return heap_close(m, h);",
    "let h = heap_open(m, 100000, 4, 1); heap_close(m, h); return heap_stat(m, h, 10);",
    "let h = heap_open(m, 100000, 4, 1); heap_close(m, h); return heap_root(m, h, 0);",
    "let h = heap_init(m, 1000000, 100000, 4, 1); return heap_close(m, h);",
    "return heap_close(m, 123456);",
    "return heap_close(m, 0);",
    "return heap_close(m, 0 - 8);",
    # invalid arguments are misuse, not a refusal
    "return heap_open(m, 100000, 0, 1);",
    "return heap_open(m, 100000, 0 - 1, 1);",
    "return heap_open(m, 100000, 1048576, 1);",
    "return heap_open(m, 0 - 1, 4, 1);",
    "return heap_open(m, 0 - 9223372036854775807 - 1, 4, 1);",
    "return heap_open(m, 4096, 4, 1);",
    "return heap_open(m, 0, 4, 1);",
]
OS_EDGES = [
    ("sys_map(m, 1); return ld8(m, base + 65535);", 0),
    ("sys_map(m, 1); st8(m, base + 65527, 9); return ld8(m, base + 65527);", 9),
    ("sys_map(m, 1); return ld64(m, base + 65528);", 0),
    ("sys_map(m, 1); st64(m, base + 65520, 6); return ld64(m, base + 65520);", 6),
    ("sys_map(m, 4194304); st8(m, base + 4194295, 5); return ld8(m, base + 4194303) + ld8(m, base + 4194295);", 5),
    ("let a = sys_map(m, 65536); st8(m, a + 100, 3); sys_unmap(m, a, 65536); sys_map(m, 65536); return ld8(m, a + 100);", 0),
    ("let a = sys_map(m, 131072); st8(m, a + 10, 4); sys_unmap(m, a + 65536, 65536); return ld8(m, a + 10);", 4),
    ("return sys_map(m, 0) + 22;", 0),
    ("return sys_map(m, 4194305) + 12;", 0),
    ("sys_map(m, 4194304); return sys_map(m, 1) + 12;", 0),
    ("return sys_unmap(m, base, 65536) + 22;", 0),
    ("return sys_unmap(m, 0, 65536) + 22;", 0),
    ("return sys_cap(m, base + 4194305) + 1;", 0),
    ("return sys_cap(m, base - 1) + 16;", 0),
    ("return sys_cap(m, 0 - 1) - base - 4194304;", 0),
    ("sys_map(m, 65536); return sys_cap(m, base + 65536) - base - 65536;", 0),
    ("sys_map(m, 65536); sys_cap(m, base + 65536); return sys_map(m, 1) + 12;", 0),
    ("let h = heap_open(m, 100000, 4, 1); let o = heap_alloc(m, h, 0, 1); heap_set_raw(m, h, o, 0, 42); let r = heap_raw(m, h, o, 0); heap_close(m, h); return r;", 42),
    ("return heap_open(m, 4194304, 4, 1);", 0),
    ("return heap_open(m, 9223372036854775807, 4, 1);", 0),
    ("let h = heap_open(m, 100000, 4, 1); let g = heap_open(m, 100000, 4, 1); return heap_close(m, h) + 22;", 0),
    ("let h = heap_open(m, 100000, 4, 1); let g = heap_open(m, 100000, 4, 1); heap_close(m, g); return heap_close(m, h) + sys_limit(m) - base;", 0),
]


def os_program(body, native):
    pre = "let m = mem_new(); let base = sys_limit(m); sys_cap(m, base + 4194304);"
    return f"fn body(m, base) {{\n  {body}\n}}\nfn main() {{\n  {pre}\n  " + ("return body(m, base);" if native else "print(body(m, base)); return 0;") + "\n}\n"


def run_vm(work, name, src):
    real = os.path.realpath(work)  # /var is a symlink to /private/var on macOS
    rt = os.path.relpath(BOOT / "rt_vm.nex", real)
    heap = os.path.relpath(BOOT / "heap.nex", real)
    path = work / f"{name}.vm.nex"
    path.write_text(f'use "{rt}";\nuse "{heap}";\n' + src)
    return subprocess.run([NEX, "run", path.name], cwd=work, capture_output=True, text=True,
                          env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=300)


def check_heap_os(nexc, work):
    tests = BOOT / "tests"
    vm = subprocess.run([NEX, "run", str(tests / "heap_os_vm.nex")], capture_output=True, text=True,
                        env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=1200)
    assert vm.returncode == 0, vm.stderr
    assert "FAIL" not in vm.stdout and vm.stdout.endswith("failures = 0\n"), vm.stdout
    exe = work / "heap_os"
    r = compile_program(nexc, HOST_TARGET, exe, [tests / "heap_os_native.nex"])
    assert r.returncode == 0, r.stderr
    native = run_native(exe)
    assert native.returncode == 0 and native.stdout.decode() == vm.stdout, (native.stdout, vm.stdout)
    checks = vm.stdout.count(" = ") - 1
    # The 14 heap faults again, now on a heap the OS gave us.
    for i, body in enumerate(HEAP_FAULTS):
        src = work / f"hosfault{i}.nex"
        src.write_text('fn main() {\n  let m = mem_new();\n  let h = heap_open(m, 100000, 4, 1);\n  ' + body + "\n}\n")
        exe = work / f"hosfault{i}"
        r = compile_program(nexc, HOST_TARGET, exe, [BOOT / "heap.nex", src])
        assert r.returncode == 0, (body, r.stderr)
        assert run_native(exe).returncode in TRAP, body
    # Every access to memory that is not mapped traps natively, and the VM
    # simulation stops on the same programs (except the calls the VM does not have: read, write, open
    # and arg, which stage 0 serves from a file).
    vm_traps = 0
    for i, body in enumerate(OS_TRAPS):
        src = work / f"ostrap{i}.nex"
        src.write_text(os_program(body, True))
        exe = work / f"ostrap{i}"
        r = compile_program(nexc, HOST_TARGET, exe, [BOOT / "heap.nex", src])
        assert r.returncode == 0, (body, r.stderr)
        result = run_native(exe)
        assert result.returncode in TRAP, (body, result.returncode, result.stdout[-200:])
        if not any(f in body for f in ("sys_read(", "sys_write(", "sys_open(", "sys_arg(")):  # no VM equivalent
            v = run_vm(work, f"ostrap{i}", os_program(body, False))
            assert v.returncode != 0 and v.stdout.strip() == "" and "arena bounds" in v.stderr, (body, v.returncode, v.stderr[-200:])
            vm_traps += 1
    for i, (body, want) in enumerate(OS_EDGES):
        src = work / f"osedge{i}.nex"
        src.write_text(os_program(body, True))
        exe = work / f"osedge{i}"
        r = compile_program(nexc, HOST_TARGET, exe, [BOOT / "heap.nex", src])
        assert r.returncode == 0, (body, r.stderr)
        result = run_native(exe)
        assert result.returncode == want, (body, result.returncode, want)
        v = run_vm(work, f"osedge{i}", os_program(body, False))
        assert v.returncode == 0 and int(v.stdout.split()[-1]) % 256 == want, (body, v.stdout, v.stderr[-200:], want)
    print(f"PASS OS-backed memory: VM = native over {checks} checks (rounding, ceiling, exhaustion, stack-ordered release, heap lifetimes);"
          f" {len(OS_TRAPS)} accesses to unmapped or released memory trap natively, {vm_traps} of them also on the VM; {len(OS_EDGES)} boundary cases agree; the {len(HEAP_FAULTS)} heap faults trap on an OS heap")


def check_heap_fuzz(nexc, work, ops=3000, seed=11):
    rng = random.Random(seed)
    roots = [None] * 16
    objs = {}
    lines = []
    next_id = 1
    for _ in range(ops):
        r = rng.random()
        if r < 0.35:
            slot = rng.randrange(16)
            objs[next_id] = [None, None]
            roots[slot] = next_id
            lines.append(f"  if fz_new(m, h, {slot}, {next_id}) < 0 {{ return 1; }}")
            next_id += 1
        elif r < 0.75:
            a, b, f = rng.randrange(16), rng.randrange(16), rng.randrange(2)
            if roots[a] is not None:
                objs[roots[a]][f] = roots[b]
            lines.append(f"  fz_link(m, h, {a}, {b}, {f});")
        elif r < 0.9:
            slot = rng.randrange(16)
            roots[slot] = None
            lines.append(f"  fz_drop(m, h, {slot});")
        else:
            lines.append(f"  fz_garbage(m, h, {rng.randrange(1, 300)});")
    expect = []
    for slot in range(16):
        seen, stack, total = set(), [roots[slot]], 0
        while stack:
            o = stack.pop()
            if o is None or o in seen:
                continue
            seen.add(o)
            total += o
            stack.extend(objs[o])
        expect.append(total)
    checks = "\n".join(f'  check(m, "root{i}", fz_visit(m, h, heap_root(m, h, {i}), {i + 1000000}), {expect[i]});' for i in range(16))
    prog = work / "hfuzz.nex"
    prog.write_text("fn main() {\n  let m = mem_new();\n  let h = fz_init(m);\n  st64(m, 15990000, 0);\n" + "\n".join(lines) + "\n" + checks +
                    "\n  note_collections(m, h);\n  return ld64(m, 15990000);\n}\n"
                    "fn note_collections(m, h) { check(m, \"collections\", heap_stat(m, h, 10), heap_stat(m, h, 10)); return 0; }\n")
    exe = work / "hfuzz"
    r = compile_program(nexc, HOST_TARGET, exe, [BOOT / "tests" / "heap_fuzz_lib.nex", BOOT / "tests" / "conformance.nex", BOOT / "rt_native.nex", prog])
    assert r.returncode == 0, r.stderr
    out = run_native(exe)
    assert out.returncode == 0 and b"FAIL" not in out.stdout, out.stdout[-400:]
    collections = int(out.stdout.decode().splitlines()[-1].split(" = ")[1])
    assert collections > 20, collections
    print(f"PASS {ops} random graph mutations (cycles, sharing, drops) match a Python model across {collections} collections")


# ------------------------------------------------------------------ traps
TRAPS = [
    "let a = 9223372036854775807; return a + 1;",
    "let a = 0 - 9223372036854775807; return a - 2;",
    "let a = 4611686018427387904; return a * 2;",
    "let a = 0 - 3037000500; return a * 3037000500;",
    "let a = 0 - 9223372036854775807 - 1; return -a;",
    "let z = 0; return 5 / z;",
    "let z = 0; return 5 % z;",
    "let z = 0; return div(5, z);",
    "let a = 0 - 9223372036854775807 - 1; return a / (0 - 1);",
    "let a = 0 - 9223372036854775807 - 1; return div(a, 0 - 1);",
    f"return ld8(m, {MEM});",
    "return ld8(m, 0 - 1);",
    f"return st8(m, {MEM - 8}, 1);",
    "return st8(m, 0 - 1, 1);",
    "return st8(m, 100, 256);",
    "return st8(m, 100, 0 - 1);",
    f"return ld64(m, {MEM - 7});",
    "return ld64(m, 0 - 8);",
    f"return st64(m, {MEM - 15}, 1);",
    'return sbyte("ab", 2);',
    'return sbyte("ab", 0 - 1);',
    "return shl(1, 64);",
    "let inf = f_div(f_int(1), f_int(0)); return f_trunc(inf);",
    "let inf = f_div(f_int(1), f_int(0)); return f_trunc(f_sub(inf, inf));",
    "return f_trunc(f_mul(f_int(4611686018427387904), f_int(2)));",
    "return f_trunc(f_mul(f_int(0 - 4611686018427387904), f_int(3)));",
    "return shr(1, 0 - 1);",
    "return sys_arg(m, 99, 0, 10);",
    "return sys_arg(m, 0, 0, 0);",
    f"return sys_arg(m, 0, {MEM - 8}, 10);",
    f"return sys_write(m, 1, {MEM - 4}, 8);",
    f"return sys_read(m, 0, {MEM - 12}, 8);",
    f"return sys_open(m, {MEM}, 0);",
]
EDGES = [
    (f"return ld8(m, {MEM - 1});", 0),
    (f"st8(m, {MEM - 9}, 7); return ld8(m, {MEM - 9});", 7),
    (f"return ld64(m, {MEM - 8});", 0),
    (f"st64(m, {MEM - 16}, 5); return ld64(m, {MEM - 16});", 5),
    ('return sbyte("ab", 1);', 98),
    ("return shr(shl(3, 63), 63);", 1),
    ("let a = 0 - 9223372036854775807; return (a - 1) % (0 - 1);", 0),
    ("return sys_arg(m, 0, 1000, 2) + 100;", 99),
    ("return sys_argc(m);", 1),
    ("return f_trunc(f_int(0 - 9223372036854775807 - 1)) + 9223372036854775807 + 1;", 0),
    ("return f_trunc(f_div(f_int(0 - 7), f_int(2))) + 10;", 7),
]


def check_traps(nexc, work):
    for i, body in enumerate(TRAPS):
        src = work / f"trap{i}.nex"
        src.write_text("fn main() {\n  let m = mem_new();\n  " + body + "\n}\n")
        exe = work / f"trap{i}"
        r = compile_program(nexc, HOST_TARGET, exe, [src])
        assert r.returncode == 0, (body, r.stderr)
        result = run_native(exe)
        assert result.returncode in TRAP, (body, result.returncode)
    for i, (body, want) in enumerate(EDGES):
        src = work / f"edge{i}.nex"
        src.write_text("fn main() {\n  let m = mem_new();\n  " + body + "\n}\n")
        exe = work / f"edge{i}"
        assert compile_program(nexc, HOST_TARGET, exe, [src]).returncode == 0, body
        result = run_native(exe)
        assert result.returncode == want, (body, result.returncode, want)
    print(f"PASS {len(TRAPS)} checked faults trap before touching memory; {len(EDGES)} boundary cases succeed")


# ------------------------------------------------------------------ diagnostics
DIAGNOSTICS = [
    ("fn main() { return x; }", "unknown variable", 1),
    ("fn main() {\n  let a = 1;\n  let a = 2;\n  return a;\n}", "duplicate variable", 3),
    ("fn main() {\n  return f(1);\n}", "undefined function", 2),
    ("fn f(a) { return a; }\nfn main() { return f(1, 2); }", "wrong number of arguments", 2),
    ("fn main() { return 1.5; }", "only integer literals", 1),
    ('fn main() {\n  return "abc;\n}', "unterminated string", 2),
    ("fn main() { return 9223372036854775808; }", "out of i64 range", 1),
    ("fn helper() { return 0; }", "missing 'fn main()'", None),
    ("fn main() {\n  return 1\n}", "expected ';'", 3),
    ('use "lib.nex";\nfn main() { return 0; }', "cannot read input file", 1),
    ('use "/etc/passwd";\nfn main() { return 0; }', "non-empty relative path", 1),
    ('use main;\nfn main() { return 0; }', "quoted path", 1),
    ("fn ld8(a) { return a; }\nfn main() { return 0; }", "reserved name", 1),
    ("fn main() { let while = 1; return 0; }", "reserved name", 1),
    ("fn f(a, b, c, d, e, f, g, h, i) { return 0; }\nfn main() { return 0; }", "more than eight", 1),
    ("fn main() {\n\n  return 1 @ 2;\n}", "unexpected character", 3),
    ('fn main() { return sbyte("\\q", 0); }', "invalid escape", 1),
    ("fn main() { return ld8(1); }", "wrong number of arguments", 1),
    ("fn f() { return 0; }\nfn f() { return 1; }\nfn main() { return 0; }", "duplicate function", 2),
    ("fn main() { if 1 { return 0; } else return 1; }", "expected '{'", 1),
]


def check_diagnostics(nexc, work):
    for i, (src, message, line) in enumerate(DIAGNOSTICS):
        path = work / f"bad{i}.nex"
        path.write_text(src)
        out = work / f"bad{i}"
        r = compile_program(nexc, HOST_TARGET, out, [path])
        err = r.stderr.decode()
        assert r.returncode == 1 and r.stdout == b"" and not out.exists(), (src, r)
        assert message in err, (src, err)
        if line is not None:
            assert f"{path}:{line}: " in err, (src, err, line)
    # The second of two inputs is named in its own diagnostic.
    first = work / "first.nex"
    first.write_text("fn main() {\n  return helper();\n}\n")
    second = work / "second.nex"
    second.write_text("fn helper() {\n  let a = 1;\n  return b;\n}\n")
    r = compile_program(nexc, HOST_TARGET, work / "pair", [first, second])
    assert r.returncode == 1 and f"{second}:3: unknown variable" in r.stderr.decode(), r.stderr
    # Modules: diamond and cycle load each file once; '..' resolves against
    # the including file; a fault inside a module names that module.
    lib = work / "mods" / "lib"
    lib.mkdir(parents=True)
    (work / "mods" / "app.nex").write_text('use "lib/a.nex";\nuse "lib/b.nex";\nfn main() { return a() + b(); }\n')
    (lib / "a.nex").write_text('use "d.nex";\nuse "../app.nex";\nfn a() { return d() * 10; }\n')
    (lib / "b.nex").write_text('use "./d.nex";\nfn b() { return d() + 1; }\n')
    (lib / "d.nex").write_text('use "../lib/../lib/d.nex";\nfn d() { return 4; }\n')
    exe = work / "mods-app"
    r = compile_program(nexc, HOST_TARGET, exe, [work / "mods" / "app.nex"])
    assert r.returncode == 0, r.stderr
    assert run_native(exe).returncode == 45
    (lib / "d.nex").write_text('fn d() {\n  return nope;\n}\n')
    r = compile_program(nexc, HOST_TARGET, exe, [work / "mods" / "app.nex"])
    assert r.returncode == 1 and b"/mods/lib/d.nex:2: unknown variable" in r.stderr, r.stderr
    r = compile_program(nexc, HOST_TARGET, work / "missing", [work / "does-not-exist.nex"])
    assert r.returncode == 1 and b"cannot read input file" in r.stderr
    r = run_native(nexc)
    assert r.returncode == 2 and b"usage" in r.stderr
    r = run_native(nexc, "windows", work / "x", first)
    assert r.returncode == 2 and b"usage" in r.stderr
    print(f"PASS {len(DIAGNOSTICS) + 4} diagnostics with file, line and no partial output; modules load once")


def check_simd(nexc, work):
    simd = work / "simd-axpy"
    r = compile_program(nexc, HOST_TARGET, simd, [BOOT / "tests" / "simd_axpy.nex"])
    assert r.returncode == 0, (r.stdout, r.stderr)
    r = run_native(simd)
    assert r.returncode == 0 and b"FAIL" not in r.stdout and len(r.stdout.splitlines()) == 12, (r.stdout, r.stderr)
    # Check that the independent assembler's exact vector opcodes are present.
    image = simd.read_bytes()
    for opcode in (0x4e080c62, 0x6e62dc21, 0x4e61d400, 0x5e180422, 0x1e622800):
        assert struct.pack("<I", opcode) in image
    for mode in range(1, 7):
        r = run_native(simd, mode)
        assert r.returncode in TRAP, (mode, r.returncode, r.stderr)
    print("PASS native binary64 SIMD axpy/dot: exact lanes, ordered sums, aliasing, no contraction and 6 bounds traps")
    gc_kernel = work / "tensor-gc"
    r = compile_program(nexc, HOST_TARGET, gc_kernel, [BOOT / "tests" / "tensor_gc.nex"])
    assert r.returncode == 0, (r.stdout, r.stderr)
    r = run_native(gc_kernel)
    assert r.returncode == 0 and not r.stdout and not r.stderr, (r.returncode, r.stdout, r.stderr)
    print("PASS GEMM, convolution, spatial blocks, stride-two, GroupNorm SiLU, MHA and weight decoders: forced moving collection, preserved roots and exact outputs")
    # Independent IEEE binary oracle. Never use NEX's scalar decoder to
    # generate expected bits. Canonicalize signed zero by contract.
    fixture = work / "weight-bits-oracle.bin"
    def record(bits,tag,value):
        expected = 0xffffffffffffffff if not math.isfinite(value) else struct.unpack("<Q",struct.pack("<d",0.0 if value==0 else value))[0]
        return struct.pack("<IIQ",bits,tag,expected)
    with fixture.open("wb") as f:
        for bits in range(65536):
            f.write(record(bits,0,struct.unpack("<e",struct.pack("<H",bits))[0]))
            f.write(record(bits,1,struct.unpack("<f",struct.pack("<I",bits<<16))[0]))
        rng=random.Random(4628)
        for _ in range(100000):
            bits=rng.getrandbits(32)
            f.write(record(bits,2,struct.unpack("<f",struct.pack("<I",bits))[0]))
    r=run_native(gc_kernel,fixture)
    assert r.returncode==0 and not r.stdout and not r.stderr,(r.returncode,r.stdout,r.stderr)
    print("PASS native bit-exact weight widening: 231072 IEEE patterns and nonfinite refusals")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        nexc, digest = bootstrap(work / "boot")
        print(f"PASS native fixed point ({HOST_TARGET}): nexc1 = nexc2 = nexc3, sha256 {digest}")
        parse_image((work / "boot" / "nexc3").read_bytes(), HOST_TARGET)
        check_cross_targets(nexc, work)
        check_conformance(nexc, work)
        check_fuzz(nexc, work)
        check_float_fuzz(nexc, work)
        check_wide(nexc, work)
        check_heap(nexc, work)
        check_heap_os(nexc, work)
        check_heap_fuzz(nexc, work)
        check_traps(nexc, work)
        check_diagnostics(nexc, work)
        import range_io_check
        import sys
        range_io_check.check(sys.modules[__name__], nexc, work)
        check_simd(nexc, work)


if __name__ == "__main__":
    main()
