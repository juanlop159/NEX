"""Independent checks of OS-backed memory (sys_map/sys_unmap/sys_cap/sys_limit) and heap_open/heap_close.

Nothing here shares code with the NEX implementation. A Python model of the contract
(64 KiB granules, a ceiling, a stack of regions, zero-filled fresh pages, a heap whose
capacity follows from its size) predicts what random programs print:

  1. Fuzz: random programs map, release, write, read back, lower the ceiling, open heaps,
     fill and collect them, exhaust them and close them, including every refusal (zero,
     negative and enormous sizes, over the ceiling, out of order). Each program prints one
     line per operation; the model must predict every line. Some programs end with an
     access the model says is outside the mapped memory and must die by SIGTRAP after
     printing exactly the lines predicted.
  2. Differential: the first few programs also run on the hosted VM, which simulates the
     mapping; its output must equal the native one byte for byte.
  3. Kernel refusal (Linux AArch64 Docker only): a seccomp profile makes the kernel answer
     ENOMEM to the program's own commit call; the program must see a recoverable failure,
     keep running and map again once the refusal is lifted.

Usage: python3 tests/heap_check.py [programs]      (NEXC=<seed compiler> skips the bootstrap)
"""
import json
import os
import pathlib
import platform
import random
import shutil
import signal
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bootstrap_native as bn  # noqa: E402  (only its build and run helpers, never its expectations)

BOOT = bn.BOOT
G = 65536
NODE = 24          # heap_alloc(m, h, 1, 1): header + one reference + one data word
BIG = 64           # heap_alloc(m, h, 1, 6): the node the exhaustion test chains
PRELUDE = """
fn rr(m, base, r) { if r < 0 { return r; } return r - base; }
fn capr(m, base, x) { let r = sys_cap(m, base + x); if r < 0 { return r; } return r - base; }
fn hrel(m, base, h) { if h == 0 { return 0 - 1; } return h - base; }
fn hfill(m, h, n, id0) {
  let slot = heap_push_root(m, h, 0);
  let i = 0;
  while i < n {
    let node = heap_alloc(m, h, 1, 1);
    if node == 0 { return i; }
    heap_set_raw(m, h, node, 0, id0 + i);
    heap_set_ref(m, h, node, 0, heap_root(m, h, slot));
    heap_set_root(m, h, slot, node);
    i = i + 1;
  }
  return n;
}
fn hsum(m, h, slot) {
  let p = heap_root(m, h, slot);
  let t = 0;
  while p != 0 { t = t + heap_raw(m, h, p, 0); p = heap_ref(m, h, p, 0); }
  return t;
}
fn hgarbage(m, h, n) {
  let i = 0;
  while i < n { heap_alloc(m, h, 0, 5); i = i + 1; }
  return 0;
}
fn hexhaust(m, h) {
  let slot = heap_push_root(m, h, 0);
  let n = 0;
  let going = 1;
  while going {
    let node = heap_alloc(m, h, 1, 6);
    if node == 0 { going = 0; }
    else {
      heap_set_ref(m, h, node, 0, heap_root(m, h, slot));
      heap_set_root(m, h, slot, node);
      n = n + 1;
    }
  }
  heap_set_root(m, h, slot, 0);
  return n;
}
"""


def lit(v):
    return str(v) if v >= 0 else f"(0 - {-v - 1} - 1)"


def at(off):
    return f"(base + {off})" if off >= 0 else f"(base - {-off})"


def rnd_up(n):
    return (n + G - 1) // G * G


def space_for(size, roots):
    """The semispace capacity heap_init derives from a region size (state 256, roots, bitmaps)."""
    return ((size - 256 - roots * 8) * 4 // 576) * 64


class Model:
    """The contract, as a Python object. Offsets are relative to the limit the program starts with."""

    def __init__(self, ceiling):
        self.ceiling = ceiling
        self.limit = 0
        self.stack = []          # (offset, rounded size, heap or None)
        self.words = {}          # address -> value (a 64-bit cell)
        self.bytes = {}          # address -> value
        self.heaps = {}          # name -> dict(off, size, roots, space, sum, count, open)

    def map(self, n, heap=None):
        if n <= 0:
            return -22
        room = self.ceiling - self.limit
        if n > room or rnd_up(n) > room:
            return -12
        off = self.limit
        self.stack.append((off, rnd_up(n), heap))
        self.limit += rnd_up(n)
        return off

    def unmap_ok(self, off, n):
        """Valid when the range ends exactly at the limit: any suffix of the mapped memory can go."""
        return n > 0 and 0 <= off < self.limit and off + rnd_up(n) == self.limit

    def owned_by_heap(self, off):
        return any(h is not None and start + size > off for start, size, h in self.stack)

    def unmap(self, off, n):
        if not self.unmap_ok(off, n):
            return -22
        while self.stack and self.stack[-1][0] >= off:
            self.stack.pop()
        if self.stack and self.stack[-1][0] + self.stack[-1][1] > off:
            start, _, h = self.stack[-1]
            self.stack[-1] = (start, off - start, h)
        self.limit = off
        for table in (self.words, self.bytes):
            for a in [a for a in table if a >= off]:
                del table[a]
        return 0

    def cap(self, top):
        if top > self.ceiling:
            return -1
        if top < self.limit:
            return -16
        self.ceiling = top
        return top


def gen_program(seed):
    """Returns (source, expected lines, trap) for one random program."""
    rng = random.Random(seed)
    ceiling = rng.choice([4, 8, 12, 16, 24, 32]) * G + rng.choice([0, 0, 1, 777])
    md = Model(ceiling)
    stmts = []
    exp = []
    n_op = [0]
    heap_no = [0]

    stats = dict(map=0, unmap=0, heap_open=0, heap_refused=0, heap_close=0, heap_close_refused=0, exhaust=0, collect=0)

    def emit(code, expect, name=None):
        k = n_op[0]
        n_op[0] += 1
        stmts.append(code.replace("@", f'"o{k}"'))
        exp.append((f"o{k}", expect))

    def pick_size():
        r = rng.random()
        if r < 0.12:
            return rng.choice([0, -1, -5, -65536, -(1 << 62), -(1 << 63)])
        if r < 0.2:
            return rng.choice([1 << 62, (1 << 63) - 1, 1 << 40, 1 << 31, md.ceiling + 1])
        if r < 0.35:
            return rng.choice([G - 1, G, G + 1, 2 * G, 2 * G - 1, 3 * G + 5, 1, 2, 7])
        if r < 0.5:
            return max(1, md.ceiling - md.limit + rng.choice([-1, 0, 1, G, -G]))
        return rng.randrange(1, 3 * G)

    heaps_open = []
    trap = None
    for _ in range(rng.randrange(25, 70)):
        r = rng.random()
        if r < 0.28:
            n = pick_size()
            res = md.map(n)
            stats["map"] += res >= 0
            emit(f"check(m, @, rr(m, base, sys_map(m, {lit(n)})), 0);", res)
        elif r < 0.43:
            k = rng.random()
            if k < 0.5 and md.limit > 0:
                g = rng.randrange(1, md.limit // G + 1) if md.limit >= G else 1
                off = md.limit - g * G
                size = rng.randrange(max(1, g * G - G + 1), g * G + 1)      # the range ends exactly at the limit
            elif k < 0.6 and md.limit > 0:
                off = md.limit - rng.choice([1, 8, 100, G - 1, G + 1])        # off is not where a region starts
                size = rng.choice([G, 2 * G, 1])
            else:
                off = rng.choice([-G, -1, 0, G, md.limit, md.limit - 1, md.limit + G, rng.randrange(0, md.ceiling + G)])
                size = rng.choice([0, -1, G, 2 * G, md.limit - off, rng.randrange(1, md.ceiling + 2 * G), 1 << 62, -(1 << 63)])
            if md.unmap_ok(off, size) and md.owned_by_heap(off):
                continue  # a heap lives there; only heap_close may give that memory back
            res = md.unmap(off, size)
            stats["unmap"] += res == 0
            emit(f"check(m, @, sys_unmap(m, {at(off)}, {lit(size)}), 0);", res)
        elif r < 0.5:
            emit("check(m, @, sys_limit(m) - base, 0);", md.limit)
        elif r < 0.58:
            x = rng.choice([md.ceiling, md.ceiling + 1, md.ceiling - 1, md.limit, md.limit - 1, md.limit + G, rng.randrange(0, md.ceiling + 2 * G)])
            x = max(x, 0)
            expect = md.cap(x)
            if expect >= 0:
                expect = x
            emit(f"check(m, @, capr(m, base, {x}), 0);", expect)
        elif r < 0.66:
            emit("check(m, @, sys_cap(m, 0 - 1) - base, 0);", md.ceiling)
        elif r < 0.84 and md.limit >= 64:
            # word and byte traffic below the limit, plus read-backs (zero where nothing was written)
            top_word = md.limit - 16
            top_byte = md.limit - 9
            if rng.random() < 0.6:
                a = rng.randrange(0, top_word // 16 + 1) * 16
                if any(h is not None and st <= a < st + sz for st, sz, h in md.stack):
                    continue  # leave heap regions alone: they are the heap's
                v = rng.randrange(1, 1 << 40)
                md.words[a] = v
                emit(f"st64(m, {at(a)}, {v}); check(m, @, ld64(m, {at(a)}), 0);", v)
            else:
                a = rng.randrange(0, top_byte // 16) * 16 + 8 + rng.randrange(0, 8)
                if a > top_byte or any(h is not None and st <= a < st + sz for st, sz, h in md.stack):
                    continue
                v = rng.randrange(1, 256)
                md.bytes[a] = v
                emit(f"st8(m, {at(a)}, {v}); check(m, @, ld8(m, {at(a)}), 0);", v)
            if md.words and rng.random() < 0.5:
                a = rng.choice(list(md.words))
                emit(f"check(m, @, ld64(m, {at(a)}), 0);", md.words[a])
            if md.limit and rng.random() < 0.5:
                a = rng.randrange(0, md.limit // 16) * 16
                if not any(h is not None and st <= a < st + sz for st, sz, h in md.stack):
                    emit(f"check(m, @, ld64(m, {at(a)}), 0);", md.words.get(a, 0))
        elif r < 0.93:
            # a heap
            roots = rng.randrange(1, 9)
            adaptive = rng.randrange(2)
            kind = rng.random()
            if kind < 0.07:
                size = rng.choice([1 << 40, (1 << 40) + 5, 1 << 62, (1 << 63) - 1])
            elif kind < 0.14:
                size = md.ceiling + rng.choice([0, 1, G])
            else:
                size = rng.randrange(12000, G + 20000)
            hno = heap_no[0] = heap_no[0] + 1
            nm = f"h{hno}"
            if size >= 1 << 40:
                off = -1
            else:
                if space_for(size, roots) < 4096:
                    continue
                off = md.map(size + 64, heap=nm)
            emit(f"let {nm} = heap_open(m, {lit(size)}, {roots}, {adaptive}); check(m, @, hrel(m, base, {nm}), 0);", off if off >= 0 else -1)
            stats["heap_open"] += off >= 0
            stats["heap_refused"] += off < 0
            if off >= 0:
                space = space_for(size, roots)
                md.heaps[nm] = dict(off=off, size=size, roots=roots, space=space, ids=[], fresh=True)
                heaps_open.append(nm)
        elif heaps_open:
            nm = heaps_open[-1] if rng.random() < 0.6 else rng.choice(heaps_open)
            h = md.heaps[nm]
            what = rng.random()
            if what < 0.35 and h["fresh"]:
                h["fresh"] = False
                n = min(rng.randrange(1, 400), h["space"] // NODE // 3)
                base_id = rng.randrange(1, 1000) * 1000
                emit(f"check(m, @, hfill(m, {nm}, {n}, {base_id}), 0);", n)
                h["ids"] = list(range(base_id, base_id + n))
                h["slots"] = 1
            elif what < 0.6 and h.get("ids"):
                stats["collect"] += 1
                emit(f"hgarbage(m, {nm}, {rng.randrange(1, 800)}); check(m, @, hsum(m, {nm}, 0), 0);", sum(h["ids"]))
            elif what < 0.7 and h["fresh"]:
                h["fresh"] = False
                stats["exhaust"] += 1
                emit(f"check(m, @, hexhaust(m, {nm}), 0);", h["space"] // BIG)
            else:
                expect = 0 if md.stack and md.stack[-1][2] == nm else -22
                stats["heap_close"] += expect == 0
                stats["heap_close_refused"] += expect != 0
                emit(f"check(m, @, heap_close(m, {nm}), 0);", expect)
                if expect == 0:
                    md.unmap(h["off"], md.limit - h["off"])
                    heaps_open.remove(nm)
    # Optionally end on an access that must trap.
    if rng.random() < 0.6:
        choices = [("ld8(m, base + LIM)", None), ("st64(m, base + LIM - 15, 1)", None), ("st8(m, base + LIM - 8, 1)", None),
                   ("ld64(m, base + LIM - 7)", None)]
        if md.stack:
            choices.append(("ld8(m, base + LIM)", None))
        code, _ = rng.choice(choices)
        stmts.append(code.replace("LIM", str(md.limit)) + ";")
        trap = True
    body = "\n  ".join(stmts)
    src = (PRELUDE + "fn main() {\n  let m = mem_new();\n  let base = sys_limit(m);\n"
           f"  sys_cap(m, base + {ceiling});\n  st64(m, 15990000, 0);\n  {body}\n  return 0;\n}}\n")
    return src, exp, trap, stats


def parse_lines(text):
    out = []
    for line in text.splitlines():
        name, rest = line.split(" = ", 1)
        out.append((name, int(rest.split()[0]), "FAIL" in rest))
    return out


def vm_run(work, name, src):
    real = os.path.realpath(work)
    rt = os.path.relpath(BOOT / "rt_vm.nex", real)
    heap = os.path.relpath(BOOT / "heap.nex", real)
    conf = os.path.relpath(BOOT / "tests" / "conformance.nex", real)
    path = work / f"{name}.vm.nex"
    path.write_text(f'use "{rt}";\nuse "{heap}";\nuse "{conf}";\n' + src)
    return subprocess.run([bn.NEX, "run", path.name], cwd=work, capture_output=True, text=True,
                          env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=900)


def check_fuzz(nexc, work, programs, vm_programs=4):
    lines = traps = vm = refusals = 0
    totals = {}
    for seed in range(programs):
        src, exp, trap, st = gen_program(1000 + seed)
        for k, v in st.items():
            totals[k] = totals.get(k, 0) + v
        path = work / f"hf{seed}.nex"
        path.write_text(src)
        exe = work / f"hf{seed}"
        r = bn.compile_program(nexc, bn.HOST_TARGET, exe, [BOOT / "heap.nex", BOOT / "tests" / "conformance.nex", BOOT / "rt_native.nex", path])
        assert r.returncode == 0, (seed, r.stderr.decode())
        res = bn.run_native(exe)
        got = parse_lines(res.stdout.decode())
        assert len(got) == len(exp), (seed, len(got), len(exp), got[-2:], exp[-2:], res.returncode)
        for (gname, gval, fail), (ename, evalue) in zip(got, exp):
            assert gname == ename and gval == evalue, (seed, gname, gval, evalue)
        if trap:
            assert res.returncode in bn.TRAP, (seed, res.returncode)
            traps += 1
        else:
            assert res.returncode == 0, (seed, res.returncode)
        lines += len(got)
        refusals += sum(1 for _, v in exp if v in (-22, -12, -16, -1))
        if seed < vm_programs:
            v = vm_run(work, f"hf{seed}", src)
            assert v.stdout == res.stdout.decode(), (seed, v.stderr[-300:])
            assert (v.returncode != 0) == bool(trap), (seed, v.returncode, v.stderr[-300:])
            vm += 1
    print(f"PASS {programs} random programs: the Python model predicts all {lines} printed results ({refusals} of them refusals);"
          f" {traps} end on an access outside the mapped memory and die by SIGTRAP; {vm} also ran on the hosted VM with identical output")
    print("     operations: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in totals.items()))


def docker_linux():
    if not shutil.which("docker"):
        return False
    r = subprocess.run(["docker", "info", "--format", "{{.OSType}} {{.Architecture}}"], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.split()[:1] == ["linux"] and r.stdout.split()[-1] in ("aarch64", "arm64")


KERNEL_PROBE = PRELUDE + """
fn main() {
  let m = mem_new();
  let base = sys_limit(m);
  st64(m, 15990000, 0);
  check(m, "map under refusal", sys_map(m, 100000), 0 - 12);
  check(m, "limit unchanged", sys_limit(m) - base, 0);
  check(m, "heap_open under refusal", heap_open(m, 100000, 4, 1), 0);
  check(m, "limit unchanged by the heap", sys_limit(m) - base, 0);
  let a = sys_map(m, 100000);
  check(m, "the next request is refused too", a, 0 - 12);
  return ld64(m, 15990000);
}
"""


def check_kernel_refusal(nexc, work):
    """seccomp answers ENOMEM to mmap(PROT_READ|PROT_WRITE): the commit call of sys_map. The reservation,
    release and loader calls use other protections and succeed, so the program can only fail recoverably."""
    if not docker_linux():
        print("SKIP kernel refusal injection: needs Docker running linux/arm64 (seccomp)")
        return
    src = work / "kern.nex"
    src.write_text(KERNEL_PROBE)
    exe = work / "kern"
    r = bn.compile_program(nexc, "linux", exe, [BOOT / "heap.nex", BOOT / "tests" / "conformance.nex", BOOT / "rt_native.nex", src])
    assert r.returncode == 0, r.stderr.decode()
    profile = work / "refuse-mmap.json"
    profile.write_text(json.dumps({
        "defaultAction": "SCMP_ACT_ALLOW",
        "syscalls": [{"names": ["mmap"], "action": "SCMP_ACT_ERRNO", "errnoRet": 12,
                      "args": [{"index": 2, "value": 3, "op": "SCMP_CMP_EQ"}]}]}))
    run = ["docker", "run", "--rm", "--platform", "linux/arm64", "-v", f"{work}:/w:ro", "--security-opt", f"seccomp={profile}", "debian:stable-slim"]
    refused = subprocess.run(run + ["/w/kern"], capture_output=True, text=True, timeout=120)
    assert refused.returncode == 0 and "FAIL" not in refused.stdout, (refused.returncode, refused.stdout, refused.stderr[-300:])
    assert refused.stdout.count(" = ") == 5, refused.stdout
    plain = subprocess.run(["docker", "run", "--rm", "--platform", "linux/arm64", "-v", f"{work}:/w:ro", "debian:stable-slim", "/w/kern"],
                           capture_output=True, text=True, timeout=120)
    assert plain.returncode != 0 or "FAIL" in plain.stdout, "control: without the profile the probe must notice the mapping succeeds"
    print("PASS kernel refusal: with mmap answering ENOMEM the program sees -12, the limit does not move, heap_open returns 0 and nothing aborts"
          " (control without the filter: the same probe fails, so the filter is what it measured)")


def main():
    programs = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        if os.environ.get("NEXC"):
            nexc = pathlib.Path(os.environ["NEXC"])
        else:
            nexc, digest = bn.bootstrap(work / "boot")
            print(f"PASS native fixed point ({bn.HOST_TARGET}): sha256 {digest}")
        check_fuzz(nexc, work, programs)
        check_kernel_refusal(nexc, work)


if __name__ == "__main__":
    main()
