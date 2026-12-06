"""Equivalence of the SSA optimizer (lib/ssa.nex) with the bytecode it rewrites.

  1. Round trip: lib/bytecode.nex rewrites the compiler's bytecode byte for byte.
  2. Build and verify: SSA of every function of the compiler, with dominance of
     every use, checked by tests/ssa/build.nex.
  3. Corpus: every program of tests/ and examples/ is compiled, optimized
     through SSA, and both versions are executed. Exit status, stdout, stderr
     and written files must be identical (traps included). Reports the change
     in size and in executed instructions.
  4. Fuzz: random programs with loops, branches, && and ||, repeated and
     constant expressions, and deliberate traps, run before and after.
  5. Regressions: tests/ssa/programs, found by an independent review.
  6. Fixed point: the optimized compiler, run on nexvm, compiles the compiler
     to the same bytecode as the original.

    python3 tests/ssa_conformance.py [--fuzz N]
"""
import json
import os
import time
import pathlib
import random
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bootstrap_native as bn  # noqa: E402
import nexvm_native as nv  # noqa: E402

ROOT = bn.ROOT
NEX = bn.NEX
ENV = dict(os.environ, NEX_NO_UPDATE="1")


def run(cmd, cwd, timeout=900):
    return subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, timeout=timeout, env=ENV)


def optimize(work, program_json):
    """Return the optimized bytecode of a program, computed by the NEX tool."""
    d = pathlib.Path(tempfile.mkdtemp(dir=work))
    shutil.copy(program_json, d / "in.json")
    r = run([NEX, "run", ROOT / "tests" / "ssa" / "optimize.nex"], d)
    assert r.returncode == 0, r.stderr.decode()
    return d / "out.json", r.stdout.decode().strip()


def execute(program_json, args, cwd, timeout=900):
    r = run([NEX, "exec", program_json, *args], cwd, timeout)
    files = {p.name: p.read_bytes() for p in sorted(pathlib.Path(cwd).iterdir()) if p.is_file() and p.suffix in (".png", ".ppm", ".wav", ".txt", ".avi")}
    return r.returncode, nv.mask_timing(r.stdout.decode(errors="replace")), r.stderr.decode(errors="replace"), files


def static_counts(path):
    fs = json.loads(pathlib.Path(path).read_text())["Functions"]
    return sum(len(f["Code"]) for f in fs.values())


def check_round_trip(work):
    d = pathlib.Path(tempfile.mkdtemp(dir=work))
    shutil.copy(nv.CORE, d / "core.json")
    r = run([NEX, "run", ROOT / "tests" / "ssa" / "roundtrip.nex"], d)
    assert r.returncode == 0, r.stderr.decode()
    print("PASS", r.stdout.decode().strip())


def check_build(work):
    d = pathlib.Path(tempfile.mkdtemp(dir=work))
    shutil.copy(nv.CORE, d / "core.json")
    r = run([NEX, "run", ROOT / "tests" / "ssa" / "build.nex"], d)
    assert r.returncode == 0, r.stderr.decode()
    print("PASS", r.stdout.decode().strip())


def check_corpus(work):
    programs = sorted(str(p.relative_to(ROOT)) for d in ("tests", "examples") for p in (ROOT / d).glob("*.nex"))
    tree = work / "corpus"
    for d in ("lib", "tests", "examples", "core"):
        shutil.copytree(ROOT / d, tree / d)
    before = after = compared = rejected = 0
    slow = quick = 0.0
    for rel in programs:
        built = work / "built.json"
        if built.exists():
            built.unlink()
        r = run([NEX, "build", tree / rel, "-o", built], tree)
        if r.returncode != 0:
            rejected += 1
            continue
        opt, _ = optimize(work, built)
        args = nv.ARGS.get(rel, [])
        base = work / "run-base"; fast = work / "run-opt"
        for d in (base, fast):
            shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(tree, d)
        t0 = time.time(); a = execute(built, args, base); t1 = time.time()
        b = execute(opt, args, fast); t2 = time.time()
        assert a == b, (rel, a[:3], b[:3])
        slow += t1 - t0; quick += t2 - t1
        before += static_counts(built); after += static_counts(opt); compared += 1
    print(f"PASS corpus: {compared} programs run before and after SSA with identical status, output and files ({rejected} refused by the compiler); instructions {before} -> {after}; execution {slow:.1f} s -> {quick:.1f} s")


def check_programs(work):
    """Fixed programs that once broke the optimizer: tests/ssa/programs/*.nex."""
    d = work / "fixed"
    d.mkdir()
    names = sorted((ROOT / "tests" / "ssa" / "programs").glob("*.nex"))
    for src in names:
        built = d / (src.stem + ".json")
        r = run([NEX, "build", src, "-o", built], d)
        assert r.returncode == 0, (src.name, r.stderr.decode())
        opt, _ = optimize(work, built)
        a = execute(built, [], d, 30)
        b = execute(opt, [], d, 30)
        assert a[:3] == b[:3], (src.name, a[:3], b[:3])
    print(f"PASS regressions: {len(names)} programs that once hung or broke the optimizer behave identically")


def program(rng, n):
    """A random program: nested control flow over f64 values with a few traps."""
    names = ["a", "b", "c", "d"]
    # mix() mixes an exact integer with a float: it stops the program at run
    # time, where the static types cannot see it because x is untyped.
    lines = ["fn mix(x) { return x + i64(1); }", "fn main() {"]
    lines += [f" let {v} = {rng.randint(-5, 9)};" for v in names]
    lines += [" let out = 0;"] + [f" let k{i} = 0;" for i in range(8)]
    loops = [0]

    def expr(depth):
        r = rng.random()
        if depth > 2 or r < 0.3:
            return rng.choice(names + [str(rng.randint(0, 6))])
        o = rng.choice(["+", "-", "*", "+", "-"])
        e = f"({expr(depth + 1)} {o} {expr(depth + 1)})"
        if r > 0.9:
            e = f"({e} * 1)"
        return e

    def cond(depth):
        r = rng.random()
        c = f"{expr(depth)} {rng.choice(['<', '>', '==', '!=', '<=', '>='])} {expr(depth)}"
        if r < 0.25:
            return f"{c} && {expr(depth)} {rng.choice(['<', '>'])} {rng.randint(0, 5)}"
        if r < 0.5:
            return f"{c} || {expr(depth)} {rng.choice(['<', '>'])} {rng.randint(0, 5)}"
        if r < 0.6:
            return f"!({c})"
        return c

    def block(depth, indent):
        pad = " " * indent
        out = []
        for _ in range(rng.randint(1, 3)):
            r = rng.random()
            if r < 0.35 or depth >= 3:
                v = rng.choice(names)
                out.append(f"{pad}{v} = {expr(0)};")
            elif r < 0.5:
                out.append(f"{pad}out = out + {expr(0)}; print(out);")
            elif r < 0.7:
                out.append(f"{pad}if {cond(0)} {{")
                out += block(depth + 1, indent + 1)
                if rng.random() < 0.5:
                    out.append(f"{pad}}} else {{")
                    out += block(depth + 1, indent + 1)
                out.append(f"{pad}}}")
            elif r < 0.85 and loops[0] < 8:
                k = f"k{loops[0]}"; loops[0] += 1
                out.append(f"{pad}{k} = 0;")
                out.append(f"{pad}while {k} < {rng.randint(1, 4)} {{")
                out += block(depth + 1, indent + 1)
                out.append(f"{pad} {k} = {k} + 1;")
                out.append(f"{pad}}}")
            elif r < 0.95:
                v = rng.choice(names)
                out.append(f"{pad}{v} = {expr(0)} + {expr(0)}; out = out + {v} * {v};")
            else:
                out.append(f"{pad}out = out + mix({expr(0)});")
        return out

    lines += block(0, 1)
    lines += [" print(a); print(b); print(c); print(d); print(out);", "}"]
    return "\n".join(lines) + "\n"


def check_fuzz(work, count):
    rng = random.Random(20261205)
    d = work / "fuzz"
    d.mkdir()
    same = changed = trapped = 0
    for i in range(count):
        src = d / f"p{i}.nex"
        src.write_text(program(rng, i))
        built = d / f"p{i}.json"
        r = run([NEX, "build", src, "-o", built], d)
        if r.returncode != 0:
            continue  # the program uses i64 and num together: the type checker refused it
        opt, _ = optimize(work, built)
        a = execute(built, [], d, 30)
        b = execute(opt, [], d, 30)
        assert a[:3] == b[:3], (src.read_text(), a[:3], b[:3])
        same += 1; trapped += a[0] != 0
        changed += static_counts(opt) != static_counts(built)
    assert same >= count - 2, same
    print(f"PASS fuzz: {same} random programs behave identically before and after SSA, traps included ({changed} of them were rewritten, {trapped} stopped on a trap)")


def check_fixed_point(work, vm):
    d = pathlib.Path(tempfile.mkdtemp(dir=work))
    opt, summary = optimize(work, nv.CORE)
    out = d / "self.json"
    r = run(nv.nexvm_cmd(vm, "self-build", opt, ROOT / "core" / "main.nex", out), d)
    assert r.returncode == 0, r.stderr.decode()
    assert out.read_bytes() == nv.CORE.read_bytes(), "the optimized compiler no longer reproduces core.json"
    print(f"PASS fixed point: the optimized compiler ({summary}) compiles the compiler to the same bytecode, on nexvm")


def main():
    count = int(sys.argv[sys.argv.index("--fuzz") + 1]) if "--fuzz" in sys.argv else 60
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(os.path.realpath(tmp))
        check_round_trip(work)
        check_build(work)
        check_corpus(work)
        check_programs(work)
        check_fuzz(work, count)
        _, vm = nv.build(work)
        check_fixed_point(work, vm)


if __name__ == "__main__":
    main()
