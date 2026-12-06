"""Independent checks of the NEX package tool (lib/pkg.nex, tools/nexpkg.nex).

Nothing here shares code with the NEX implementation:
  1. Differential: random registries are resolved by `nexpkg lock` and by a brute-force
     search in Python over every assignment. NEX must succeed exactly when a valid
     assignment exists, and what it returns must be valid.
  2. Reproducibility: the lock and the archive are byte-identical across runs, whatever the
     order of the registry and of the manifest's files.
  3. The archive is parsed and hashed by Python (hashlib), and tampering is refused.
Usage: python3 tests/packages_check.py [cases]
"""
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64")
TOOL = ROOT / "tools" / "nexpkg.nex"
ENV = dict(os.environ, NEX_NO_UPDATE="1")


def nex(workdir, mode):
    return subprocess.run([str(BIN), "run", str(TOOL), str(mode)], cwd=workdir, env=ENV, capture_output=True, text=True, timeout=300)


# ---- an independent reading of the constraint language ------------------------
def ver(s):
    return tuple(int(x) for x in s.split("."))


def holds(con, v):
    for term in con.split(","):
        t = term.strip()
        if t == "*":
            continue
        if t[0] == "^":
            lo = ver(t[1:])
            hi = (lo[0] + 1, 0, 0) if lo[0] else (0, lo[1] + 1, 0) if lo[1] else (0, 0, lo[2] + 1)
            ok = lo <= v < hi
        elif t[0] == "~":
            lo = ver(t[1:])
            ok = lo <= v < (lo[0], lo[1] + 1, 0)
        elif t.startswith(">="):
            ok = v >= ver(t[2:].strip())
        elif t.startswith("<="):
            ok = v <= ver(t[2:].strip())
        elif t[0] == ">":
            ok = v > ver(t[1:].strip())
        elif t[0] == "<":
            ok = v < ver(t[1:].strip())
        else:
            ok = v == ver(t)
        if not ok:
            return False
    return True


def valid(assign, root_deps, registry):
    """assign: name -> version tuple. Valid when closed, satisfied and without extras."""
    reached, todo = set(), [(n, c) for n, c in root_deps.items()]
    while todo:
        n, c = todo.pop()
        if n not in assign or not holds(c, assign[n]):
            return False
        if n in reached:
            continue
        reached.add(n)
        todo.extend(registry[n][assign[n]]["deps"].items())
    if reached != set(assign):
        return False
    state = {}

    def cyclic(n):
        if state.get(n) == 1:
            return True
        if state.get(n) == 2:
            return False
        state[n] = 1
        if any(cyclic(d) for d in registry[n][assign[n]]["deps"]):
            return True
        state[n] = 2
        return False

    return not any(cyclic(n) for n in assign)


def brute(root_deps, registry):
    names = sorted(registry)
    found = []

    def go(i, assign):
        if i == len(names):
            if valid(assign, root_deps, registry):
                found.append(dict(assign))
            return
        go(i + 1, assign)
        for v in registry[names[i]]:
            assign[names[i]] = v
            go(i + 1, assign)
            del assign[names[i]]

    go(0, {})
    return found


def random_case(rng):
    names = ["alpha", "beta", "gamma", "delta", "eps"][: rng.randint(2, 5)]
    registry = {}
    cons = ["*", "^{}", "~{}", ">={}", "<{}", "{}", ">={},<{}"]
    for i, n in enumerate(names):
        registry[n] = {}
        for _ in range(rng.randint(1, 4)):
            v = (rng.randint(0, 2), rng.randint(0, 2), rng.randint(0, 2))
            deps = {}
            for m in names:  # any other name: cycles are possible, and must be backed away from
                if m != n and rng.random() < (0.45 if names.index(m) > i else 0.12):
                    a, b = ".".join(map(str, (rng.randint(0, 2), rng.randint(0, 2), rng.randint(0, 2)))), ".".join(map(str, (rng.randint(0, 2), 0, 0)))
                    deps[m] = rng.choice(cons).format(a, b)
            registry[n][v] = {"deps": deps}
    root = {}
    for n in names:
        if rng.random() < 0.5:
            a = ".".join(str(rng.randint(0, 2)) for _ in range(3))
            root[n] = rng.choice(["*", "^" + a, "~" + a, ">=" + a, a])
    return registry, root


def sha_for(name, v):
    text = v if isinstance(v, str) else ".".join(map(str, v))
    return hashlib.sha256(f"{name} {text}".encode()).hexdigest()


def write_project(workdir, registry, root, shuffle=None, files=("a.nex",)):
    reg = {"packages": {}}
    names = list(registry)
    if shuffle:
        shuffle.shuffle(names)
    for n in names:
        vs = list(registry[n])
        if shuffle:
            shuffle.shuffle(vs)
        reg["packages"][n] = {".".join(map(str, v)): {"sha256": sha_for(n, v), "deps": registry[n][v]["deps"]} for v in vs}
    (workdir / "registry.json").write_text(json.dumps(reg))
    (workdir / "nex.pkg").write_text(json.dumps({"name": "root", "version": "1.0.0", "deps": root, "files": list(files)}))


def differential(cases, seed):
    rng = random.Random(seed)
    ok = fail = 0
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        for i in range(cases):
            registry, root = random_case(rng)
            write_project(w, registry, root)
            r = nex(w, 0)
            truth = brute(root, registry)
            if r.returncode == 0:
                lock = json.loads((w / "nex.lock").read_text())
                got = {p["name"]: ver(p["version"]) for p in lock["packages"]}
                assert valid(got, root, registry), ("NEX returned an invalid assignment", i, root, registry, got)
                assert [p["name"] for p in lock["packages"]] == sorted(got), "lock must be sorted by name"
                for p in lock["packages"]:
                    assert p["sha256"] == sha_for(p["name"], p["version"]) and p["deps"] == list(registry[p["name"]][ver(p["version"])]["deps"]), i
                c = nex(w, 1)
                assert c.returncode == 0, ("a fresh lock must check", i, c.stderr)
                ok += 1
            else:
                assert not truth, ("NEX refused a solvable case", i, r.stderr, root, registry, truth[:1])
                assert "no version of" in r.stderr or "no such package" in r.stderr or "needs" in r.stderr or "dependency cycle" in r.stderr, r.stderr
                fail += 1
            if r.returncode == 0:
                assert truth, ("NEX accepted an unsolvable case", i)
    print(f"PASS differential: {ok} solvable and {fail} unsolvable random registries agree with exhaustive search ({cases} cases)")


def reproducible():
    rng = random.Random(7)
    registry, root = random_case(rng)
    while not brute(root, registry) or not root:
        registry, root = random_case(rng)
    locks = set()
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        for k in range(6):
            write_project(w, registry, root, shuffle=random.Random(k))
            assert nex(w, 0).returncode == 0
            locks.add((w / "nex.lock").read_bytes())
    assert len(locks) == 1, "registry order changed the lock"
    print("PASS reproducible: six registry orderings give one byte-identical lock")


def archive():
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        (w / "lib").mkdir()
        bodies = {"a.nex": b"fn main() { print(1); }\n", "lib/b.nex": b"", "Z.txt": b"line\nNEXPKG1\n7\n"}
        for p, b in bodies.items():
            if p.isascii():
                (w / p).write_bytes(b)
        names = [p for p in bodies if p.isascii()]
        digests = set()
        for order in (names, names[::-1], sorted(names, key=len)):
            write_project(w, {}, {}, files=order)
            r = nex(w, 2)
            assert r.returncode == 0, r.stderr
            data = (w / "package.nexpkg").read_bytes()
            assert r.stdout.strip() == hashlib.sha256(data).hexdigest(), "printed hash must be SHA-256 of the archive"
            digests.add(hashlib.sha256(data).hexdigest())
        assert len(digests) == 1, "file order changed the archive"
        # parse it the way the specification says, with no help from NEX
        lines = data.split(b"\n")
        assert lines[0] == b"NEXPKG1"
        count, at, seen = int(lines[1]), len(b"NEXPKG1\n") + len(lines[1]) + 1, []
        for _ in range(count):
            end = data.index(b"\n", at)
            path = data[at:end].decode()
            at = end + 1
            end = data.index(b"\n", at)
            size = int(data[at:end])
            at = end + 1
            assert data[at:at + size] == bodies[path] and data[at + size:at + size + 1] == b"\n"
            at += size + 1
            seen.append(path)
        assert at == len(data) and seen == sorted(seen) and set(seen) == set(names)
        print(f"PASS archive: {count} files parsed independently, sorted, hash equals hashlib, order-independent")
        # a path that escapes the package is refused before anything is written
        write_project(w, {}, {}, files=("../x",))
        (w.parent / "x").write_text("escape")
        r = nex(w, 2)
        (w.parent / "x").unlink()
        assert r.returncode != 0 and "bad file path" in r.stderr, r.stderr
        print("PASS archive: '../x' refused")


def tampering():
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        registry = {"util": {(1, 0, 0): {"deps": {}}, (1, 1, 0): {"deps": {}}}, "core": {(1, 0, 0): {"deps": {"util": "^1.0.0"}}}}
        write_project(w, registry, {"core": "^1.0.0"})
        assert nex(w, 0).returncode == 0 and nex(w, 1).returncode == 0
        good = (w / "nex.lock").read_text()
        for name, bad in (
            ("changed hash", good.replace(sha_for("util", "1.1.0")[:8], "00000000")),
            ("different version", good.replace('"1.1.0"', '"1.0.0"')),
            ("removed package", "\n".join(l for l in good.splitlines() if '"name":"util"' not in l) + "\n"),
            ("extra package", good.replace("]}\n", ',\n{"name":"ghost","version":"1.0.0","sha256":"' + "0" * 64 + '","deps":[]}\n]}\n')),
        ):
            (w / "nex.lock").write_text(bad)
            r = nex(w, 1)
            assert r.returncode != 0, f"{name} must be refused"
        (w / "nex.lock").write_text(good)
        assert nex(w, 1).returncode == 0
    print("PASS tampering: changed hash, version, removed and extra packages are all refused")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    differential(n, 20261205)
    reproducible()
    archive()
    tampering()
