"""Conformance suite of the NEX static types (docs/TYPES.md).

Every case runs twice: on the Go host and on nexvm, the native NEX VM, both
executing the same NEX-written compiler. The expectation is in the file.

  tests/types/accept/*.nex   must compile and print exactly the lines given
                             in their leading "#> " comments.
  tests/types/reject/*.nex   must be refused before anything runs, with
                             exactly the diagnostic of their "# error: " line.
  tests/types/erasure/N.typed.nex and N.plain.nex
                             annotations removed by hand; both must compile
                             to byte-identical bytecode.

    python3 tests/types_conformance.py
"""
import os
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bootstrap_native as bn  # noqa: E402
import nexvm_native as nv  # noqa: E402

CASES = bn.ROOT / "tests" / "types"


def outcome(cmd, path):
    r = nv.run(cmd + [path], cwd=path.parent, timeout=300)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(os.path.realpath(tmp))
        _, vm = nv.build(work)
        hosts = [("Go host", [bn.NEX, "run"]), ("nexvm", nv.nexvm_cmd(vm, "run", nv.CORE))]

        accept = sorted((CASES / "accept").glob("*.nex"))
        for path in accept:
            want = "".join(line[3:] + "\n" for line in path.read_text().splitlines() if line.startswith("#> "))
            assert want, f"{path.name}: no expected output"
            for name, cmd in hosts:
                assert outcome(cmd, path) == (0, want, ""), (path.name, name, outcome(cmd, path))

        reject = sorted((CASES / "reject").glob("*.nex"))
        seen = set()
        for path in reject:
            first = path.read_text().splitlines()[0]
            assert first.startswith("# error: " + path.name + ":"), f"{path.name}: first line must give the diagnostic"
            want = "nex: " + first[len("# error: "):] + "\n"
            assert want not in seen, f"{path.name}: duplicate diagnostic"
            seen.add(want)
            for name, cmd in hosts:
                assert outcome(cmd, path) == (1, "", want), (path.name, name, outcome(cmd, path))

        twins = sorted((CASES / "erasure").glob("*.typed.nex"))
        for typed in twins:
            plain = typed.with_name(typed.name.replace(".typed.", ".plain."))
            images = []
            for k, path in enumerate((typed, plain)):
                for h, cmd in enumerate(([bn.NEX, "build", path, "-o"], nv.nexvm_cmd(vm, "self-build", nv.CORE, path))):
                    out = work / f"erasure-{k}-{h}.json"
                    r = nv.run(cmd + [out], cwd=path.parent)
                    assert r.returncode == 0, (path.name, r.stderr)
                    images.append(out.read_bytes())
            assert len(set(images)) == 1, f"{typed.name}: annotations changed the bytecode"

        assert len(accept) >= 10 and len(reject) >= 60 and twins
        print(f"PASS static types: {len(accept)} programs accepted with exact output, {len(reject)} rejected with exact diagnostics, "
              f"{len(twins)} annotated program(s) byte-identical to the unannotated twin; Go host and nexvm agree on all")


if __name__ == "__main__":
    main()
