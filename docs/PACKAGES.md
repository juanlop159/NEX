# Packages

NEX has a package manager written in NEX (`lib/semver.nex`, `lib/pkg.nex`, `tools/nexpkg.nex`). It does four things, and each one is a function of its input only, so the same input gives the same bytes on every machine and every day:

1. **Versions and constraints** — `1.2.3`, `^1.2.3`, `~1.2.3`, `>=1.0.0,<2.0.0`.
2. **Resolution** — pick one version of every package a project needs, or say exactly why that is impossible.
3. **A lockfile** — the chosen versions and the SHA-256 of each package, as canonical text.
4. **Archives** — `NEXPKG1`, a package as one byte string with a fixed order and no timestamps.

![PLATE 005](../assets/plate-005.png)

*PLATE 005 is drawn by [`art/sketch/plate5.nex`](../art/sketch/plate5.nex) from a real run of the resolver, the packer and SHA-256.*

## What this is not (yet)

- **There is no network.** The registry is a JSON file you give it. Fetching archives from a server, publishing, and accounts are not implemented.
- **Packages are not signed.** A lock proves that the bytes are the bytes that were locked, not who made them. Release signing (`docs/RELEASE.md`) covers the NEX executable, not packages.
- **The language does not look packages up by itself.** `use "path"` still takes a relative path inside your tree. Resolving a package into that tree is the job of the tool, and installing archives into place is not done yet.
- Native (no-Go) tooling for packages waits for general memory ownership (`heap` in the roadmap); everything here runs on both VMs.

## Versions

A version is `MAJOR.MINOR.PATCH`: digits only, no leading zeros, at most nine digits each. Anything else (`1.2`, `01.2.3`, `1.2.3-rc1`, `v1.2.3`, a trailing space) is refused. Order is numeric, so `1.10.0` is after `1.2.3`.

| Constraint | Meaning |
|---|---|
| `1.2.3` | exactly 1.2.3 |
| `^1.2.3` | `>=1.2.3 <2.0.0` |
| `^0.2.3` | `>=0.2.3 <0.3.0` |
| `^0.0.3` | exactly 0.0.3 |
| `~1.2.3` | `>=1.2.3 <1.3.0` |
| `>=1.2.0`, `>1.2.0`, `<2.0.0`, `<=1.9.9` | comparisons |
| `>=1.0.0,<2.0.0` | all terms must hold |
| `*` | anything |

## Manifest and registry

`nex.pkg` says what a package is and needs:

```json
{"name": "app", "version": "1.0.0",
 "deps": {"graph": "^1.0.0", "wave": "^1.0.0"},
 "files": ["src/main.nex", "src/shapes.nex"]}
```

A name is lower-case letters, digits, `-` and `_`, starts with a letter, at most 64 bytes. A package cannot depend on itself and cannot list a dependency twice.

`registry.json` lists every version that exists, with its dependencies and the SHA-256 of its archive:

```json
{"packages": {"util": {"1.0.0": {"sha256": "<64 lower-case hex digits>", "deps": {}}}}}
```

The order of the entries in the file never matters: packages, versions and each package's dependencies are sorted when the file is read, so the lock does not depend on it. A registry package cannot depend on itself.

**Inputs must be valid JSON of this shape.** A repeated key at any level is refused (it would otherwise be read as its first value). Malformed JSON, a missing key or a value of the wrong kind (`"version": 1`, `"deps": null`) stops the program with a message such as `json: missing key sha256` rather than returning an `Err`: the library cannot catch it, so a tool that reads untrusted files should treat it as a refusal.

## Resolution

`pkg_resolve(registry, manifest)` decides packages in name order and tries versions from the highest down, backing up when a choice leads to a clash. Because the order is fixed, the answer is a function of the registry and the manifest and nothing else. Failures say what happened:

```
no version of util satisfies ^1.0.0 (required by graph 1.0.0) and ^2.0.0 (required by old 1.0.0); available: 1.0.0, 1.1.0, 1.2.0, 2.0.0
no version of nothere satisfies * (required by app 1.0.0); the registry has no such package
dependency cycle: a -> b -> c -> a
```

A choice that closes a dependency cycle is treated like any other clash: the search goes back and tries an older version, and only when nothing else is left does it report `dependency cycle: a -> b -> a`. Resolution gives up after 20 000 steps rather than run for ever, and says so (`resolution gave up after 20000 steps`) instead of blaming whatever it tried first. It does not support several versions of one package in the same project.

## Lockfile

`nexpkg` mode 0 writes `nex.lock`: one line per package, sorted by name, each with its version, its SHA-256 and the names of its dependencies. There is no date, no path and no user name in it, so locking twice gives the same bytes.

`lock_check` also refuses a lock made for another version of the package or one that contains a dependency cycle, and every file in `nex.pkg` must be a safe path listed once. `lock_check` is deliberately not "resolve again and compare": a lock stays pinned when newer versions are published. It checks that

- every locked package exists in the registry with the same hash and the same dependency names,
- every manifest dependency is locked at a version its constraint accepts, and so is every dependency of every locked package,
- nothing is locked twice, and nothing is locked that nothing needs.

`lock_archives` checks the other half: for each locked package there must be exactly one archive, its SHA-256 must be the locked one, and it must unpack cleanly.

## Archives

`pkg_pack` takes `[path, content]` pairs in any order and writes:

```
NEXPKG1\n
<count>\n
<path>\n<length>\n<bytes>\n      (one block per file, sorted by path)
```

A path is 1 to 200 bytes of letters, digits, `.`, `_`, `-` and `/`, with no empty, `.` or `..` segment and no leading or trailing `/`. Two paths that differ only in case are refused, because they would collide on a case-insensitive disk, and so are a file and a directory of the same name (`a` and `a/b`). Counts and lengths are written in full decimal (a million bytes is `1000000`). `pkg_unpack` is strict: it refuses anything `pkg_pack` would not have written (wrong order, repeated path, a length that lies, a missing terminator, trailing bytes).

## The tool

Arguments to NEX programs are numbers, so the mode is a number. Run it inside the package directory:

```sh
nex run /path/to/nex/tools/nexpkg.nex 0   # lock:  nex.pkg + registry.json -> nex.lock
nex run /path/to/nex/tools/nexpkg.nex 1   # check: does nex.lock still describe them?
nex run /path/to/nex/tools/nexpkg.nex 2   # pack:  files listed in nex.pkg -> package.nexpkg, prints its SHA-256
```

## How it is tested

- `tests/packages.nex` — 107 checks on both VMs (versions, constraints, resolution, backtracking, conflicts, cycles, malformed input, lock tampering, archive round trips and refusals, and a regression for each defect an independent review found). Breaking any one of the caret bound, the highest-first order, the case-collision rule, the lock hash check or the trailing-byte rule makes the suite fail.
- `tests/packages_check.py` — independent of the NEX code: random registries, cyclic ones included, are resolved by `nexpkg` and by an exhaustive search in Python; NEX must succeed exactly when a valid assignment exists and what it returns must be valid. It also parses archives and recomputes their hashes with Python's `hashlib`, packs in several orders, and tampers with locks.
