<p align="center"><img src="assets/atlas.svg" alt="NEX Atlas 001 — mathematical torus knot" width="100%"></p>

<h1 align="center">NEX Programming Language</h1>
<p align="center"><b>Program beyond limits.</b></p>
<p align="center"><a href="LICENSE">Apache-2.0</a> · Experimental developer preview · AXIOM 0.0.9</p>

NEX is an experimental general-purpose language exploring semantic optimization, scientific computing, creative computation and intelligent systems. Founded by Juan Luis López in 2026, with AI-assisted development. NEX is not a game engine; multimedia is one application of its compiler and libraries.

## Quick start — build from source

Supported development targets: Linux x86-64 and macOS arm64. Install [Go 1.23 or newer](https://go.dev/dl/) to build the current bootstrap. End users of future prebuilt releases will not need Go.

```sh
git clone https://github.com/juanlop159/nex-lang.git
cd nex-lang
go test ./...
sh build.sh
sh test.sh
sh install.sh
export PATH="$HOME/.local/bin:$PATH"
nex version
nex doctor
```

The local source build is recommended on macOS while the cross-compiled package's Gatekeeper/SIGKILL issue remains unverified. Do not disable system protections. Linux validation is in [output/public_validation.txt](output/public_validation.txt). macOS CI and physical M4 verification are required before a signed release.

## Try NEX

```nex
fn main() {
    let x = i64("9007199254740993");
    print(x + i64(1));
}
```

Save as `hello.nex`, then run `nex run hello.nex`. Result: `9007199254740994`.

```sh
nex explain tests/semantic.nex
nex run examples/atlas.nex
```

Atlas writes `atlas.svg` to the current directory. See [artwork source](examples/atlas.nex) and [provenance](assets/README.md). Other [examples](examples/) cover procedural graphics, numerical physics, audio, neural networks, and static HTML.

## Architecture and status

| Component | Status |
|---|---|
| Self-hosting compiler and reference VM | Experimental; bytecode fixed point tested |
| Semantic optimizer | Two guarded sum-of-squares patterns |
| Numerics | Checked runtime i64, legacy f64 |
| Bytecode | Structural verification, not a security sandbox |
| Graphics / Physics / Audio / Intelligence | Research prototypes |
| Signed updater and rollback | Local tests, no public signing identity or release yet |
| Static types, typed IR, native ARM64, SIMD, Metal | Planned |

The bootstrap and native host VM use Go. NEX does not yet compile directly to native machine code or provide full memory safety, photorealistic AI, or production-grade cryptography. Run trusted programs only. Benchmarks are workload-specific; no universal speed or quality claims.

## Explore

- [Roadmap](ROADMAP.md)
- [Numerics](docs/NUMERICS.md)
- [Semantic optimizer](docs/SEMANTIC.md)
- [Signed distribution](docs/RELEASE.md)
- [Conformance tests](tests/)
- [Compiler source](core/)

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE). Contributions are welcome; reproducible tests and clear limitations are expected.
