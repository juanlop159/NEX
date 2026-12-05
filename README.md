<p align="center"><img src="assets/atlas.svg" alt="NEX Atlas 001 — mathematical torus knot" width="100%"></p>

<h1 align="center">NEX Programming Language</h1>
<p align="center"><b>Program beyond limits.</b></p>
<p align="center"><a href="LICENSE">Apache-2.0</a> · Experimental developer preview · Native Preview 0.0.10</p>

NEX is an experimental general-purpose language exploring semantic optimization, scientific computing, creative computation and intelligent systems. Founded by Juan Luis López in 2026, with AI-assisted development. NEX is not a game engine; multimedia is one application of its compiler and libraries.

## Quick start — prebuilt distribution

No Go installation is required for the CI-built preview. See [Releases](https://github.com/juanlop159/nex-lang/releases) for the platform archive, once published. The preview is not Apple-notarized or an official signed auto-update release. Never disable macOS security protections.

For Apple Silicon, download `nex-darwin-arm64.tar.gz` and its matching `.sha256` from the same release, then:

```sh
cd ~/Downloads
shasum -a 256 -c nex-darwin-arm64.tar.gz.sha256
# Continue only when the checksum passes.
mkdir -p ~/Developer/nex-preview
tar -xzf nex-darwin-arm64.tar.gz -C ~/Developer/nex-preview
sh ~/Developer/nex-preview/nex/install.sh
export PATH="$HOME/.local/bin:$PATH"
nex version
nex doctor
```

Developers rebuilding the current bootstrap still need Go 1.23+. Clone this repository, then run `go test ./...`, `sh build.sh` and `sh test.sh`. See [native backend](docs/NATIVE.md) for the restricted ARM64 compiler written in NEX. Linux and macOS workflow results are available in [Actions](https://github.com/juanlop159/nex-lang/actions).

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
| Native ARM64 | Restricted straight-line checked i64 object emitter in NEX |
| Full static types, typed IR, SIMD, Metal | Planned |

The bootstrap and native host VM use Go. NEX can emit ARM64 machine code for a restricted subset; its full compiler/runtime are not yet native and do not provide full memory safety, photorealistic AI, or production-grade cryptography. Run trusted programs only. Benchmarks are workload-specific; no universal speed or quality claims.

## Explore

- [Roadmap](ROADMAP.md)
- [Native backend](docs/NATIVE.md)
- [Numerics](docs/NUMERICS.md)
- [Semantic optimizer](docs/SEMANTIC.md)
- [Signed distribution](docs/RELEASE.md)
- [Conformance tests](tests/)
- [Compiler source](core/)

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE). Contributions are welcome; reproducible tests and clear limitations are expected.
