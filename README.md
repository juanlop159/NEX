<p align="center"><img src="assets/atlas.svg" alt="NEX Atlas 001 — mathematical artwork created with NEX" width="100%"></p>

<h1 align="center">NEX</h1>
<p align="center"><b>Program beyond limits.</b></p>
<p align="center"><a href="README.es.md">Español</a> · <a href="LICENSE">Apache 2.0</a> · <a href="https://github.com/juanlop159/nex-lang/releases">Developer preview 0.0.10</a></p>

## What is NEX?

NEX is an experimental general-purpose programming language for building software, solving mathematical problems and creating digital experiences.

The idea is simple: write what you want to compute, and let the language find more efficient ways to do it when it can preserve the result.

Founded by Juan Luis López in 2026. NEX is open source and still under active development.

## Your first program

Save this as `hello.nex`:

```nex
fn main() {
    print("Hello, NEX!");
}
```

Run it:

```sh
nex run hello.nex
```

## What can you do today?

| Capability | Example |
|---|---|
| Mathematics | Work with exact 64-bit integers and optimize selected mathematical loops. |
| Graphics | Generate images and mathematical artwork from code. |
| Physics | Simulate motion, gravity and optical effects. |
| Audio | Explore sound synthesis and physical instrument models. |
| Machine learning | Experiment with small neural networks. |
| Native code | Compile a limited set of programs to ARM64 machine instructions. |

Explore the [examples](examples/) for working research prototypes. NEX does not yet replace mature numerical, graphics or machine-learning frameworks.

## Get started

Download the archive for your platform and its matching checksum from the [0.0.10 preview release](https://github.com/juanlop159/nex-lang/releases/tag/v0.0.10-preview.1). Prebuilt packages are available for Apple Silicon and Linux x86-64. You do not need Go to install or run them.

### Apple Silicon

After downloading both files:

```sh
cd ~/Downloads
shasum -a 256 -c nex-darwin-arm64.tar.gz.sha256 &&
mkdir -p ~/Developer/nex-preview &&
tar -xzf nex-darwin-arm64.tar.gz -C ~/Developer/nex-preview &&
sh ~/Developer/nex-preview/nex/install.sh
```

Continue only if the checksum and installation succeed.

```sh
export PATH="$HOME/.local/bin:$PATH"
nex version
nex doctor
```

This preview is not notarized by Apple or signed for automatic updates. Keep your system security protections enabled. For source builds, see [developer setup](#developer-setup).

## Art made with NEX

The artwork at the top of this page, **ATLAS 001**, was generated mathematically from a NEX program. Its 184 curves and 23,224 sampled points form a deformed torus knot.

```sh
nex run "$(nex home)/examples/atlas.nex"
```

The program writes `atlas.svg`. See the [source](examples/atlas.nex) and [artwork notes](assets/README.md).

Our goal is to give each new release its own reproducible artwork, created with NEX itself, showcasing the capabilities of that version.

## How far along is NEX?

NEX can already compile its own compiler to bytecode, a portable set of instructions. It can also generate ARM64 machine code for a restricted subset. Native arithmetic and control flow have been tested on Apple Silicon.

There is still important work ahead: full native self-compilation, memory management, a complete static type system, GPU acceleration and signed automatic updates. The current compiler still relies on a Go-based bootstrap runtime, and native objects require an external linker. Run trusted programs only.

We publish tests and limitations rather than claiming that NEX is faster than every other language.

## Developer setup

Rebuilding the current bootstrap requires Go 1.23+.

```sh
go test ./...
sh build.sh
sh test.sh
```

- [Roadmap](ROADMAP.md)
- [Native ARM64 backend](docs/NATIVE.md) and [control flow](docs/NATIVE_FLOW.md)
- [Numbers and precision](docs/NUMERICS.md)
- [Semantic optimization](docs/SEMANTIC.md)
- [Release and update security](docs/RELEASE.md)
- [Compiler source](core/) · [Tests](tests/) · [Build results](https://github.com/juanlop159/nex-lang/actions)

## Contribute

Try NEX, report unexpected behavior with a reproducible example, or propose a change. New capabilities should include tests and clear documentation.

NEX is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE).
