<p align="center"><img src="assets/atlas.svg" alt="NEX Atlas 001 — a mathematical torus knot generated with NEX" width="100%"></p>

<h1 align="center">NEX Programming Language</h1>
<p align="center"><b>Program beyond limits.</b></p>
<p align="center"><a href="LICENSE">Apache-2.0</a> · Experimental research · <a href="examples/atlas.nex">Generative artwork source</a></p>

NEX is an experimental general-purpose programming language exploring semantic optimization, scientific computing, creative computation and intelligent systems. Founded by Juan Luis López in 2026, with AI-assisted development.

## Atlas 001

The cover is a reproducible mathematical artwork, not a text-to-image rendering. The NEX program computes a deformed (2,3) torus knot and exports the complete vector composition as SVG. It samples 64 longitudinal curves and 120 cross-sections.

- [Vector artwork](assets/atlas.svg)
- [Original NEX program](examples/atlas.nex)
- [Reproduction and provenance](assets/README.md)

Once the AXIOM 0.0.9 compiler is available locally, run:

```sh
nex run examples/atlas.nex
```

This writes `atlas.svg` to the current directory. Open it in a browser.

## Project status

This repository is being initialized. The compiler distribution, full source tree, conformance suite and signed releases are not yet published here. The existing experimental compiler uses a Go host and NEX bytecode; the project does not yet provide a fully native ARM64 backend or Metal acceleration. No claims of general performance superiority are made.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
