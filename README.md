<p align="center"><img src="assets/plate-004.png" alt="PLATE 004 — a graphite notebook sheet drawn by a NEX program: three generations of the self-compiling seed compiler, the loop that closes, and the collector regulating itself" width="100%"></p>

<h1 align="center">NEX</h1>
<p align="center"><b>Program beyond limits.</b></p>
<p align="center"><a href="README.es.md">Español</a> · <a href="LICENSE">Apache 2.0</a> · <a href="https://github.com/juanlop159/NEX/releases">FORGE 0.0.11 — development preview</a></p>

[Try the portable Cine beta](tools/acting/CINE.md). Save one direction, audition the score without model weights and pass the same small job to a compatible worker.

[Try the night scene with sound](tools/lumen/MIRADA.md#prueba-sin-descargar-modelos) on this beta branch. With Go 1.23, Python 3.11, NumPy, Pillow, OpenCV and FFmpeg with ffprobe installed, run `sh build.sh --scene` and `./muestra --demo -o pairs`. Open `pairs/ojos.png` and compare both clips in `pairs/70`. This edits a bundled synthetic performance without downloading model weights.

[Direct both sides of the cut](tools/lumen/MIRADA.md#plano-y-contraplano) with `./ojos --demo -o duo` and open `duo/kit/film.mp4`. Review the reverse angle with `./muestra --demo --actor eli -o eli`.

[Preview the profile lighting experiment](tools/lumen/PERFIL.md) with `./muestra --demo --perfil 100 -o turn`. Shape measurements regress on this setting. The standard demo keeps its original lighting.

[Keep cloth opaque when changing backgrounds](tools/acting/CLOTH.md) with `./plano shot -ft -o film`. Experimental repair of interior gaps in a compatible portrait, with a pre-composite color check.

[Compare eye reflections across turns and sets](tools/acting/CORNEA.md). This branch has a measured change in the light calculation and a visual tie in blind inspection.

[Set a station clock and check the night turn](tools/acting/DIAL.md) with `./plano shot -fmr 235956 -o stills`. This beta reuses the performance and sound. A supported dial or explicit anchor is required.

[Check the first blink and both turns](tools/acting/FIBER.md) with `./plano shot -fm -o stills`. Experimental hair compositing in NEX, with eight selected frames per preview.

[Open a finished portrait to 16:9](tools/acting/PANORAMA.md) with `./plano rodaje`. Preview the turn, reuse the same eyes and audio, then export without another diffusion pass. Experimental.

[Keep the actor and change the set](tools/acting/CONTORNO.md) with `./rueda` and `--cine --contorno`. Check visible background detail with `./encuadre rodaje/noche`. Experimental.

[Edit a beat or the score](tools/acting/AJUSTA.md) with `./ajusta rodaje piano -o musica` after a verified shoot. Try the experimental iris correction with `--cine`.

[Shoot a night portrait with music](tools/acting/RUEDA.md) using one command. Preview the plan with `./rueda Luz "left14 doubt front smile pad"` before rendering.

[Direct the eyes, turn and score](tools/acting/README.md) with `./dirige "left14 doubt front smile pad"`. Plan without weights, request several stills together, then finish the movie with the same cache.

[Direct one generated portrait through two night scenes](tools/lumen/FOCO.md). Plan with `./retrato Eli`, reuse the same actor and eyelids with `./nocturno`, and compare eye registration and depth of field against the original frames.

[Compare the same head turn with and without depth correction](tools/lumen/PIVOTE.md). Try `./estreno set --arco --pivote --master -o cine` on a verified set. Chin texture tracks more closely, but the original beard shape won the blind still comparison. Both options are experimental.

[From one line to a finished kit](tools/lumen/ESTRENO.md) with `./estreno`. Check the budget first, then deliver the final performance, four stills, stereo tracks and an optional lossless master. Compare the separate `./iris` camera experiment on the same cast.

[Finish a night performance with `./actuar set -o cine`](tools/lumen/ACTUAR.md) from a complete NEX take. Keep the original gaze or direct a reverse shot with jaw rotation and synchronized sound.

[Direct a night conversation](tools/lumen/PUNTO.md) with `./ojos --muelle --contraplano -o cine`. The cast and sound are bundled. Gaze and jaw motion are experimental.

[Try the pier turn](tools/lumen/LATERAL.md) with `./muestra --muelle --lateral 100 -o vera`. For both actors, run `./ojos --muelle --lateral 100 -o cine` and `./fiel cine` to preserve the revised RGB frames and stereo mix. This beta has a measured regression in the compressed film.

## Development atlas

[![Evidence-linked NEX development register](assets/atlas.png)](ROADMAP.md)

The sheet is drawn by [a NEX program](art/sketch/atlas.nex) that reads the [milestone register](roadmap.json), measures the dependency graph and draws it in pencil. Explore the [technical roadmap](ROADMAP.md) and the [interactive atlas source](docs/index.html). Status is a versioned snapshot of bounded, evidenced gates, not a percentage of language completion. The web dashboard becomes available after GitHub Pages is enabled.

## What is NEX?

NEX is an experimental general-purpose programming language for building software, solving mathematical problems and creating digital experiences.

**Purpose:** reduce the work required to turn a mathematical or computational idea into software, particularly when numbers, graphics, simulation and sound need to work together. NEX explores a single language and library ecosystem with explicit numeric semantics, reproducible computation and guarded compiler optimizations.

For example, a physically modelled instrument can combine material parameters, motion and sound synthesis in one NEX program. Today these are research prototypes, not a replacement for mature graphics or scientific frameworks. The long-term design is a shared timebase and interoperable typed computation across these domains. Self-hosting is an engineering goal, not a reason by itself to switch languages.

NEX does not claim unique ownership of these ideas or superiority to Python, Julia, Rust or C++. Its value must be demonstrated by working programs, measured results and transparent limitations.

Founded by Juan Luis López in 2026. NEX is open source and still under active development.

## Your first program

Save this as `hello.nex`:

<!-- nex-example stdout=Hello, NEX! -->
```nex
fn main() {
    print("Hello, NEX!");
}
```

Run it:

```sh
nex run hello.nex
```

## Read the language in four examples

### Exact integer arithmetic

`i64` makes integer precision explicit. A string literal is used to preserve integers beyond binary64's exact range.

<!-- nex-example stdout=9007199254740994 -->
```nex
fn main() {
    let n = i64("9007199254740993");
    print(n + i64(1));
}
```

Output: `9007199254740994`.

### Functions and control flow

<!-- nex-example stdout=3628800 -->
```nex
fn factorial(n) {
    let result = i64(1);
    while n > i64(1) {
        result = result * n;
        n = n - i64(1);
    }
    return result;
}

fn main() {
    print(factorial(i64(10)));
}
```

Output: `3628800`. These examples run on the current hosted NEX runtime.

### Types that catch mistakes before the program runs

Annotations are optional. Where they are present, the compiler checks structs, generic functions and `pure` contracts, and reports the file and line of a mistake instead of stopping halfway through a run.

<!-- nex-example stdout=11 -->
```nex
struct Vec { x: num, y: num }

pure fn dot(a: Vec, b: Vec) -> num { return a.x*b.x + a.y*b.y; }
pure fn first[T](xs: list[T]) -> T { return xs[0]; }

fn main() {
    let points: list[Vec] = list();
    push(points, Vec(3, 4));
    print(dot(first(points), Vec(x: 1, y: 2)));
}
```

Output: `11`. Writing `first(points).z` instead is refused with `Vec has no field z`. Types can also carry physical units: `fn kinetic(mass: kg, v: m/s) -> J` is checked dimensionally and costs nothing at run time. See the [type system](docs/TYPES.md) and its conformance suite.

### A mathematical image

Save this example inside a directory next to `lib/` in the repository (for example, `examples/fractal.nex`).

<!-- nex-example png=fractal.png:64:48 -->
```nex
use "../lib/graphics.nex";

fn main() {
    let img = mandelbrot(64, 48, 40, -0.65, 0, 3.1);
    png("fractal.png", 64, 48, img);
}
```

Output: a 64 × 48 PNG of the Mandelbrot set. The computation is in the NEX library; PNG encoding currently uses a host primitive.

More runnable projects: [orbital motion](examples/physics.nex), [physical instrument models](examples/instruments.nex), [small neural network](examples/intelligence.nex), [procedural landscape](examples/aurora.nex).

These fenced examples are executed automatically on each CI run. See [documentation tests](tests/readme_examples.py).

## Try the experimental motion branch

[Watch Sol move through three settings](tools/neural/continuity-study/README.md)
or [plan the 24-second sequence on an authorized host](tools/neural/CONTINUITY.md).
The beta uses a generated actor with calibrated eyes and hair guides.

[Watch three generated actors follow the same 16-second direction](tools/neural/attention-study/README.md)
or [export the controls for your own program](tools/neural/ATTENTION.md).
Try `Sienna mira alrededor y sonríe`. Plan and verify the study without
model files. Rendering requires a compatible host and licensed weights.

[Direct a smile in Spanish or English](tools/neural/PERFORM.md) with
`Iris sonríe al final` or `Sienna smiles slightly`. [Compare the paired
movies and rejected samples](tools/neural/gesture-study/README.md).
The grammar covers two calibrated portrait presets. Planning works
without model weights. Rendering needs a compatible worker.

[Run two continuous portrait shots](tools/neural/PARALLAX.md) with a
moving foreground and optional timed blinks. [Watch both takes and inspect
the controls](tools/neural/parallax-study/README.md). These programs use
manual scene calibration and separately supplied model files.

[Render a lighthouse, hummingbird or astronaut](tools/neural/LAYERS.md)
with a short JSON request. The [comparison and original PNGs](tools/neural/temporal-study/README.md)
include missed prompts, doubling artifacts, timings and an offline test
that hides real generated frames before attempting reconstruction.

An assistant with a compatible runtime can [expand a short request and
render a shot](tools/neural/MOTION.md) from text and a seed. Start with
[the finger example](examples/brief/bend.json) or inspect the [frames,
failed experiments and measured limits](tools/neural/rig-study/README.md).
This source-only experiment uses optional Python workers and separately
licensed model weights. The short clips still have visible artifacts.

## NEX Lab

The current source includes an interactive environment: `nex repl`. Try expressions, keep variables and functions between cells, and inspect real compiler bytecode with `:inspect`. Start with `:learn`. See the [lab guide](docs/LAB.md). This feature requires a build containing the lab; the older downloadable preview does not include it.

## What can you do today?

| Capability | Example |
|---|---|
| Mathematics | Work with exact 64-bit integers and optimize selected mathematical loops. |
| Graphics | Generate images and mathematical artwork from code. |
| Physics | Simulate motion, gravity and optical effects. |
| Audio | Explore sound synthesis and physical instrument models. |
| Machine learning | Experiment with small neural networks. |
| Native code | Compile a limited set of programs to ARM64 machine instructions. |
| Packages | Resolve versions, lock content hashes and pack reproducible archives from a local registry ([packages](docs/PACKAGES.md)). |
| Studio | Compose images, colour, keying, text, transitions and sound by code, and render an edit described as data ([studio](docs/STUDIO.md), [coverage](docs/STUDIO_COVERAGE.md)). Not a generative model; no video input. |
| Music | Notes, keys, meters, dynamics and tempo as data; a bar that does not add up is refused ([music](docs/MUSIC.md)). |
| Listening | Tempo, metre, key and swing measured from sound, each with its strength; accuracy surveyed on pieces NEX did not make, misses published ([music](docs/MUSIC.md#listening-liblistennex)). |
| Space | Delay, reverb and gate for audio; delay and reverb are checked against their closed-form transfer functions ([studio](docs/STUDIO.md)). An algorithmic reverb, not a model of a real room. |
| Vector | Paths, exact-coverage anti-aliased fills, strokes with joins, caps and dashes, gradients, boolean operations and a stated subset of SVG, in the host and in `lib/vector.nex`; each claim has a test that can fail, and what SVG does not support is refused with a message ([vector](docs/VECTOR.md)). Not a replacement for a drawing application; no benchmark against other renderers. |
| Space 2 | A gate with lookahead and a filtered key, convolution with an impulse response by partitioned FFT (equal to the exact sum to rounding), chorus and flanger, and rooms built from their mirror images with the differences from Sabine and Eyring measured and shown ([studio](docs/STUDIO.md)). Perfect boxes, no air, no frequency dependence, no recorded room. |
| Safer code | Types, units of measure and exhaustive `match` are checked before the program runs ([types](docs/TYPES.md)). |

For experimental code-assisted media workflows, see [NEX Creator](docs/CREATOR.md). These source-branch entrypoints are not necessarily in the downloadable release.

Explore the [examples](examples/) for working research prototypes. NEX does not yet replace mature numerical, graphics or machine-learning frameworks.

## Get started

Download the archive for your platform and its matching checksum from the [0.0.11 preview release](https://github.com/juanlop159/NEX/releases/tag/v0.0.11-preview.1). Prebuilt packages are available for Apple Silicon and Linux x86-64. You do not need Go to install or run them.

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

The sheet at the top of this page, **PLATE 004**, is drawn in graphite by [a NEX program](art/sketch/sketch.nex): Fig. 1 draws every byte of three generations of the seed compiler (the centre is their difference, zero); Fig. 2 shows the loop in which the compiler, the VM and the compiler bytecode rebuild one another; Fig. 3 plots a real run of the garbage collector regulating itself. Every number is measured from the real files when the sheet is rendered, and the program uses no image or font files. See the [plate notes](assets/README.md) for how to reproduce it.

The previous plate, **FORGE 002** ([image](assets/forge-graphite.svg)), maps the recursive calls of Fibonacci across eight radial trees: 2,296 call nodes and 2,288 edges. The graphite-style drafting plate, including its paper grain, hatching and call-depth chart, is generated by a NEX program. See also [ATLAS 001](assets/atlas.svg), the previous artwork.

```sh
nex run examples/forge.nex
```

From the repository root, the program writes `forge.svg`. See the [source](examples/forge.nex) and [artwork notes](assets/README.md).

Each new release should have reproducible artwork created with NEX. Every technical annotation must correspond to a real calculation, geometry, or verified result. See the [artwork standard](docs/ARTWORK.md).

## How far along is NEX?

NEX can already compile its own compiler to bytecode, a portable set of instructions. It can also generate ARM64 machine code for a restricted subset. Native arithmetic, control flow, function calls and recursion have been tested on Apple Silicon.

There is still important work ahead: full native self-compilation, memory management, optional and sum types, typed native code, GPU acceleration and signed automatic updates. Static types for structs, generics and pure functions are checked today ([type system](docs/TYPES.md)). The current compiler still relies on a Go-based bootstrap runtime. The main branch can already emit complete ARM64 executables, including local ad-hoc Mach-O signatures, without a static linker. The downloadable preview may lag behind the tested source. Run trusted programs only.

We publish tests and limitations rather than claiming that NEX is faster than every other language.

## Native executable experiments

The tested source includes direct ARM64 Mach-O and ELF output, embedded local ad-hoc signatures and bounded integer lists. See [native executables](docs/NATIVE_IMAGE.md) and [native lists](docs/NATIVE_LIST.md). The ANVIL study is generated from real executable bytes; see [reproduction](docs/ANVIL_ART.md).

## Developer setup

Rebuilding the current bootstrap requires Go 1.23+.

```sh
go test ./...
sh build.sh
sh test.sh
```

- [Roadmap](ROADMAP.md)
- [Native ARM64 backend](docs/NATIVE.md) and [control flow](docs/NATIVE_FLOW.md) and [native functions](docs/NATIVE_CALLS.md)
- [Numbers and precision](docs/NUMERICS.md)
- [Semantic optimization](docs/SEMANTIC.md)
- [Release and update security](docs/RELEASE.md)
- [Compiler source](core/) · [Tests](tests/) · [Build results](https://github.com/juanlop159/NEX/actions)

## Contribute

Try NEX, report unexpected behavior with a reproducible example, or propose a change. See [contribution guidelines](CONTRIBUTING.md) and the [compiler architecture and review checklist](docs/COMPILER_REVIEW.md). Development is AI-assisted; passing CI and AI review are not equivalent to independent human approval. External review is welcome.

NEX is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE).
