# NEX Soundstage · experimental

[Tren, piano](study/film/film.mp4) · [Same frames, plucked lead](study/remix/film.mp4) · [Street, pad](study/jazz/film.mp4) · [Still](study/film/poster.png) · [Offline player](Visor.html) · [Stereo WAV](study/film/resonance.wav)

| Train opening | Portrait at the musical accent | Second location |
| --- | --- | --- |
| ![Train](study/film/frame_020.png) | ![Sol](study/film/poster.png) | ![Street](study/jazz/poster.png) |

A short direction selects a calibrated adult character, location, lead instrument and weather. NEX programs parse the direction, run motion, lighting, shutter and sound cues, mix the score and write the AVI. The Python host bridges those signals to generated SD 1.5 states and a TAESD decoder. The camera uses two depth planes at the station, a relief model at the face and shutter-integrated rain. Motion is programmed. General text-to-video generation, a full head model and arbitrary cast changes remain open problems.

## Try it from a terminal or assistant

Use a trusted source build on an authorized executor with Python 3.10+, NumPy and Pillow. No downloads or external account are needed by these commands. A chat needs access to that runtime. From the repository root choose the hosted binary for your OS. Omit `--render` for plans. Use a fresh output directory for each render.

```sh
sh build.sh
NEX=bin/nex-linux-amd64  # or bin/nex-darwin-arm64
python3 tools/soundstage/film.py 'Sol tren piano lluvia' --nex "$NEX" --expand train.json
python3 tools/soundstage/film.py --job train.json --nex "$NEX" --mode sound --render --out music

# Change just the lead of the published train study. Requires FFmpeg and ffprobe.
python3 tools/soundstage/rescore.py pluck --nex "$NEX" --render --out take
```

Open `take/film.mp4`. The edit needs only the source movie, job and result alongside the code. It checks every H.264 packet, presentation timestamp, decode timestamp and duration before and after replacing the audio. Supply `--source other-film` for another trusted full render from this version. Accepts `piano`, `cuerdas` or `pluck`, and `pad`. The resulting receipt is for the audio change. Retain the original for later edits. No weights, image inference or PNG sequence are needed for sound-only work.

**Prompt for an assistant**

> Use tools/soundstage on an authorized host. Plan "Sol tren piano lluvia". Show me the cost in steps and frames. If weights are unavailable, rescore the bundled sample with "pluck". Return the file and the verification result. Don't paste the expanded job.

Spanish grammar is `Sol (tren|calle) (piano|cuerdas|pad) (lluvia|viento) [izquierda] [corto]`. English accepts `Sol (train|street) (piano|pluck|pad) (rain|wind) [left] [short]`. The left modifier mirrors the travelling light and pan. Short selects eight seconds instead of fourteen. `Sol en tren con piano y lluvia` also works. A single `|` followed by a custom scene prompt replaces the environment prompt and suppresses the railway opening. Keep the calibrated close-up and use an English scene description for this model. The parser refuses unknown controls.

## Generate a new photograph or film

Follow [the model prerequisites](../neural/README.md) and [Creator](../../docs/CREATOR.md). Use verified, licensed assets already in `WEIGHTS` on a prepared host. Choose the appropriate backend, e.g. `metal` on Apple Silicon or `cpu` on a configured Linux worker. The MP4 option requires FFmpeg with H.264 and AAC support. The default movie is an AVI.

```sh
python3 tools/soundstage/film.py --job train.json --nex "$NEX" --backend metal \
  --weights "$WEIGHTS" --render --mode photo --tick 91 --out still

python3 tools/soundstage/film.py --job train.json --nex "$NEX" --backend metal \
  --weights "$WEIGHTS" --assets still/assets --render --mp4 --out film

python3 tools/soundstage/film.py 'Sol train pluck rain' --nex "$NEX" \
  --reuse film --render --mp4 --out alternate

python3 tools/soundstage/film.py --job tools/soundstage/study/jazz/job.json \
  --nex "$NEX" --backend metal --weights "$WEIGHTS" --render --mp4 --out street
```

The still defaults to the maximum of the travelling light. For one photo from existing states, pass `--assets` with the matching actor, pose, scene and optional platform subdirectories. The train plan needs 78 U-Net steps from scratch. Matching assets reduce it to zero. Each fresh frame still uses a neural decoder. The `--reuse` path verifies and copies the complete PNG sequence for AVI and optional MP4. The published samples contain selected PNGs only. Use `rescore.py` on those.

To change the score, edit a copy of the expanded job. Each note stores start frame, MIDI pitch, length in frames, gain, pan and instrument. Use −1 to inherit the lead. A rain change affects the image and invalidates frame reuse. The timebase is 20 fps, 2,400 stereo sample pairs per picture. The score includes music, ambience and accent stems. All renders are 512 × 512 and exclude the repeated endpoint.

## Measurements and limits

- **Input cost.** With the local o200k_base vocabulary, the train direction takes 4 tokens, its [equivalent four fields](study/tokens.json) take 18 and the full minified job takes 1,177. The complete planning command takes 22. The already-bound rescore argument `pluck` takes 1, `cuerdas` takes 3, and `{"voice":"pluck"}` takes 5. A shell command rendering the edit with `cuerdas` takes 23. Context, tool schemas, replies, setup and inference have separate costs. The four paired cases cover this grammar only.
- **Clock.** The light peaks at frame 91 (4.55 s). The first nonzero accent is sample 218,402, two samples after its scheduled start. The rendered ambience balance and the pan trajectory have correlation 0.9877. The master is −17.5 LUFS. Independent AAC decoding can expose 768 trailing padding samples on the 14 s clips. The container streams report 14.0 s.
- **Background.** Same generated inputs, angles and hair motion. At frames 40 and 120, mean absolute 8-bit RGB change from rest in rows 142–262 and columns 77–99 fell from 20.40 and 31.36 to 4.27 and 3.83. This region includes moving hair and possible occlusion. The far left 48 columns in those rows stay fixed. [Original](study/original/frame_120.png) and [pinned](study/pinned/frame_120.png) controls have lighting disabled.
- **Shadow lift.** In the [baseline](study/baseline/frame_000.png) and [bounce](study/fill/frame_000.png) controls, the fixed hair region rose from 0.00360 to 0.00817 in approximate linear luminance. Pixels below 0.002 fell from 17.48% to 14.38% with the same clipped fraction. The source and reflections use the earlier [Nocturne](../neural/NOCTURNE.md) model.
- **Face.** Apple Vision found one face in all 238 train portrait frames and all 160 street frames, and none in the 42 train opening frames. Against the preceding neutral Sol shot, four aligned cheek patches gave a median peak correlation of 0.59–0.86 across eight sampled poses. Six samples of another generated character gave 0.22–0.27. One negative character and a shared actor state limit the finding. The irises can look glassy, skin can be overtextured, and the hair and train are soft. The jazz club in the custom prompt is hard to identify. See [missing train](study/alternates/1/subject.png), [monochrome](study/alternates/2/subject.png) and [alternate seed](study/alternates/3/subject.png).
- **Execution.** The 8 s street film ran cold from text and noise in 100.74 s on M4 Metal, with 58 U-Net steps. The train assets were generated separately, with four opening candidates. The chosen train film took 53.62 s with assets ready. The cached photo took 2.07 s and matches frame 91 byte for byte. Reusing 280 PNGs took 18.07 s. Rescoring the compressed MP4 took 13.09 s. Linux ARM64 in Docker on the same machine used the 280 Mac PNGs, replayed the score and produced matching PCM and AVI in 19.12 s. This leaves a full external Ubuntu render unverified. See the result files for host RSS, individual stage receipts for MLX peaks and [SHA256SUMS](study/SHA256SUMS) for archived bytes. The full AVI, generated model states and models stay outside the repository.

## Reproduce the checks

```sh
go test ./cmd/nex -run TestBus -bench BenchmarkBus -benchmem -cpu 1
go test -tags purego ./cmd/nex -run TestBus
python3 -B tests/soundstage_check.py "$NEX"
python3 -B tests/soundstage_evidence.py "$NEX" --probe
python3 -B tests/soundstage_rescore.py "$NEX" --render
```

Omit `--probe` and `--render` for offline replay without FFmpeg. Add `--tokens` to the first or third Python check with tiktoken and its cached o200k_base vocabulary. Replay uses archived landmark observations. New landmark detection requires a separate compatible Vision host.

## Mixing benchmark

Run in an empty directory on an isolated Linux host with Bash or sh, Rust, Python, standard coreutils and the matching NEX binary. From the repository root, with `NEX` already set, execute

```sh
src="$PWD/tools/soundstage"
host="$PWD/$NEX"
scratch=$(mktemp -d)
cd "$scratch"
rustc --edition=2021 -C opt-level=3 -C target-cpu=native "$src/mix.rs" -o std
rustc --edition=2021 -C opt-level=3 -C target-cpu=native --cfg fused "$src/mix.rs" -o fused
sh "$src/bench.sh" "$host" "$src/mix.nex" "$PWD/std" "$PWD/fused" > bench.log
python3 "$src/bench.py" . > timing.json
```

The task places 128 overlapping copies of a 0.5 s clip on a 14 s stereo bus at 48 kHz with dyadic gains. `cmp` checks signed 16-bit PCM across all four programs. Each timed call allocates and mixes one output. Inputs, compilation, process startup, WAV export and playback are outside the timer. Six groups rotate the first optimized implementation, the sequential version runs last, and the first call in each process is discarded.

| Linux ARM64, one Docker CPU, Rust 1.85.1 | Median ms | Timed iterations |
| --- | ---: | ---: |
| NEX sequential audio_mix | 38.419 | 18 |
| NEX hosted audio_bus with ARM64 NEON | 1.116 | 60 |
| Rust optimized | 1.344 | 60 |
| Rust optimized with explicit mul_add | 1.2445 | 60 |

[Final raw timings](study/bench/final/timing.json) · [Input hashes and PCM](study/bench/final/bench.log) · [Scalar pilot](study/bench/first/timing.json) · [Unrolled pilot](study/bench/unrolled/timing.json)

The earlier scalar and unrolled pilots took 2.039 and 1.606 ms against 1.424 and 1.327 ms for Rust. The final ARM64 specialization took 10.3% less median time than the faster of these two final Rust implementations. This measures one hosted kernel with one workload and machine. It says nothing about general compiler performance, other CPUs, the quality of generated videos or the fastest possible Rust code. A separate Go benchmark on M4 measured 129 versus 1 allocations and 1,387,536,384 versus 10,756,096 allocated bytes per call. Allocation volume is distinct from peak memory.
