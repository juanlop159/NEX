# STUDIO

NEX can compose images, text, transitions, effects and sound from code, and join them into a video with `nex movie`. This is **compositing and synthesis**, the kind of look that motion-graphics tools and AI-video tools produce when they are driven by an edit: flowing backgrounds, glow, grain, glitch, kinetic type, cuts and transitions, mixed audio.

It is **not** a generative model. NEX does not turn a prompt into photoreal footage, it does not read video files, and it does not read fonts (text is drawn with the monoline stroke font of the plates). What it gives you is a deterministic, testable pipeline: the same program and the same inputs give the same bytes.

![PLATE 008](../assets/plate-008.png)

*PLATE 008 is drawn by [`art/sketch/plate8.nex`](../art/sketch/plate8.nex) using the same toolkit it describes.*

![PLATE 010](../assets/plate-010.png)

*PLATE 010 is drawn by [`art/sketch/plate10.nex`](../art/sketch/plate10.nex): the effects below, measured while the sheet is drawn. Five of its 47 readings miss their tolerance and are shown as misses.*

![PLATE 011](../assets/plate-011.png)

*PLATE 011 is drawn by [`art/sketch/plate11.nex`](../art/sketch/plate11.nex): the vector kit below, measured while the sheet is drawn. 37 of its 44 readings are as written; the 7 crosses are shown.*

## Layers

| Layer | Where | What |
|---|---|---|
| Kernels | `cmd/nex/studio*.go` | Whole-image and whole-clip operations that would take minutes per frame in the interpreter. Host primitives: they exist on the Go host, **not** in `nexvm`. |
| Library | `lib/studio.nex`, `lib/studio_text.nex` | Easing, keyframes, backgrounds, effects, transitions, text. Written in NEX, composed from the kernels. |
| Timeline | `lib/timeline.nex`, `tools/studio_render.nex` | An edit described as JSON, validated, rendered frame by frame. |
| Film | `nex movie` | Joins `frame_%03d.png` and `resonance.wav` into an AVI. |
| Vector | `cmd/nex/studio_vector*.go`, `lib/vector.nex` | Paths, exact-coverage fills, strokes, dashes, gradients, boolean operations, SVG. Its own page: [VECTOR.md](VECTOR.md). |

Images are packed RGB arrays: `w*h*3` numbers, 0 to 255. Colours are packed `0xRRGGBB` numbers. Audio is stereo-interleaved floats in -1..1, the layout `wav` writes. Every function returns a new value and never changes its arguments.

## Kernels

All limits are checked: sizes up to 4000 per side, finite numbers, matching lengths. A bad call stops the program with a message.

**Images**

| Call | Meaning |
|---|---|
| `image_read(path)` | PNG or JPEG to `[w, h, pixels]`. Transparency is composited on black. |
| `image_read_rgba(path)` / `png_rgba(path, w, h, px)` | RGBA, **not** premultiplied: `w*h*4` numbers. |
| `img_alpha_split(rgba, w, h)` / `img_alpha_join(rgb, mask)` | Split into `[rgb, mask]` (the mask is a 3-channel image usable with `img_mix`) and back. |
| `img_scale(img, w, h, nw, nh)` | Bilinear resize. |
| `img_blur(img, w, h, r)` | Three box passes (a Gaussian approximation). |
| `img_gauss(img, w, h, sigma)` | Separable Gaussian, radius `ceil(3 sigma)`. |
| `img_blend(dst, src, mode, opacity)` | 0 normal, 1 add, 2 multiply, 3 screen, 4 overlay, 5 soft light, 6 difference. |
| `img_mix(dst, src, mask)` | Per-pixel, per-channel mask (0 to 255). |
| `img_grade(img, exposure, contrast, saturation, gamma)` | Exposure in stops. |
| `img_threshold(img, t, knee)` | Keeps the bright parts (for glow). |
| `img_noise(w, h, seed, cell, octaves)` | Value noise, deterministic, up to 8 octaves. |
| `img_gradient(w, h, mode, x0, y0, x1, y1, c0, c1)` | 0 linear, 1 radial. |
| `img_displace(img, w, h, map, k)` | Offsets taken from the red and green channels of `map`. |
| `img_affine(img, w, h, nw, nh, a, b, c, d, e, f)` | Destination to source mapping; outside the source is black. |
| `img_chroma(img, w, h, sx, sy)` | Chromatic aberration. |
| `img_morph(img, w, h, r, mode)` | Square erosion (0) or dilation (1). |
| `img_median(list_of_images)` | Per-pixel median of up to 512 images (a clean plate from many frames). |
| `img_motion(img, w, h, dx, dy, samples)` | Directional motion blur. |
| `img_motion_field(img, w, h, fx, fy, k, samples)` | Motion blur whose vector comes from two images. |

**Colour and keying**

| Call | Meaning |
|---|---|
| `img_levels(img, in_black, in_white, gamma, out_black, out_white)` | Levels, 0 to 255. |
| `img_curve(img, table)` | A 256-entry table for all channels, or 768 for R, G, B. |
| `img_cdl(img, sr, sg, sb, or, og, ob, pr, pg, pb, saturation)` | ASC CDL: slope, offset, power, then saturation about Rec.709 luma. |
| `img_hsl(img, hue_shift, sat_mult, light_add, centre, width, feather)` | Hue, saturation, lightness for a range of hues (degrees). |
| `lut_read_cube(path)` / `img_lut(img, size, data)` | 3D LUT in .cube format, trilinear. 1D LUTs and domains other than 0..1 are refused. |
| `img_unsharp(img, w, h, sigma, amount, threshold)` | Unsharp mask. |
| `img_chroma_key(img, w, h, key, tolerance, softness, spill)` | Green or blue screen: returns `[rgb, matte]`, with spill suppression that keeps luma. |

**Audio**

| Call | Meaning |
|---|---|
| `wav_read(path)` | `[rate, samples]`; 16 or 24 bit PCM and 32 bit float; mono is duplicated. |
| `audio_biquad(s, rate, kind, f, q, gain_db)` | 0 low-pass, 1 high-pass, 2 peaking, 3 low shelf, 4 high shelf (RBJ cookbook). |
| `audio_compress(s, rate, threshold_db, ratio, attack_ms, release_ms, makeup_db, sidechain)` | Feed-forward, stereo-linked. Pass `array(0)` to detect on the signal itself. |
| `audio_limit(s, rate, ceiling_db, lookahead_ms)` | See the note below. |
| `audio_lufs(s, rate)` | Integrated loudness, ITU-R BS.1770-4 with both gates. |
| `audio_bands(s, rate, hop, bands)` | Spectrum in log-spaced bands (dB), one frame per hop. |
| `audio_envelope(s, rate, hop)` | RMS level in dB, one value per hop. |
| `audio_onsets(s, rate, hop, strictness)` | Times of the hits (spectral flux, adaptive threshold). |
| `audio_flux(s, rate, hop)` / `audio_chroma(s, rate, hop, a4)` | Onset strength and the 12 pitch classes, for tempo, metre and key (`lib/listen.nex`, see `docs/MUSIC.md`). |
| `audio_voice(kind, freq, dur, amp, rate)` | An instrument note: 0 sine, 1 plucked string, 2 pad, 3 bell, 4 bass, 5 piano. |
| `audio_mix(dst, src, offset_frames, gain_left, gain_right)` | Adds a clip into a track. |
| `audio_delay(s, rate, left_ms, right_ms, feedback, damp_hz, mix, tail_ms)` | Stereo feedback delay with a separate time per channel, feedback up to 0.98, one-pole damping in the loop (0 = off). The output is `tail_ms` longer so the echoes ring out. |
| `audio_reverb(s, rate, room, damp, width, mix, tail_ms)` | Freeverb-style algorithmic reverb: eight damped feedback combs in parallel and four allpass stages in series per channel, the right channel offset by 23 samples; delay lengths scale with the rate. `room`, `damp`, `width` and `mix` are 0 to 1. Not a convolution reverb and not a model of any real room. |
| `audio_gate(s, rate, threshold_db, attack_ms, hold_ms, release_ms, range_db, sidechain)` | Downward gate: open while the louder channel was at or above the threshold within the last `hold_ms`; the gain moves toward 1 or toward `range_db` with one-pole attack and release. Pass `array(0)` to detect on the signal itself. |

The limiter estimates inter-sample peaks with 64-tap windowed-sinc interpolation at 8x, applies a lookahead gain, then measures its own output the same way and limits again (at most three extra passes). On the test material the 16x FFT-oversampled peak stays within 0.5 percent of the ceiling (about 0.04 dB). It is **not** a certified true-peak limiter.

**Vector** (full semantics, limits and verification in [VECTOR.md](VECTOR.md); a path is an array of commands, a matrix is six numbers)

| Call | Meaning |
|---|---|
| `vec_path_parse(text)` / `vec_path_format(path)` | SVG path data to a path and back. |
| `vec_transform(path, m)` / `vec_bounds(path, m)` / `vec_area(path, m)` | Affine map (arcs stay exact), exact bounding box, exact signed area. |
| `vec_flatten(path, m, tol)` / `vec_length(path, tol)` | Polylines within `tol` of the curve (a guarantee), and their length. |
| `vec_fill(img, w, h, path, rule, paint, opacity, mode)` / `vec_mask(w, h, path, rule)` | Exact area coverage under the non-zero (0) or even-odd (1) rule, composited with a solid or gradient paint and a blend mode of `img_blend`, or returned as a mask for `img_mix`. |
| `vec_stroke(path, m, width, join, cap, miter, dashes, dash_offset, tol)` | The outline of a stroke (joins, caps, dashes) as a path to fill non-zero. |
| `vec_bool(a, rule_a, b, rule_b, op, tol)` | Union, intersection, difference, exclusive or of two regions. |
| `vec_svg_read(text)` / `vec_svg_write(scene)` | A stated subset of SVG to a scene and back; what is not supported is refused with a message. |

## Library

`lib/studio.nex`: `st_ease`, `st_track` (keyframes), `st_solid`, `st_field` + `st_crop` + `st_aurora` (a flowing three-colour background), `st_bloom`, `st_vignette`, `st_grain`, `st_grade`, `st_zoom`, `st_rotate`, `st_shake`, `st_glitch`, `st_ripple`, `st_film`, `st_orb`, `st_place`, and the transitions `st_tr_fade`, `st_tr_wipe`, `st_tr_push`, `st_tr_zoom`, `st_tr_flash`, `st_tr_glitch`, `st_tr_ripple`.

`lib/studio_react.nex`: pictures driven by measured sound: `st_hit` (a pulse that decays after each onset), `st_band_level`, `st_cut_points` (cuts chosen from the onsets). `art/studio/react.nex` is a reel whose cuts, pulses and colour come from its own soundtrack.

`lib/studio_legible.nex`: WCAG contrast measured on the pixels behind a text box, and `st_legible`, which adds the lightest scrim that reaches a ratio.

`lib/studio_key.nex`: `st_key` (key, shrink and feather the matte), `st_over`, `st_shadow`.

`lib/studio_text.nex`: `st_text`, `st_text_center`, `st_text_reveal` (letter by letter), `st_text_mask`, `st_text_width`. Upper case only. Outline, shadow and glow are options.

## A timeline

```json
{"w": 270, "h": 480, "fps": 12,
 "look": {"film": 1, "fade_in": 0.3, "fade_out": 0.4},
 "scenes": [
  {"start": 0, "dur": 2.5, "transition": {"kind": "wipe", "dur": 0.5},
   "clips": [
    {"kind": "aurora", "c0": "#0a0e22", "c1": "#126096", "c2": "#ff5c8c", "seed": 31},
    {"kind": "text", "text": "NEX", "cap": 80, "y": 0.62, "reveal": 1, "delay": 0.3}]},
  {"start": 2, "dur": 2.5, "clips": [ ... ]}]}
```

```sh
cd my-edit                    # holds edit.json
nex run /path/to/nex/tools/studio_render.nex -1   # prints the frame count
nex run /path/to/nex/tools/studio_render.nex 0    # all frames: frame_000.png ...
nex movie . 12 54 out.avi     # with resonance.wav next to them
```

Clip kinds: `solid`, `aurora`, `orb`, `image` (cover fit with an animated `zoom`), `text`. A scene that has a `transition` overlaps the next scene by exactly that duration. Everything is validated before a frame is drawn; the refusals are listed in `tests/timeline_check.py`.

`nex movie` needs `resonance.wav` in the directory, with a sample rate that divides evenly by the frame rate (48000 with 24 fps; 44100 does not work with 24 fps).

## How it is tested

- Every kernel has a reference implementation written in NEX (`tests/studio.nex`, `studio2.nex`, `studio3.nex`, `studio_audio.nex`): slower, independent code, compared on small images and short signals to 1e-6 (1e-9 for the filters).
- Breaking any kernel by hand (a changed coefficient, an inverted sign, a shifted window) makes the suites fail; the mutations tried are the ones a reviewer would try first, and the ones that survived at first led to stronger tests.
- The 3D LUT equals ffmpeg's `lut3d` on the test image (`tests/studio_color_check.py`); the spectrum equals numpy's to 1e-13 dB and the onset detector finds the two hits of the demo soundtrack and nothing else (`tests/studio_analysis_check.py`).
- Audio has a second, independent oracle in Python (`tests/studio_audio_check.py`): the loudness agrees with ffmpeg's `ebur128` within 0.1 LU (0.02 in the run recorded here), the filters match the analytic frequency response within 0.05 dB over 29 tone and filter pairs, and the limiter's FFT-oversampled peak is checked against its ceiling.
- Delay and reverb are also checked against their closed-form transfer functions: the kernel's impulse response is Fourier-transformed in Python and compared with the formula (delay line with feedback and damping; Freeverb's combs, allpass stages and stereo mix). The worst difference on the runs recorded here is under 1e-9 (`tests/studio_fx_check.py`). The gate is compared with a numpy reference written in a different formulation. 27 deliberate breakages of these kernels (a changed delay, a shifted tuning, a wrong sign, a dropped channel) all make the checks fail.
- The library (`tests/studio_lib.nex`, `studio_text.nex`, `timeline.nex`) is tested by properties: transitions reach both ends, push moves the right way, fades are linear, identities are identities.
- Tests found real defects while this was written: a transition that moved the wrong way, a limiter that skipped the first milliseconds, a text width that disagreed with how text is drawn.

- Vector graphics have their own page with their own checks ([`docs/VECTOR.md`](VECTOR.md)): references in NEX (`tests/vector.nex`, 220 checks), independent oracles in Python (`tests/vector_check.py`: exact clipping in numpy, matplotlib Agg, resvg at 16x), 68 hand-written mutants of the kernels (`tests/vector_mutate.py`) and PLATE 011 (`tests/plate11_art.py`). 67 of the 68 mutants are caught; the one survivor is argued to be equivalent and is listed as such.

Music has its own page: [`docs/MUSIC.md`](MUSIC.md). What is and is not covered, compared with the tools editors use, is in [`docs/STUDIO_COVERAGE.md`](STUDIO_COVERAGE.md).

## Measured, not claimed

On one Apple M4 Mac, at 1080 x 1920, one call of a kernel took between 0.004 s (scale) and about 0.4 s (Gaussian with sigma 6, erosion with radius 4, median of 20 frames). A whole frame of the demo (`art/studio/reel.nex`: background, glow, text, film look) took about 2.4 s at 540 x 960. These are single measurements on one machine, written down so they can be repeated, not a comparison with any other tool.

## What this is not

- Not a generative model, and not photoreal: backgrounds are procedural noise and gradients.
- No video input. Use a numbered image sequence and `image_read`.
- No font files; text is the plates' stroke font in upper case.
- Kernels are Go-host primitives. The native `nexvm` does not have them; their reference implementations are plain NEX and run on both.
- The limiter is not a certified true-peak limiter.
