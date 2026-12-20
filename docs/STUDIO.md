# STUDIO

NEX can compose images, text, transitions, effects and sound from code, and join them into a video with `nex movie`. This is **compositing and synthesis**, the kind of look that motion-graphics tools and AI-video tools produce when they are driven by an edit: flowing backgrounds, glow, grain, glitch, kinetic type, cuts and transitions, mixed audio.

It is **not** a generative model. NEX does not turn a prompt into photoreal footage, it does not read video files, and it does not read fonts (text is drawn with the monoline stroke font of the plates). What it gives you is a deterministic, testable pipeline: the same program and the same inputs give the same bytes.

![PLATE 008](../assets/plate-008.png)

*PLATE 008 is drawn by [`art/sketch/plate8.nex`](../art/sketch/plate8.nex) using the same toolkit it describes.*

![PLATE 010](../assets/plate-010.png)

*PLATE 010 is drawn by [`art/sketch/plate10.nex`](../art/sketch/plate10.nex): the effects below, measured while the sheet is drawn. Five of its 47 readings miss their tolerance and are shown as misses.*

![PLATE 011](../assets/plate-011.png)

*PLATE 011 is drawn by [`art/sketch/plate11.nex`](../art/sketch/plate11.nex): the vector kit below, measured while the sheet is drawn. 37 of its 44 readings are as written; the 7 crosses are shown.*

![PLATE 012](../assets/plate-012.png)

*PLATE 012 is drawn by [`art/sketch/plate12.nex`](../art/sketch/plate12.nex): the SPACE 2 kit below, measured while the sheet is drawn. 93 of its 109 readings are as written; the 16 crosses are shown (lookahead goals that a short lookahead does not meet, the analog filter law where the bilinear transform bends it, counts of mirrors too few to read, Eyring and Sabine where a box is not a diffuse room, interpolation too coarse near a third of the rate).*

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
| `img_surface(base, w, h, texture, tw, th, chart)` | Hosted signed three-channel reprojection. Base and chart are flat row-major triples on the output grid. Each chart triple gives texture coordinates in texels (first center at 0.5, 0.5) and coverage in [0, 1]. Outside the closed texture rectangle the base survives. Bilinear taps clamp at edges. Local principal axes select 1, 4 or 16 taps. Maximum side 4000 and 4194304 pixels per grid. See [Lumen](../tools/lumen/README.md). |
| `img_regrain(base, w, h, texture, tw, th, chart, sigma)` | Transfer luminance detail to an RGB base with both images in [0,255]. Uses the layout and footprint of `img_surface`. Exterior chart samples have zero weight and do not affect adjacent footprints. Subtracts a Gaussian mean of the projected difference normalized by visible support. The common RGB correction is clamped to the available headroom. Sigma is in screen pixels, from 0.125 to 32. See [the pier example](../tools/lumen/LATERAL.md). |
| `img_splat(samples, w, h, tw, th, chart)` | Hosted weighted accumulation from a camera grid to a new zeroed texture of `tw × th × 3` values. For a fixed chart this is the transpose of `img_surface` with zero base. Same footprint, dimensions and limits. Contributions add even at the clamped border. A sample of `[v, v*v, 1]` returns weighted first and second moments and mass. Divide the first two channels by mass only where it is positive. See [deposit.nex](../tools/lumen/deposit.nex). |
| `ray_dome(xy, axis, view, depth, index)` | Hosted ray tracing through a transparent spherical cap. Apex at the origin, sphere radius 1, centre at −axis. Each input pair is a point (x,y,0) on a line toward the camera. Returns six values per pair, base coordinates u,v, outward normal x,y,z and incident cosine. Zero record on a miss. See [dome.nex](../tools/lumen/dome.nex). |
| `ray_emit(hits, view, lamps)` | Hosted angular lights for the records of `ray_dome` with the same unit view. Supply 1–32 flat tuples `[x,y,z,inner,outer,r,g,b]`. The axis is unit length. Radii are chord lengths `2*sin(angle/2)` with 0 ≤ inner < outer ≤ 2. Reflect the view around the normal, skip centres below the horizon, taper each disk smoothly and sum RGB. Misses return black. The caller applies material response and visibility. |
| `img_gauss_plane(src,w,h,sigma)` | Hosted signed single-channel Gaussian blur. Separable with a reflected boundary, excluding repeated edge pixels. Up to 1,048,576 input values. Sigma in [0.125,32] pixels. |
| `img_open_plane(src,w,h,rx,ry)` | Hosted grayscale opening for a finite row-major scalar plane of up to 1,048,576 values. Rectangular erosion followed by rectangular dilation. Windows clip to the image. Integer radii 0 through the corresponding dimension, inclusive. Both zero yields the original values. [tear.nex](../tools/lumen/tear.nex) uses the difference from the opening to isolate narrow highlights. |
| `img_log_moments(rgb,w,h,black)` | Hosted RGB triples in [0,255] to triples `[v,v*v,1]` where `v = ln(black + (299*r+587*g+114*b)/1000)`. Black offset in [1,65535]. Use with `img_splat` to register the material. |
| `img_detail_band(moments,w,h,near,far,support,limit)` | Hosted coverage-normalized difference of two Gaussian scales, near < far. Smooth support and local mass yield a confidence weight `a`. Output `[a*v,a*v*v,a]` with signed detail `v` clamped to ±limit. See [band.nex](../tools/lumen/band.nex). |
| `img_raster(w, h, vertices, stride, indices)` | Hosted orthographic triangles at pixel centers. Interleaved x, y, z and 0–15 attributes. Flat zero-based index triples. Each output row of stride−1 gives a one-based triangle ID (0 for uncovered), z and linearly interpolated attributes. Larger z wins. See [bounds and conventions](../tools/axis/README.md#raster). |
| `tensor_pack_f32(data)` | Binary string of little-endian binary32 values. Accepts up to 16,777,216 numeric elements and rejects non-finite conversions. Inverse format for `tensor_widen` with F32. |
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
| `audio_bus(frames, clips, events)` | New stereo mix in event order. Each numeric event is [zero-based clip index, start frame, left gain, right gain]. Tails truncate. See [Soundstage](../tools/soundstage/README.md). |
| `audio_mix(dst, src, offset_frames, gain_left, gain_right)` | Adds a clip into a track. |
| `audio_delay(s, rate, left_ms, right_ms, feedback, damp_hz, mix, tail_ms)` | Stereo feedback delay with a separate time per channel, feedback up to 0.98, one-pole damping in the loop (0 = off). The output is `tail_ms` longer so the echoes ring out. |
| `audio_reverb(s, rate, room, damp, width, mix, tail_ms)` | Freeverb-style algorithmic reverb: eight damped feedback combs in parallel and four allpass stages in series per channel, the right channel offset by 23 samples; delay lengths scale with the rate. `room`, `damp`, `width` and `mix` are 0 to 1. Not a convolution reverb and not a model of any real room. |
| `audio_gate(s, rate, threshold_db, attack_ms, hold_ms, release_ms, range_db, sidechain)` | Downward gate: open while the louder channel was at or above the threshold within the last `hold_ms`; the gain moves toward 1 or toward `range_db` with one-pole attack and release. Pass `array(0)` to detect on the signal itself. |
| `audio_gate2(s, rate, threshold_db, attack_ms, hold_ms, release_ms, range_db, sidechain, lookahead_ms, highpass_hz, lowpass_hz)` | `audio_gate` with three more arguments. The detector reads the sidechain after an optional 12 dB per octave high-pass and low-pass (second order Butterworth, 0 = off, 5 Hz to 0.45 of the rate for the high-pass, 20 Hz to 0.45 of the rate for the low-pass, high-pass below low-pass), and the audio is delayed by `lookahead_ms` (0 to 200) while the detector is not, so the gate opens before the transient reaches the output. The output is `lookahead` frames longer than the input (the audio is delayed; the sidechain is silent after its end); `sp_drop` / `sp_gate_aligned` in `lib/space.nex` take the delay back out. With lookahead 0 and both filters off it is `audio_gate` bit for bit (the old kernel is untouched). |
| `audio_convolve(s, ir, rate, mix, tail_ms)` | Convolution of a stereo signal with a stereo impulse response (channel c with channel c), by uniformly partitioned overlap-add FFT: the response is cut into partitions of P frames (P is the next power of two at or above a quarter of the response, between 64 and 32768), every input block is transformed once and kept in a frequency-domain delay line. The output is `tail_ms` longer than the input (the product is cut there, or padded with zeros) and mixes dry and wet as `(1-mix) dry + mix wet`. The response is not normalised and is taken to be at `rate`. Responses up to 4,000,000 frames; output up to 20,000,000 frames. |
| `audio_modfx(s, rate, base_ms, depth_ms, lfo_hz, spread_deg, feedback, mix, tail_ms)` | A modulated delay: a line of `base_ms + depth_ms sin(2 pi lfo t + phase)` read with cubic Lagrange interpolation, the right channel `spread_deg` degrees ahead of the left, feedback from -0.98 to 0.98. A chorus is a long line with no feedback (`sp_chorus`), a flanger a short one with feedback (`sp_flanger`). The smallest delay must be at least 3 frames (the interpolator reads two frames ahead of the nearest one), `lfo_hz` is at most 20 and `base_ms` at most 100. |

The hosted audio_bus accepts lists of interleaved stereo arrays and placement arrays. The start frame lies in [0, frames] and both gains lie in [−16, 16]. The limits are 8,000,000 output frames, 65,536 events and 256,000,000 mixed stereo frames after truncation. A zero-length placement is allowed. Gains add without limiting. Use a limiter or normalize before export.

**Rooms by images** (`lib/space.nex`, prefix `sp_`; a room is `sp_room(lx, ly, lz, absorption)` or `sp_room6` with one absorption per wall). `sp_image_ir(room, source, microphone, rate, seconds)` is the Allen and Berkley impulse response: the sum over the images of the source in the walls of (product of the pressure reflection coefficients sqrt(1 - absorption)) / (4 pi d), placed at d / 343 s with a Hann-windowed sinc of half width 4 samples. `sp_image_ir_stereo` takes two microphones and gives the interleaved response `audio_convolve` wants. `sp_rt60(h, rate, hi_db, lo_db)` reads the reverberation time from Schroeder's backward integral by a line between two levels; `sp_sabine` and `sp_eyring` are the textbook formulas. Nothing here is a recording or a model of a particular room: the walls are perfect, flat, frequency-independent absorbers, there is no air, and a box has no furniture.

What the checks say about those rooms, honestly. The impulse response is the right sum (it equals an independent mirror-by-mirror construction and a numpy implementation to 1e-12 of its peak; the number of images within R equals the ball's volume over the room's, to 0.2 percent at 120 m). Its reverberation time is **not** what Sabine's and Eyring's formulas say, and it should not be: they assume a diffuse field and a box is not one. Late decay (the line between -25 and -45 dB), in seconds, against the formulas and against the lattice law (the same mirrors averaged over all directions by quadrature, no image counted):

| Room | Sabine | Eyring | lattice | read from the images |
|---|---|---|---|---|
| cube 4 m, absorption 0.3 | 0.358 | 0.301 | 0.342 | 0.390 |
| 4 x 3 x 2.5 m, 0.4 | 0.205 | 0.160 | 0.209 | 0.230 |
| 6 x 5 x 3 m, 0.2 | 0.575 | 0.516 | 0.737 | 0.806 |
| 5 x 4 x 3 m, floor 0.7, ceiling 0.05 | 0.375 | 0.321 | 0.605 | 0.676 |

The images stay within 15 percent of the lattice law in all four rooms and within 15 percent of Sabine in the two small near-cubic ones (1.09 and 1.12 times); in the 6 x 5 x 3 m room they decay 40 percent slower than Sabine says and 56 percent slower than Eyring, and 80 and 111 percent slower in the room with unequal walls. The slow axes of a box (long rays that meet few walls) keep ringing. T20 and T30 (-5 to -25 and -5 to -35 dB) are in PLATE 012 too; they include the sparse early part, where there are too few images for any statistical formula.

The limits of the other three: `audio_gate2` filters the detector only at 12 dB per octave and its lookahead is a delay (it makes the output longer); `audio_convolve` is uniform partitioning, not a low-latency scheme, and on data it has not seen it equals the exact sum to rounding (about 1e-14 of the largest sample), not bit for bit; `audio_modfx` interpolates cubically, which is good below about a tenth of the rate and not beyond it (the error of a sine reaches 0.05 at 0.2 of the rate and 0.2 at 0.3, always under the stated bound). No real recording, room or impulse response was used or measured anywhere; the signals are noise, tones, `audio_voice` notes and the rooms above.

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

- SPACE 2 (`tests/space2.nex`, 68 checks; `tests/space2_check.py`; `tests/space2_mutate.py`; PLATE 012, `tests/plate12_art.py`): the gate equals a numpy and scipy gate (sidechain filters designed by the bilinear transform, the kernel runs RBJ sections) to 5e-15 and, with its new arguments off, `audio_gate` character by character; the convolution equals the exact integer convolution of 16 bit data (error 7e-15, 1.3e-14 on a 200,000 x 100,000 frame product spot-checked at random frames, 1.3e-15 with a response of 4,000,000 frames) and a big-integer sum of 53 bit data (kernel 5.3e-15, numpy's direct float64 sum 5.3e-15, scipy's FFT 8.0e-15), with 270 sizes around every partition boundary; the modulated delay equals its transfer function (3e-13), a numpy line (2e-12) and the bound of cubic interpolation; rooms are checked as above; 53 bad calls are refused, each by the kernel's own message. 108 hand-written mutants of the kernels and of `lib/space.nex` (`tests/space2_mutate.py`) are run against the checks and all 108 are caught; the first pass let six through (the last frame of the detector, two filter ceilings, a longer sidechain, an empty response accepted and an output limit), each led to a stronger check, and the output limit turned out to be unreachable (NEX arrays stop at 8,000,000 frames, the longest tail adds 11,520,000) and is listed with four mutants argued to be equivalent (another partition length, the opposite sign in both transforms, the imaginary part of the inverse, a clamp that cannot bind), which do survive
- Vector graphics have their own page with their own checks ([`docs/VECTOR.md`](VECTOR.md)): references in NEX (`tests/vector.nex`, 220 checks), independent oracles in Python (`tests/vector_check.py`: exact clipping in numpy, matplotlib Agg, resvg at 16x), 68 hand-written mutants of the kernels (`tests/vector_mutate.py`) and PLATE 011 (`tests/plate11_art.py`). 67 of the 68 mutants are caught; the one survivor is argued to be equivalent and is listed as such.

Music has its own page: [`docs/MUSIC.md`](MUSIC.md). What is and is not covered, compared with the tools editors use, is in [`docs/STUDIO_COVERAGE.md`](STUDIO_COVERAGE.md).

## Measured, not claimed

On one Apple M4 Mac, at 1080 x 1920, one call of a kernel took between 0.004 s (scale) and about 0.4 s (Gaussian with sigma 6, erosion with radius 4, median of 20 frames). A whole frame of the demo (`art/studio/reel.nex`: background, glow, text, film look) took about 2.4 s at 540 x 960. These are single measurements on one machine, written down so they can be repeated, not a comparison with any other tool. `audio_convolve` took 0.10 s for 10 s of stereo audio at 48000 Hz through a 2 s response, 0.53 s for 60 s through 0.5 s, 0.26 s for 2 s through a 60 s response and 0.08 s for 5 s at 44100 Hz through a 4 s response (`python3 tests/space2_check.py --bench`: one timing of each, taken inside NEX around the kernel, never repeated).

## What this is not

- Not a generative model, and not photoreal: backgrounds are procedural noise and gradients.
- No video input. Use a numbered image sequence and `image_read`.
- No font files; text is the plates' stroke font in upper case.
- Kernels are Go-host primitives. The native `nexvm` does not have them; their reference implementations are plain NEX and run on both.
- The limiter is not a certified true-peak limiter.
