# STUDIO coverage

What a professional video and image editor does, and where NEX stands on each piece. This is a register, not a claim of parity: every row says **verified** only where there is a test in the repository, and **planned** where there is none. Nothing here says NEX is better than Premiere, CapCut, After Effects or Photoshop; it says what exists, how it is checked, and what is next.

The point of putting these tools inside a language is different from copying an application: an edit is a program, so it is reproducible byte for byte, parametric, testable, versionable, and an AI that writes NEX can build it, run it, measure the result and correct it in a loop.

Status: **verified** (code and tests exist and pass) · **partial** (works, with a stated limit) · **planned** (nothing yet).

## Picture: layers, masks, transforms

| Capability | Reference tool | NEX | Status | Evidence |
|---|---|---|---|---|
| Blend modes (7) | Photoshop, Premiere | `img_blend` | verified | `tests/studio.nex` |
| Per-pixel layer masks | Photoshop | `img_mix` | verified | `tests/studio2.nex` |
| Alpha channel read/write, split/join | Photoshop | `image_read_rgba`, `png_rgba`, `img_alpha_*` | verified | `tests/studio3.nex` |
| Affine transform (move, scale, rotate) | Premiere Motion | `img_affine` | verified | `tests/studio2.nex` |
| Resize | all | `img_scale` (bilinear) | partial (no bicubic or Lanczos resize yet) | `tests/studio.nex` |
| Erode, dilate, matte clean-up | After Effects | `img_morph` | verified | `tests/studio3.nex` |
| Clean plate from many frames | Photoshop stack median | `img_median` | verified | `tests/studio3.nex` |
| Displacement, ripple, glitch | After Effects | `img_displace`, `st_ripple`, `st_glitch` | verified | `tests/studio2.nex`, `studio_lib.nex` |
| Vector shapes, paths, rounded rectangles | Illustrator, AE shape layers | `lib/vector.nex` over `vec_*` (see the Vector table below) | verified | `tests/vector.nex`, `vector_check.py` |
| Chroma key, spill suppression, matte shrink and feather, composite, shadow | Premiere Ultra Key, Keylight | `img_chroma_key`, `st_key`, `st_over`, `st_shadow` | verified on synthetic green-screen frames (not yet on real camera footage) | `tests/studio_key.nex`, `studio_key_lib.nex` |
| Image tracking, stabilisation | AE, Premiere | none | planned | |
| Perspective and 3D camera, parallax | After Effects | none | planned | |
| Liquify, mesh warp | Photoshop | `img_displace` covers map-driven warps only | partial | |

## Vector

What a vector tool does, and where NEX stands. The reference tools are named for orientation only: **no claim of parity or superiority is made**, and no benchmark against any of them has been run. Full semantics and limits are in [VECTOR.md](VECTOR.md).

| Capability | Reference tool | NEX | Status | Evidence |
|---|---|---|---|---|
| Paths: lines, quadratic and cubic Beziers, SVG arcs, close; SVG path data in and out | Illustrator, Inkscape | `vec_path_parse`, `vec_path_format`, `vx_p*`, `vx_rect`, `vx_circle`, `vx_poly`, `vx_star` | verified | `tests/vector.nex`, `vector_check.py` |
| Affine transforms (arcs stay exact ellipses), exact bounds and area | Illustrator, Inkscape | `vec_transform`, `vec_bounds`, `vec_area`, `vx_mul`, `vx_inv` | verified | `tests/vector.nex`, `vector_check.py` |
| Flattening with a tolerance that is a guarantee | Cairo, Skia | `vec_flatten` | verified (worst deviation measured at 0.75 (cubics), 0.996 (arcs) of the tolerance) | `tests/vector.nex`, `vector_check.py` |
| Anti-aliased fill by exact area coverage, non-zero and even-odd | Cairo, Skia, AGG | `vec_fill`, `vec_mask` | verified (exact for the polygon a curve is cut into; coverage compositing is not area compositing where two edges meet in one pixel) | `tests/vector.nex`, `vector_check.py` |
| Strokes: width, miter (with limit), round, bevel, butt, round, square | Cairo, Skia, Illustrator | `vec_stroke` | verified against closed forms; resvg at 16x within 0.2 percent of area; near-cusp joins and dash phase along curves differ from resvg (see VECTOR.md) | `tests/vector.nex`, `vector_check.py`, `plate11_art.py` |
| Dashes with offset, odd arrays, zero-length dots, closed paths | Illustrator, Inkscape | `vec_stroke` | verified against an independent walker | `tests/vector_check.py` |
| Linear and radial gradients with focus, pad, reflect and repeat; stop alpha | Illustrator, Inkscape | `vx_linear`, `vx_radial`, `vec_fill` | verified (equals the formula to 1e-13; resvg at 1x within 1.6 levels, 8 bit rounding) | `tests/vector.nex`, `vector_check.py` |
| Opacity, blend modes, group opacity, clipping by shape mask | Illustrator, Inkscape | `vec_fill` mode, `vx_scene_render`, `vx_clip` | verified | `tests/vector.nex`, `vector_check.py` |
| SVG export and a stated subset of SVG import (what is not supported is refused with a message) | Inkscape | `vec_svg_write`, `vec_svg_read` | verified on the subset (55 refusals tested); no `use`, `text`, `clipPath`, `mask`, `filter`, `pattern`, `marker`, CSS | `tests/vector_check.py` |
| Boolean operations (union, intersection, difference, exclusive or) | Illustrator Pathfinder, Inkscape | `vec_bool`, `vx_union`, `vx_intersect`, `vx_subtract`, `vx_xor` | verified (exact grid arithmetic; curves are flattened, not kept) | `tests/vector.nex`, `vector_check.py` |
| Offset of a closed region | Illustrator, Inkscape | `vx_offset` | partial (round corners only; checked against Steiner's formula) | `tests/vector.nex`, `vector_check.py` |
| Real fonts, text on a path, text outlines | Illustrator, Inkscape | none (the plates letter with a monoline stroke font drawn as paths) | planned | |
| Pattern fills, mesh and conic gradients, markers, filters, colour management, PDF export | Illustrator, Inkscape | none | planned | |

## Picture: colour and light

| Capability | Reference tool | NEX | Status | Evidence |
|---|---|---|---|---|
| Exposure, contrast, saturation, gamma | Lumetri | `img_grade` | verified | `tests/studio.nex` |
| Gaussian blur | all | `img_gauss` | verified | `tests/studio3.nex` |
| Fast blur (three box passes) | all | `img_blur` | verified | `tests/studio.nex` |
| Directional and field motion blur | AE, Premiere | `img_motion`, `img_motion_field` | verified | `tests/studio3.nex` |
| Bloom, glow, film look, vignette, grain | AE, Lumetri | `st_bloom`, `st_film`, `st_vignette`, `st_grain` | verified | `tests/studio_lib.nex` |
| Chromatic aberration | AE | `img_chroma` | verified | `tests/studio2.nex` |
| Procedural noise, gradients, flowing backgrounds | AE, Photoshop | `img_noise`, `img_gradient`, `st_aurora` | verified | `tests/studio2.nex`, `studio_lib.nex` |
| Levels | Photoshop, Lumetri | `img_levels` | verified | `tests/studio_color.nex` |
| Curves (256 or per-channel tables) | Photoshop, Lumetri | `img_curve` | verified (tables only; no spline editor yet) | `tests/studio_color.nex` |
| ASC CDL: slope, offset, power, saturation | DaVinci, Lumetri | `img_cdl` | verified | `tests/studio_color.nex` |
| Hue/saturation/lightness by hue range | Photoshop, Lumetri | `img_hsl` | verified | `tests/studio_color.nex` |
| 3D LUT (.cube) | Lumetri, DaVinci | `lut_read_cube`, `img_lut` | verified (equals ffmpeg `lut3d` trilinear on the test image; 1D LUTs and non-0..1 domains refused) | `tests/studio_color_check.py` |
| Unsharp mask with threshold | Photoshop | `img_unsharp` | verified | `tests/studio_color.nex` |
| Denoise | Photoshop, Neat | none | planned | |
| Lens flare, light rays, anamorphic streaks | AE, Knoll | composable from existing calls, no dedicated tool | partial | |
| Particles | AE, Trapcode | none | planned | |
| Contrast measured behind text, automatic scrim | none of them | `st_scrim_amount`, `st_legible` | verified | `tests/studio_legible.nex` |

## Text

| Capability | Reference tool | NEX | Status | Evidence |
|---|---|---|---|---|
| Titles with outline, shadow, glow | Premiere, CapCut | `st_text` | partial (upper case, monoline stroke font only) | `tests/studio_text.nex` |
| Letter-by-letter reveal | AE text animators, CapCut | `st_text_reveal` | verified | `tests/studio_text.nex` |
| Real fonts (TTF/OTF), kerning, lower case | all | none | planned | |
| Word-by-word subtitles from timed words | CapCut | by hand with `st_text_reveal` | partial | |
| Text on a path | AE, Illustrator | none | planned | |

## Editing: time, tracks, transitions

| Capability | Reference tool | NEX | Status | Evidence |
|---|---|---|---|---|
| Timeline as data: scenes, clips, layers, fades | Premiere | `lib/timeline.nex` (JSON) | verified | `tests/timeline.nex`, `timeline_check.py` |
| Seven transitions | Premiere, CapCut | `st_tr_*` | verified | `tests/studio_lib.nex` |
| Keyframes with easing | AE, Premiere | `st_track`, `st_ease` (library); not yet per clip property in the timeline file | partial | `tests/studio_lib.nex` |
| Speed ramps, reverse, freeze frame | Premiere, CapCut | none | planned | |
| Adjustment layers, nested sequences | Premiere, AE | none | planned | |
| Still image clips with animated zoom | all | `image` clip | verified | `tests/timeline.nex` |
| Video input (decode a video file) | all | **none**: numbered image sequences only | planned | |
| Video output | all | `nex movie` (MJPEG + PCM in AVI) | partial (no H.264/AAC from NEX itself) | `test.sh` |
| Cuts that land on the music | CapCut beat sync (manual) | `audio_onsets` + `st_cut_points` | verified | `tests/studio_analysis.nex`, `studio_analysis_check.py` |

## Sound

| Capability | Reference tool | NEX | Status | Evidence |
|---|---|---|---|---|
| WAV read/write | all | `wav_read`, `wav` | verified | `tests/studio_audio.nex` |
| EQ: low/high-pass, bell, shelves | Audition, Premiere | `audio_biquad` | verified | `tests/studio_audio_check.py` |
| Compressor with sidechain (ducking) | Audition | `audio_compress` | verified | `tests/studio_audio.nex` |
| Limiter | Audition | `audio_limit` | partial (inter-sample peak within about 0.04 dB on the test material, not a certified true-peak limiter) | `tests/studio_audio_check.py` |
| Loudness, BS.1770 integrated | Audition, Premiere | `audio_lufs` | verified (agrees with ffmpeg to 0.02 LU) | `tests/studio_audio_check.py` |
| Spectrum, envelope, onsets | Audition | `audio_bands`, `audio_envelope`, `audio_onsets` | verified (spectrum equals numpy to 1e-13 dB) | `tests/studio_analysis_check.py` |
| Synthesis: pads, kicks, snares, hats, noise | DAWs | built from the language (see `art/studio/react.nex`) | partial | `art/studio/*.nex` |
| Instrument voices in tune (string, piano, bell, pad, bass) | DAWs, samplers | `audio_voice` | verified (pitch by independent FFT; simple models, not samples) | `tests/studio_voice_check.py` |
| Sheet music: meters, keys, note values, ties, dynamics, tempo ramps | Sibelius, MuseScore, DAW piano roll | `lib/music.nex`, `lib/score.nex`, `lib/score_render.nex` | verified (no repeats, ornaments, MusicXML or MIDI files yet) | `tests/music.nex`, `score.nex`, `score_check.py` |
| Tempo, meter and key estimated from a recording | DAWs, Melodyne | none | planned | |
| Delay (feedback, damping, stereo times) | Audition | `audio_delay` | verified (equals its closed-form transfer function) | `tests/studio_fx_check.py` |
| Reverb | Audition | `audio_reverb` | partial (algorithmic, Freeverb family; equals its transfer function, no convolution or room modelling) | `tests/studio_fx_check.py` |
| Gate | Audition | `audio_gate` | verified against a numpy reference | `tests/studio_fx_check.py` |
| Gate with look-ahead and a high-pass and low-pass in the sidechain | Audition, ProQ | `audio_gate2` | verified against numpy and scipy (12 dB per octave filters only; look-ahead is a delay that lengthens the output) | `tests/space2.nex`, `space2_check.py` |
| Convolution reverb with an impulse response | Audition, Space Designer | `audio_convolve` | verified against the exact integer sum (partitioned FFT; no low-latency scheme; no recorded response is supplied or measured) | `tests/space2.nex`, `space2_check.py` |
| Impulse response of a rectangular room | room-acoustics software | `lib/space.nex` (images) | partial (perfect, frequency-independent walls, no air; equals an independent mirror construction; its decay follows the lattice law and differs from Sabine and Eyring by up to 111 percent, shown) | `tests/space2.nex`, `space2_check.py`, `plate12_art.py` |
| Chorus, flanger | Audition | `audio_modfx`, `sp_chorus`, `sp_flanger` | verified against its transfer function, a numpy line and the interpolation bound (cubic: good below about a tenth of the rate) | `tests/space2.nex`, `space2_check.py` |
| Noise reduction, de-esser | Audition | none | planned | |
| Tempo, metre, key and swing of a piece | DJ and DAW analysers | `lib/listen.nex` | partial (synthetic pieces only: 240 of 240 keys, 221 of 240 tempos, the rest fast pieces read at half tempo; no real recordings measured) | `tests/listen.nex`, `listen_check.py` |
| Pitch and time stretch | Audition | none | planned | |
| Speech to subtitles | CapCut | none (no speech recognition) | planned | |

## What only a language can add

| Capability | NEX | Status | Evidence |
|---|---|---|---|
| The same program gives the same bytes | deterministic kernels, seeded noise | verified | `tests/film_check.py`, `timeline_check.py` |
| Picture driven by measured sound | `lib/studio_react.nex` | verified | `tests/studio_react.nex`, `art/studio/react.nex` |
| Legibility guaranteed by measurement | `lib/studio_legible.nex` | verified | `tests/studio_legible.nex` |
| Every kernel checked against an independent implementation | NEX references, numpy, ffmpeg | verified | the tests above |
| Brand identity as data applied across many pieces | none yet | planned | |
| Physically based light and sound with units | the physics, optics and acoustics libraries exist; not yet joined to STUDIO | planned | `lib/optics.nex`, `lib/acoustics.nex` |

## Order of work

1. Colour: done for levels, curves, CDL, selective hue, LUT and sharpen; next a spline curve editor, colour wheels over CDL, denoise.
2. Cut-outs: chroma key done on synthetic frames; vector shapes, strokes, gradients, SVG and booleans done ([VECTOR.md](VECTOR.md)); next real footage trials with the reels session.
3. Timeline: per-clip keyframed properties, speed ramps, adjustment layers.
4. Type: TrueType outlines read and rasterised in NEX.
5. Sound: reverb, delay, gate, convolution, chorus and flanger done; next de-esser, noise reduction, a low-latency convolver, a measured room.
6. Video input.

Each step ships with a reference implementation, an independent check where one exists, mutation testing of the checks, and a line in this table.
