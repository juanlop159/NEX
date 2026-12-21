# Directed MP4 output across two decoder paths

The Ubuntu ARM [run on 41ab1e9](https://github.com/juanlop159/NEX/actions/runs/50688728006) rendered the original performance from text, then failed at the persistent smile in the H.264 control. Its [artifact](https://github.com/juanlop159/NEX/actions/runs/50688728006/artifacts/17396933994) had ZIP SHA-256 `86c4906139323d6f14cf7f3d7ff90d55bb2b0d5b6c8988c938dd32a1cbdf5d57`. A Mac decode of those same bytes measured 535 pixels with default FFmpeg acceleration and 530 with CPU optimizations disabled at frame 202. The threshold is 531. Disabling CPU optimizations is a sensitivity check. It does not emulate Ubuntu or identify its exact implementation.

## Controlled replay

For fresh encodes, two saved 280-frame M4 performances supply all 560 original RGB frames. The input files are verified against the corresponding receipts, with the same sound verified against both. All tests keep the lower bounds of 531 pixels and 14 vertical samples and use the unchanged [hold checks](../../../../tests/acting_contact_movie.py). These measurements concern the color of the mouth region in one composition. They do not measure emotion.

| Encode of the local control | Native minimum | Scalar minimum | Native mean absolute error | Scalar mean absolute error |
|---|---:|---:|---:|---:|
| Original CRF 14 | 531 | 526 | 1.2003 | 1.8215 |
| CRF 10 | 531 | 526 | — | — |
| Explicit 709 matrix | 536 | 527 | 1.2120 | 2.2343 |
| Centered CRF 14 | 541 | 536 | 1.4562 | 1.2598 |

These are full-frame errors against the original PNGs in 8-bit RGB units, averaged over the 280 frames. The scalar path had a negative bias in every channel. The experimental encoder raises interior luma codes 17–233 by one in YUV420 before compression, leaving the endpoints and chroma untouched. There are no coordinates, fixture IDs or per-frame decisions in the encoder. Its worst mean error over the two local paths improved. Native mean error **increased**. The control grew from 1,747,269 to 1,749,502 bytes. Both pairs retained the same hash of 658 AAC packets. Other Soundstage callers keep the original setting.

## Reproduce

With a full control directory and a matching directed mouth variant, run the same verification on the existing MP4s first. To exercise only the new encoder on a compatible saved pair, supply a fresh directory. No inference is required.

```sh
python3 tests/acting_contact_portable.py smiling contact
python3 tests/acting_contact_portable.py smiling contact --reencode proof
```

The [records](results.json) include failed controls. The ARM workflow retains the original end-to-end test and adds this dual decode. A new external run and a broader range of lighting conditions are required before promotion.
