# Two portrait shots behind a moving branch

[Reproduce](../PARALLAX.md) · [Iris with blinks](blink/iris-blink.mp4) · [Iris without blinks](iris/preview.mp4) · [Sienna](sienna/preview.mp4) · [Linux CPU AVI](linux-dec/motion.avi)

| Opening | Occlusion | Return |
| --- | --- | --- |
| ![Iris at 0](iris/frame_000.png) | ![Iris at 64](iris/frame_064.png) | ![Iris at 128](iris/frame_128.png) |
| ![Sienna at 0](sienna/frame_000.png) | ![Sienna at 52](sienna/frame_052.png) | ![Sienna at 96](sienna/frame_096.png) |

Each shot starts from two prompts, seeded noise and separately licensed SD 1.5 weights. Facial relief, eyes and prop placement were calibrated by hand on generated stills. The NEX lens follows a minimum-jerk camera path. Head turn, roll, breathing, nod and wind run on separate curves. A coarse analytic relief and independently diffused foreground provide differential motion. The generator cannot infer complete geometry, invent hidden facial surfaces or sustain arbitrary actions. In Sienna the model missed the requested olive jacket and produced a striped shirt. The actor is nearly still and the blossoms soften into a large blur.

### Where the compute goes

| Executor | Frames at 448 × 448 | Subject keys + prop | U-Net calls | Diffusion | Decode and AVI |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Iris, M4 Metal](iris/receipt.json) | 129 at 16 fps | 33 + 1 | 132 | 166.46 s | 51.45 s |
| [Sienna, M4 Metal](sienna/receipt.json) | 97 at 16 fps | 25 + 1 | 108 | 128.43 s | 37.65 s |
| [Iris, Linux ARM64 CPU](linux-dec/receipt.json) | 17 at 8 fps | 5 + 1 | 44 | 312.39 s | 16.44 s |

Some jobs overlapped. Wall times exclude manual review and MP4 encoding. Peak MLX allocation was 3.38 GiB during Iris diffusion. Peak container memory was 2.52 GiB during the local CPU key run. [Five files](prefix.sha256) out of 34 survived a controlled stop and process restart. [Linux reuse](linux-dec/linux-wrapper.log) matched the complete AVI hash. The Linux measurements came from an offline container on the same M4. The [second binary](linux-validation.log) ran under emulation. External Ubuntu has its own gate.

### Facial continuity

Both controls use the identical latent sequence and prop, with layer-17 feature memory disabled. On the clean actor layer, track four patches centered at the initial Apple Vision eye, nose and lip observations. Compare each projected patch to its own first view. Each region and each later frame carry equal weight. The separate position error averages distances between observed feature centers and the projected initial centers in pixels. Timed blinks are excluded from this ablation.

| Shot | Patch MAE, off → on (0–255) | Clean position error, off → on | Single face with features, composed | Frames with any region over 50% covered |
| --- | ---: | ---: | ---: | ---: |
| [Iris](iris/review.json) | 15.20 → 4.85 | 2.28 → 1.79 | 127/129 | 45 |
| [Sienna](sienna/review.json) | 12.43 → 3.99 | 1.93 → 1.40 | 97/97 | 32 |

The clean layers returned complete landmarks in all 226 frames. Iris lost two detections after composition and reached a worst visible landmark error of 36.75 px. These proxies favor retaining the starting appearance. They cannot establish biometric identity or natural acting. Compare the unguided endpoints for [Iris](iris/control.png) and [Sienna](sienna/control.png).

### Interpolation and eyelids

A 171-parameter selector trained on [89 windows](fit.json) of Iris predicts a blend of three latent residuals per 2 × 2 tile. A [repeat fit](refit.json) produced identical bytes. On Sienna we called diffusion independently at one unseen tick per interval, rotating quarter, half and three-quarter positions. On all [24 targets](score.json) the mean absolute 8-bit RGB error before feature guidance was 0.38486 learned, 0.38839 direct, 0.43230 sharpened and 0.56747 bilinearly aligned. The learned method beat direct interpolation on 14 of 24. The first prediction was weak at 4.96. This small comparison concerns one additional generated subject. It provides no benchmark against commercial products.

[Open](iris/frame_000.png) · [Descending](blink/frame_026.png) · [Closed](blink/frame_027.png) · [Opening](blink/frame_028.png) · [Second blink](blink/frame_093.png)

One [closed-eye counterpose](blink/pose.json) cost 18 more U-Net calls and 24.82 s. The [eyelid pass](blink/blink.json) took 5.38 s, re-decoded ten frames, and preserved 119 original PNGs exactly. Rejected variants added [makeup](rejected/paint.png) or kept [eyes open](rejected/open.png). Early [edge stripes](rejected/stripes.png) came from clamping a blurred prop. A transparent margin now covers the full convolution support. The [high crop](rejected/crop.png) needed 24 more pixels above the face. The fixed sensor window recovered the last 18 previously missed detections in the clean Sienna plate.

[Build and regression](regression.log) · [Local replay](playback.log) · [File digests](SHA256SUMS). The four sampler assertion messages are expected refusal tests. The repository keeps selected PNGs, compressed previews and receipts. Raw latents, model files and complete plate sequences are excluded.
