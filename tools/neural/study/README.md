# Local evidence · reading faces and hands

These are exploratory examples, including failures. The base and each
regional alternative are generated within the same job. No photographs
or masks are supplied. See [execution and limits](../PORTABLE.md).

| Base · M4 Metal | Face candidate 1 | Hand candidate 4 |
| --- | --- | --- |
| ![portrait](portrait-v2-metal/image.png) | ![face](portrait-v2-metal/region-1.png) | ![hand](portrait-v2-metal/region-4.png) |

[All four alternatives and receipt](portrait-v2-metal). The eyes have
more legible highlights. The changed gaze and freckles illustrate identity
drift. Fingers and ring still intersect. The eye and hand alternatives
are independent. No single output fixes everything.

| Base · M4 CPU | Face | Hand |
| --- | --- | --- |
| ![base](cpu-detail-cpu/image.png) | ![face](cpu-detail-cpu/region-1.png) | ![failed hand](cpu-detail-cpu/region-2.png) |

[CPU receipt](cpu-detail-cpu/receipt.json). Two full CPU runs with the
same initial settings produced identical base PNGs with and without
regions. A full pass plus two local alternatives took 81.15 seconds,
with peak process RSS of 4.62 GB. The model omitted the requested hand.
The local attempt changed the sleeve and did not restore it.

| Base · M4 Metal | Face | Rejected structural change |
| --- | --- | --- |
| ![base](artisan-v2-metal/image.png) | ![face](artisan-v2-metal/region-1.png) | ![invented subject](artisan-v2-metal/region-2.png) |

[Artisan review](artisan-v2-metal/review.json). A second person appeared
instead of repaired hands. The structure guard was developed after seeing
this case. Its rejection is a regression check, not independent evidence
of semantic detection. The sharpness and layout tests can miss severe
mistakes. No automatic candidate is promoted.

[CPU numerical checks](torch.jsonl) used real weights and independent
FP64 references. The [Linux decoder fixture](linux-decoder.json) used an
offline ARM64 container on the same M4. Both the arm64 executable and
the emulated x86-64 executable matched all 3072 reference RGB bytes,
4096 lifted values to within 1e-12 and 49152 composited pixels exactly.
Full Linux text-to-image and off-machine reproduction remain unverified.
