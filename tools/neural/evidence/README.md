# Ten stills from text and seeded noise

Apple M4 · 16 GB · Python 3.11.15 · MLX 0.32.2 · NumPy 2.4.4.
Local exploratory results with the [optional worker](../README.md).
Open a receipt to see both prompts, the seed, settings, pinned file
hashes, timings and MLX peak memory. The suffix "main" identifies
an experimental run built on the main base, not a merged feature.

| Same initial noise, seed 31415 | Only the positive prompt changed |
| --- | --- |
| ![Fisherman](harbor-main/image.png) | ![Lighthouse](lighthouse-main/image.png) |
| [Portrait](harbor-main/receipt.json) · skin, beard and wool. Little visible rain. | [Lighthouse](lighthouse-main/receipt.json) · stripes and cliff. Missing rain. |

The two images above have identical noise SHA-256 and different PNG
SHA-256. This is a controlled pair, not a general adherence score.
The four initial trials (portrait, lighthouse, first Mona Lisa and first
Supper) were repeated on the clean main base with the experimental
worker added. The NEX executable differs from the pilot branch. Each repeated PNG matched its pilot byte for byte.

| Portrait study | Last Supper |
| --- | --- |
| ![Florentine portrait](florence/image.png) | ![Supper](cenacolo-main/image.png) |
| [Florence](florence/receipt.json) · convincing hair and fabric, missing veil and river. | [First group](cenacolo-main/receipt.json) · perspective and table read, faces and arms merge. |
| ![Landscape failure](gioconda-3/image.png) | ![Supper variation](cenacolo-2/image.png) |
| [Landscape](gioconda-3/receipt.json) · duplicated subject, cropped face. | [Second group](cenacolo-2/receipt.json) · subject moved right, too many figures. |

| Same prompt, seed 1452 | Guidance rescale at 0.8 |
| --- | --- |
| ![First portrait](gioconda-main/image.png) | ![Rescaled portrait](gioconda-r/image.png) |
| [Original run](gioconda-main/receipt.json) · strong yellow cast, frame, hands cropped. | [Rescale](gioconda-r/receipt.json) · worse highlights and shadows. |
| ![Folded hands](gioconda-2/image.png) | ![Short prompt](gioconda-short/image.png) |
| [Folded hands](gioconda-2/receipt.json) · nearly monochrome with unwanted lettering. | [Short prompt](gioconda-short/receipt.json) · framed despite exclusion, vacant eyes and incomplete fingers. |

In the matched rescale experiment, 6.22% of all RGB channel values
were at 0 or 255 without rescaling, rising to 6.95% with rescaling.
This is a diagnostic for this pair only. The control remains off by
default. Other variations change multiple inputs, so they do not
isolate a causal effect. None of the art trials establishes faithful
reconstruction. See [numerical spot checks](oracle.jsonl) for separate
small-tensor errors against CPU FP64.
