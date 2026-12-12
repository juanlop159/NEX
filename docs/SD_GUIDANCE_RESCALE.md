# Experimental guidance variance control

The optional `guidance_rescale` parameter is implemented in the NEX
single-image Creator entrypoints (explicit IDs and local ASCII prompts).
It is not a learned temporal denoiser, new model, or speed optimization.
It is deliberately disabled by default. A positive value requires
`guidance > 1`, with guidance at most 30 and rescale in [0,1].

Given negative prediction u, positive prediction c and scale g:

    e = u + g * (c - u)
    adjusted = (e / std(e)) * std(c)
    output = (1 - strength) * e + strength * adjusted

Standard deviation is computed over the complete single-sample latent
using population variance, with the first element as the centering origin.
If std(e) is at most 1e-12, the guided prediction is preserved rather than
dividing by a nearly zero value. If std(c) is zero but std(e) is not,
the adjusted prediction is zero. Inputs and outputs obey the existing
bounded finite tensor contract; no silent clipping is introduced.
Zero strength delegates exactly to the legacy guidance operation.
Both routes require the same number of U-Net predictions.

## Use

Copy the existing examples/creator/sd15.json to a clean render directory.
For a matched experiment set guidance to 7.5 in all jobs, then use
guidance_rescale values 0, 0.5 and 1, one job per independent directory.
Use the original verified CLIP, U-Net and TAESD checkpoints.
Preflight each job with the explicit-ID tool in mode -1 before mode 0.
For local ASCII prompt jobs use the same setting in sd15-prompt.json.
The output manifest adds the strength only when positive. It retains
the original call counts and resolution. Save PNGs, final latent stdout,
job, exact source SHA and executable/checkpoint hashes.

This parameter is currently supported only by the direct single-image
entrypoints. Do not use it in existing sequence or staged recovery
drivers; those routes do not yet implement rescaling. It must not be
silently counted as active in such jobs.

## Validation before integration

- Existing tests/creator_sd15_check.py includes seven matched preflights,
  six new refusals and unchanged legacy tests.
- Existing tests/sd_sampler_check.py includes two independent scalar
  full-graph trajectories at strengths 0.5 and 1 (278 values), exact
  serialized equality at strength zero, three degenerate cases and two
  refusals, on hosted run/interpret and the registered native VM path.
  Original tolerances are unchanged.
- Run real-weight paired jobs on Apple Silicon only after these tests
  pass. Compare actual generated PNGs visually and retain independent
  numerical reference results. Different pixels are expected at
  nonzero strength; visual improvement is not established by this.
- This feature is experimental until both its new tests and historical
  conformance complete. No default or release changes.

