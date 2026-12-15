# Motion-aware decoded trajectory research

This is an opt-in extension of the paired semantic video line (#125).
It is not an optical-flow estimator, a perceptual metric, or a trained
production video model. It adds target-relative finite-difference penalties
to the existing RGB, spatial, temporal and paired-caption objective.

For prediction error E=P-T in frame-major RGB, the three separately
normalized squared stencil energies are:

- temporal curvature: E[t-1] - 2 E[t] + E[t+1];
- mixed horizontal/time: (E[t+1,x+1]-E[t+1,x]) - (E[t,x+1]-E[t,x]);
- mixed vertical/time: analogous for y.

Each gradient is the exact transpose stencil applied to the residual,
scaled by 2*weight/count. There is no boundary wrapping. An unavailable
stencil contributes zero (e.g. curvature for fewer than three frames).
The mixed terms measure variation of spatial differences over time;
they do not infer displacement or optical flow. Target-relative losses
do not impose a blanket penalty on real motion.

The paired objective uses the mean of the two clip energies plus the
existing pair weight times the energy of their difference. The new
adjoints are added before decoder backpropagation and the exact
Euler/Heun rollout reverse pass. Setting both new weights to zero delegates
directly to the previous paired objective and gradient. Checkpoints retain
the same format; no automatic promotion, tolerance changes or main changes.

Experimental CLI (q1000 weights):
```
nex run tools/creator_motion_stencil_check.nex 4 3 2 700 1250
nex run tools/creator_motion_rollout_gradient.nex 211 2 1 750 1000 500 700 1250
nex run tools/creator_motion_train.nex -1 211 1 1 750 1000 500 700 1250 1 25 1 1 0
```

The training entry accepts mode, seed, steps, method, spatial, temporal,
pair, curvature, mixed, updates, rate, repeats, guard, budget. Mode -1
is dry-run; mode 0 writes isolated motion-factorized-flow.json and
motion-training.json. Metrics append six motion energies to the historical
13 entries. Entry 0 becomes the full weighted objective. With guard
enabled, all historical quality guards and each of three new metrics
for both clips and their difference must pass. A rejected step preserves
the previous weights. No teacher target is supplied to the sampler.

Validation:
```
python3 -Bu tests/neural_motion_stencil_check.py /absolute/path/to/nex
python3 -Bu tests/neural_motion_rollout_check.py /absolute/path/to/nex
```

The first suite uses independent stencil enumeration and finite differences,
including single-frame, single-axis, non-square and multi-frame shapes.
The second checks zero-weight identity, independent RGB energies, sampled
parameter gradients for Euler and Heun, guarded training and immutable
parent data. Both compare run/interpret. The opt-in neural audit includes
both suites. Runtime execution is not established by source review alone;
the exact candidate must pass independently before any promotion.
No claim of improved real-world image or video quality is made.
