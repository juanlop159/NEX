# Storage admission for staged image generation

An optional operational budget for the staged Klein reference route.
It does not change model math, tokenization, precision, seeds, or the
original stage/receipt format. No inference or model download is needed
to inspect the budget of a prepared job.

    python3 -B tools/klein_staged.py storage-plan --out /private/job --max-job-bytes 268435456

The JSON report shows existing logical file bytes, filesystem free
bytes, a conservative reservation for each missing stage, and separate
admission decisions for the next stage and for the remaining successful
path. Existing failed attempts count against the budget. Asset symlinks
contribute only the size of their link text, not the external model
files. Directories and allocation metadata are not counted. Hardlinked
regular files are conservatively counted once per directory entry.

The reservation includes the bounded stdout spool, 1 MiB stderr,
4 MiB metadata allowance, and the expected tensor file. The final
decoder reserves two copies of the maximum PNG (attempt and committed
artifact). For a 512x384 request, a full 512x7680 binary64 context
requires 31,457,304 bytes including its header, and the raw textual
spool may be much larger. This is logical job accounting, not memory
or VRAM usage. The remaining-success estimate assumes no additional
failed attempts.

To enforce next-stage admission:

    python3 -B tools/klein_staged.py advance --out /private/job --nex /approved/nex --weights /approved/weights --qwen-manifest /approved/qwen-manifest.json --vae-source /approved/vae.safetensors --backend 0 --max-job-bytes 268435456 --allow-render

A refusal reports state storage-refused and exits nonzero, before
model asset auditing, creating a new attempt, or spawning NEX.
It leaves existing receipts and partial logs untouched. An already
completed job stays idempotent. The operator may explicitly choose
a different budget on a subsequent call; this is not numerical run
identity. Omitting the option preserves the existing behavior.

The plan counts a bounded number of filesystem entries and rejects
special files. It never traverses symlinked directories. Available disk
space is a momentary filesystem observation. The metadata reservation
is an allowance, not a proven upper bound for arbitrary runtimes.
Concurrent writers, filesystem allocation overhead, writes outside
the job directory, and unexpected child files can exceed the estimate;
use executor-enforced quotas for a hard storage limit. This is not a
security sandbox or a guarantee that the render completes.

Tests:

    python3 -B tests/klein_stage_storage_check.py
    python3 -B tests/klein_staged_launcher_check.py

The first verifies boundary arithmetic, symlink accounting, retained
attempts, available space, and invalid entries. The second checks that
a budget refusal cannot audit assets or start inference. Native stage
parity remains a separate exact-SHA gate. No quality or speed claim.

Author-side Linux execution: PASS staged logical storage (boundary,
prior attempts, linked assets, disk availability, invalid entries).
Verified byte-identical Git blobs before execution: storage module
837c21545c5453b1f9189e1cb5294f15406f5d07, parent codec
d597cd46542f9a6102e619fa98946986a8009ae2, test
1ee84d3b0b217f0630b559d734aac1ae3a905358. This verifies host budget
logic only. Full launcher, native staged execution and real model
inference are not covered by this isolated test.
