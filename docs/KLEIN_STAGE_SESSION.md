# Bounded staged execution with an in-process asset audit session

The default advance command still executes one stage and performs a
full asset audit. An authorized operator may request a bounded batch:

    python3 -B tools/klein_staged.py advance --out /private/job --nex /approved/nex --weights /approved/weights --qwen-manifest /approved/qwen-manifest.json --vae-source /approved/vae.safetensors --backend 0 --max-stages 6 --allow-render

Preserve any previously chosen optimization flags (including
--projected-context, --valid-prefix and --fast-reader). This does not
change the numerical execution route or checkpoint format.

The supervisor holds the exclusive job lock for the whole batch. It
performs a full asset audit lazily at the first admitted stage, retains
the verified report in process memory, and validates resolved asset paths
and file identity stamps before reuse, around native execution and before
publication. Each stage still checks runtime identity, storage admission
when configured, and the entire committed prefix. Every successful stage
has its own atomic commit. There is no automatic retry, daemon, persisted
audit cache or deletion of failed attempts. A new invocation performs a
fresh full audit. Completion, interruption, failure and storage refusal
stop the batch. The JSON batch result lists individual returned stage
statuses and the number of full audit calls. An exception returns the
normal error; inspect the existing job for its committed prefix.

The limit is 1..6 stages, not a promise of completion within one wall
budget. The prepared wall budget applies per child; a batch can take up
to six child budgets plus host audit, validation and publication time.
Keep assets immutable and use a trusted local filesystem. File stamps
(device, inode, size, mtime and ctime) and resolved paths detect ordinary
changes, but are not fresh content hashes or a defense against a hostile
filesystem, adversarial concurrent writers or rollback. Do not use
batch reuse in those settings. The default single-stage route remains
available if a fresh full content audit is required per stage.

In a successful six-stage batch there is one full audit invocation
instead of six (five fewer full audit calls, 83.3% of audit calls).
This is not an inference speedup or a claim about the amount of
physical disk traffic. No pretrained models or execution timings
were measured in the isolated test.

## Evidence

    python3 -B tests/klein_stage_session_check.py
    python3 -B tests/klein_staged_launcher_check.py

The first test executed successfully on author-side Linux with actual
small files, matching Git blobs:
session 7e5c1c014fbafd6460eda756524f2e13db8fbc78,
test 160df0eaf4249814bc086c8f0e2a0c8b6d7e57ea.
It checks one audit per batch, bounded stage count, all stopping states,
fresh session audit, same-size mutation with restored mtime, symlink
retargeting and source mutation. The audit callback is a fixture,
not the production multi-gigabyte asset auditor or NEX inference.
The integrated mocked launcher test exercises two batches and requires
a fresh full audit on each invocation. Native and integrated CI remain
pending. No main, numerical default, golden or tolerance changes.
