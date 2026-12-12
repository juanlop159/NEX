# IMAGE independent QA handoff

The branch `intelligence/image-foundation` remains experimental. An auditor
should work in an isolated checkout of the PR head, never on a developer's
dirty working directory. Do not change main, release artifacts, golden hashes,
test tolerances or the implementation being tested to obtain a pass.

## Quick focused gate

On an Apple Silicon Mac or a supported Linux host with Go 1.23+ and Python 3:

```sh
git clone https://github.com/juanlop159/NEX.git nex-image-audit
cd nex-image-audit
git checkout --detach origin/intelligence/image-foundation
git rev-parse HEAD
sh build.sh
python3 tests/image_qa.py --require-clean --build-native --report /tmp/nex-image-qa.json
```

On x86-64 Linux the native route requires qemu-aarch64 (qemu-user).
Do not use Python -O: assertion-based independent oracles must remain enabled.
Use a new report path for every run. The script captures the source revision,
tracked working-tree status, platform, executable hashes, version, phase logs,
elapsed time and status. It runs hosted execution, hosted reference execution,
and optionally bootstraps the Go-free native VM and checks IMAGE on it. The
host executable must be built from the checked-out revision; its recorded hash
does not independently prove its source provenance. A hosted-only run never
sets all_three_paths_pass to true. Exit zero means the selected phases passed,
not that unselected tests were run.

The QA runner reuses independent numerical references and real binary fixtures.
It checks generated image pixels, malformed input diagnostics, weight decoding,
transformer activations, Q4 and online attention, conditioning, causal latent decoding, and the integrated two-frame
checkpoint-to-RGB pipeline. It leaves the old native corpus golden hashes alone. The full
repository conformance job is a separate required gate.

## Independent reviewer checklist

1. Report exact commit SHA and actual environment before making any claim.
2. Inspect CI jobs on the same SHA, distinguish queued/skipped/failed/passed,
   and retain the first failing command and diagnostic. Do not report stale
   successes as current.
3. Run the focused gate above; record the JSON report and exit status.
4. Review array/index bounds, numerical edge cases, malformed checkpoints,
   memory limits, causality and reproducibility. Add proposed adversarial
   cases separately. A failed test must be reproduced and explained.
5. Run full CI and compare the legacy baseline before recommending merge.
   Report blockers rather than skipping failing tests or updating goldens.
6. Keep frontier-quality claims separate from conformance. This branch has no
   pretrained production generator, no Metal backend and no measured
   full-model RAM/SSD throughput. Never claim those from fixture tests.

For physical Mac measurements, report chip, RAM, OS, thermal/load conditions,
model/precision, input shape, seeds, warm-up and repeated runs. The current
scalar kernels are correctness references; no speed target is certified.


## Incremental evidence (research QA schema v2)

Use a new report path on a local filesystem that supports hard links,
atomic rename and fsync. The first report is created exclusively before
the first phase, then atomically replaced at phase and oracle boundaries.
Inspect state, active_phase, active_oracle, completed_oracles and phases
while the run is active or after interruption. A partial report always
has both pass booleans false. The current phase's captured log is committed when that phase returns.
The runner checks the ordered oracle list against the registered plan at
each phase boundary and again before publishing a terminal verdict.
Missing, repeated, reordered or unexpected entries and conflicting
failed_oracle markers cannot certify a pass. Hosted-only runs must omit
native entries. The list checks coverage, not report authenticity. A failed phase retains the failing oracle name where
available. A signal or runner loss does not convert incomplete work
into a pass. This is progress persistence, not resumable QA execution.

Only a terminal report with the full ordered phase set, valid phase
statuses and unchanged source/binary identity may certify the selected
IMAGE paths. A native phase explicitly not run cannot certify all
three paths. The standalone Python regression exercises atomic writes,
invalid terminal claims and SIGTERM recovery of the prior snapshot,
without downloading weights or executing the NEX VM.

Stage 1 was merged through #56; stage 2 remains frozen at 77d9994.
These diagnostic changes live in the research branch only and do not
retroactively validate the frozen candidate. Full repository CI on the
exact candidate remains required before its integration.
