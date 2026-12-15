# Portable assistant execution worker (experimental)

The user device is only a client. NEX may execute inside an authorized
assistant terminal, code execution environment or a separately configured
headless worker. Local desktop and MCP are optional transports, not
requirements. This is a portable command-line contract, NOT a deployed
cloud service, remote connector, GPU implementation, or claim of
support in every ChatGPT/Claude/Gemini/Grok environment.

## Trust boundary

A trusted operator installs a verified NEX executable, a matching source
tree and Python 3.11+ temporary orchestration code in an allowed POSIX
execution environment (Linux primary; macOS optional). The operator
separately supplies pinned, licensed SD1.5 Vision assets and tokenizer.
There is no automatic download, installation, outbound API call, remote
fallback, network listener, shell invocation or mandatory subscription.
Run under a least-privilege account with an existing private workspace.
The worker assumes trusted executable/source, immutable assets and no
hostile filesystem writers; OS sandbox, disk/memory quotas, tenant
isolation, authentication and actual transport belong to deployment.
Never expose this CLI directly to untrusted network callers.

The current backend remains the experimental SD1.5 alpha; Klein is
a separate unfinished research track. No silent downgrade from
learned-video or image-edit requests, no frontier-quality claims.
The device-independent contract does not imply available GPU time.
The capability inventory reports executor OS/arch, CPU affinity,
Linux accessible cgroup-v2 memory and disk free space. GPU is explicitly
unverified; non-Linux memory and hidden scheduler limits may be unknown.
A snapshot is neither a reservation nor a hard resource limit.

## Use from an allowed assistant execution host

From any directory, with absolute paths to a reviewed NEX checkout:

    python3 -B /NEX/tools/creator_worker.py --workspace /private/jobs capabilities
    python3 -B /NEX/tools/creator_worker.py --workspace /private/jobs submit /NEX/examples/creator/worker-smoke.json

Submission is weight-free. The strict envelope nex-creator-worker/1
has job, request and budget. Job is a single scoped identifier; no
arbitrary commands, paths, client hardware or provider credentials.
The request is the existing nex-creator-agent/1 image schema.
The explicit budget includes wall_seconds_per_call (1..3600),
max_matrix_mac (analytical estimate for total planned gallery),
and max_png_bytes (verified export limit, not disk quota).
The plan and canonical request are persisted immutably.
Submitting an existing job is refused rather than overwriting it.

For execution, use the same workspace and trusted operator flags:

    python3 -B /NEX/tools/creator_worker.py --workspace /private/jobs --nex /bin/verified-nex --weights /assets/weights --tokenizer /assets/tokenizer probe fox-in-snow
    python3 -B /NEX/tools/creator_worker.py --workspace /private/jobs --nex /bin/verified-nex --weights /assets/weights --tokenizer /assets/tokenizer --allow-render advance fox-in-snow
    python3 -B /NEX/tools/creator_worker.py --workspace /private/jobs status fox-in-snow

A verified probe is required before advance. It binds the project,
runtime identity and actual pinned asset/backend checks. Every advance
requires explicit operator opt-in and runs at most one variant step
(including preparation/decoding overhead). The existing Creator path
verifies asset identities and checkpoint prefix on resume. It does not
permit changing the runtime/platform under an existing gallery. The
assistant must obtain authorization for expensive compute. The process
supervisor bounds wall time and captures up to 4 MiB aggregate
stdout/stderr, kills the trusted child process group on timeout or
interruption and preserves bounded private attempt diagnostics. OS
uninterruptible operations or hostile descendants that escape the
process group require external supervision. There is no background
daemon, task queue, automatic repeat or cross-host migration guarantee.
Repeated calls consume real resources; the per-call wall budget is
not a total job deadline. Check status after any interruption. An
incomplete bootstrap may require a fresh job identifier; never delete
or silently overwrite prior state.

After actual completion:

    python3 -B /NEX/tools/creator_worker.py --workspace /private/jobs export fox-in-snow image-01

The worker checks the recorded gallery, PNG raster/CRC, exact hash and
export limit, then publishes an immutable image and receipt within
the job exports directory. Repeated identical export is idempotent.
The authorized assistant host must deliver those two files using its
own supported file/artifact transport. It must not claim an inaccessible
worker path is a user download link. The receipt is not a signature.
The recipient can verify bytes independently without NEX or weights:

    python3 -B /NEX/tools/creator_artifact_verify.py receipt.json output.png

A recipient needs no inference hardware; this optional verification
uses only Python standard library. It verifies byte integrity against
the receipt supplied through a trusted channel, not remote authenticity
or visual quality.

## Evidence and promotion gates

    python3 -B tests/creator_worker_check.py

Tests include real child exit, timeout, descendant and output budgets,
synthetic Linux cgroup files, strict worker requests, mocked probe and
real gallery orchestration with synthetic weights/stream, immutable
resume/export, and recipient verification without model access. They
do not establish a live remote integration or production isolation.

Author executed exact Git blobs:
90ee8e22b8bc728941c96283b3785c035aeb7297 (process supervisor)
and 579f57dcf763736061de46f15bf427e339249bcb (resource inventory).
Real Linux sandbox subprocess tests passed (1.007 s and 1.008 s for
one-second timeout/descendant tests), cgroup fixture passed and actual
executor inventory returned Linux x86-64, 5 affinity CPUs, 4 GiB
cgroup memory cap; GPU remained unverified. These are observations of
the executor, not user device data. Full repository clone failed DNS;
the new integrated worker suite was not run by the author.

Next gate: an independently provisioned headless host with verified
actual assets, successful worker probe and real PNG, file transfer to
a second client without model files, exact receipt verification, and
actual assistant tool integration under documented permissions.
Then add production GPU kernels, scheduling/storage and learned image,
video and audio paths with measured creative quality. Do not require
the user's computer to render, nor claim arbitrary access to provider
internal image infrastructure.
