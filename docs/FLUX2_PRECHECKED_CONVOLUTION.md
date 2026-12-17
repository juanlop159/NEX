# FLUX.2 narrow convolution: reuse boundary validation

Candidate stacked on #159 (06719eda8ac1e03ac0556660c088b743ec8c6e6e).
The scalar panel specialization was implemented in #158. This change removes
repeated *value scans*, not arithmetic, from its private convolution dispatch.
The public `fv_narrow_mm` and `fv_conv_mm` still check arbitrary operands.
The internal `fv_narrow_mm_prechecked` retains shape, dimension and work-limit
checks but requires the caller to have validated every value. It must not be
called with untrusted inputs. The intended call chain is:

- `fv_conv_view` / `fv_conv_grouped` (the latter is an internal scheduling helper):
  the full input is validated by `fv_check` before scheduling; logical padding,
  gather and OIHW packing only copy values or insert zero.
- `ne_slice` reads the planned immutable F32/F16/BF16 spans and decodes finite
  values; these formats' maximum finite magnitudes are below 1e100.
- The private dispatch chooses prechecked narrow scalar GEMM only for backend 0
  and panel widths 1–4. Other backends and wider panels remain unchanged.
- The complete convolution result is still checked by `fv_check`. No
  alteration of accumulation order, reduction, checkpoint format, cache
  admission, source read plan, numerical tolerance or golden output.

The prechecked code intentionally relies on that enclosing validation
contract. New callers must prove it independently. No bypass of input
validation, and no production-default change outside this research stack.

## Executed author-side evidence (Linux x86-64)

Historical NEX 0.0.18 binary recovered from verified successful conformance
artifact 16831648381 (run 49181788659, SHA aa43a8165edc2163ed45384cb05cdf5c384f564d).
Tar SHA256 2280c2980641537f376a1dad30cb5aca30b8ac9eb983085c03c33472de5962ac;
binary SHA256 42b1d47e27ff0172f9c5ea5036e824e14780cf17c4666781d9f5c8ce82c5bfbe.
Source overlay of #158 exact head 48bdc17ceabd430965fe99fcf3729c7455344834,
including recursively fetched imports, verified Git blob hashes. Candidate
changes exact blobs narrow 7aafb625d0a2fa10743604495b1de6ba2f4786b3 and
conv c92da6b6a59263d654ae5047a628809d8cee5256. This is a historical executable
with exact research sources, not a full exact-head compiler build.
AMD EPYC 9V74 visible CPU, single logical CPU affinity for paired benchmarks,
GOMAXPROCS=1, no guarantee of exclusive physical core or idle system.

Source checks: 153 functions for both convolution diagnostics and the guard.
36 guard invocations passed across run/interpret and F32/F16/BF16: six
valid cancellation outputs, 30 refusals (out-of-range input, nonfinite
checkpoint value, malformed shape, checked public helper input, out-of-range
output). Fixture bytes unchanged. Small patch-cache and virtual-up case 2
passed both modes and all selected cache permissions, error 0.
Two large #158 cases with the historical executable passed run at error 0
but both timed out in interpret after the original 180 seconds. The new
candidate passed the large run cases with error 0; complete interpret
results are tracked separately. No timeout increase.

### Local kernel A/B (three alternating pairs, eight calls per sample)

| Width | Checked (s) | Prechecked (s) | Speedup |
|---:|---:|---:|---:|
| 1 | 0.099136309 | 0.045378443 | 2.185x |
| 2 | 0.103960450 | 0.080339156 | 1.294x |
| 3 | 0.109807931 | 0.098522235 | 1.115x |
| 4 | 0.113032515 | 0.085375046 | 1.324x |

32 rows, depth 288. Both routes include output allocation and shape checks.
Prevalidated fixture outside the timer. Exact internal equality against
original scalar reference, all 320 outputs per four widths checked against
host oracle, worst absolute difference 4.884981308350689e-15.
Raw [kernel JSON](evidence/flux2-prechecked-kernel-linux.json).
SHA256 eb264b2d736f97b8a0f9b5839372b182b1decfb1ad6d850c1115769d762a69cb.

### Large convolution diagnostic A/B

Same executable, original and candidate source, independently built bytecode
with compilation excluded, each timing includes actual convolution,
checkpoint reads, fixture preparation, assertions and process/output overhead.
Three alternating pairs per probe. Both probes execute two convolutions;
the virtual-up probe also checks original/virtual gathers. All six
executions per probe checked against the independent dense oracle and each
other, 5,120 values per execution; maximum absolute error 0, checkpoint
bytes unchanged. This is **not** whole-decoder inference.

| Diagnostic | First measured median checked -> candidate | Reproduction checked -> candidate |
|---|---|---|
| patch cache 32x32, ci32/co5, k3/panel2 | 3.0668 -> 2.0419 s (1.502x) | 3.4895 -> 2.2406 s (1.557x) |
| virtual up 16x16 -> 32x32, ci32/co5, k3/panel2 | 3.1170 -> 2.3293 s (1.338x) | 3.1861 -> 2.2527 s (1.414x) |

[Reproduction raw JSON](evidence/flux2-prechecked-convolution-linux.json),
SHA256 b955e7ee0741201a9687e26a1209ee6c61cd3d00f7f2a3985a602656e007234f.
First ad-hoc paired measure JSON SHA256
f563c9cab0cbba65effaf91b62a793e80445a2e5785279b20f3c7e529fa656a3,
included three alternating pairs with the same bytecode hashes as reproduction.
Artifacts are arithmetic/synthetic checkpoint evidence only, not original
pretrained weights, prompt adherence, image quality, production resolution,
memory/RSS, native full-language self-hosting, or benchmark against Rust.

### Reproduction

Use exact #158/#159 source as baseline and this branch as candidate with the
same executable. Preserve isolated working directories. On Linux, optional
taskset to a permitted CPU; do not assume CPU number 3 or 6 exists.

```sh
sh build.sh
python3 -Bu tests/flux2_vae_prechecked_guard.py "$PWD/bin/nex-linux-amd64"
python3 -Bu tests/flux2_vae_prechecked_benchmark.py "$PWD/bin/nex-linux-amd64" --out /tmp/prechecked-kernel.json
python3 -Bu tests/flux2_vae_prechecked_conv_ab.py "$PWD/bin/nex-linux-amd64" --baseline-root /path/to/exact-baseline --out /tmp/prechecked-conv.json
```

New isolated Linux/Apple Silicon CI job for boundary guard and kernel
benchmark. Existing full decoder, narrow, patch/virtual, Vision and
conformance gates are unchanged. Exact candidate builds, complete
source run/interpret, Vision and Apple Silicon still required before
main integration. Do not interpret a historical-binary benchmark as a merge
clearance or use it to extrapolate full image-generation speed.
