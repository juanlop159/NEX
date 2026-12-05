# Contributing to NEX

NEX is an experimental language. Changes should be small enough to review,
and their claims must match the evidence. Human and AI-assisted contributions
are welcome. Do not submit code you cannot explain or maintain.

1. Open an issue or PR describing the problem, scope, behavior and non-goals.
2. Read the relevant specification and [compiler review guide](docs/COMPILER_REVIEW.md).
3. Add a regression test that fails before the fix or demonstrates the new
   behavior. Use a separate reference implementation for numerical or
   compiler correctness claims where practical.
4. Run `go test ./...`, `sh build.sh`, `sh test.sh` and the appropriate native
   suites in CI, plus `python3 tests/bootstrap_native.py` and
   `python3 tests/nexvm_native.py` for the native toolchain. Go is a current
   bootstrap tool, not a dependency of the self-hosted path: see
   [bootstrap/README.md](bootstrap/README.md) and `bootstrap/cycle.sh`.
5. Review the diff, invariants, error paths and test oracle. Document the
   remaining limitations and whether review was assisted by AI.
6. Do not merge failing checks or publish a release merely because code
   compiles. Request an independent human review for ABI, memory ownership,
   cryptography, executable format, optimizer and update-security changes.
   Until such review occurs, mark it as pending; CI is not a human approval.

Never submit secrets, private data, unlicensed copied code, fabricated
benchmarks, or bypassed system security controls. Respect Apache-2.0 and
third-party licenses. Keep feature branches until reviewed and merged; clean
them up only after checking that no unique work will be lost.
