# Early Creator compile gate

This maintainer tool executes the actual NEX compiler through `nex check FILE` without executing a creator job, reading weights, or producing benchmark numbers. It rejects a mismatched checkout SHA, tracked changes, untracked entrypoints, duplicate/escaping paths and pre-existing output files. The report records the exact HEAD, binary and entrypoint SHA-256 values, individual exit codes, pass/fail/timeout status and bounded diagnostic excerpts. It rechecks tracked checkout identity and the binary/entrypoint hashes before writing. Use a clean isolated checkout: untracked *import dependencies* are not audited by this tool. The JSON report is not a signature, full dependency audit, or runtime proof.

Python 3.11+ is a maintainer/test dependency only. Run after building the executable:

    python3 -B tools/creator_compile_gate.py "$PWD/bin/nex-linux-amd64" --expect-sha "$(git rev-parse HEAD)" --out /new/report.json tools/creator_sd15.nex tools/creator_sd15_prompt.nex tests/image_foundation.nex tests/video_model.nex

On Apple Silicon substitute bin/nex-darwin-arm64. Research branches may pass their own tracked entrypoints. To keep an active research SHA unchanged, fetch this gate's reviewed file to a temporary directory, then import its `gate(root,binary,expected,entries,out,timeout)` function with the research checkout as root. No changes to that checkout are needed. Always keep the full native execution and oracle gates afterward; a compiler pass is necessary, not sufficient.

The host test `python3 -B tests/creator_compile_gate_check.py` was run locally using a deliberately fake compiler. It passed pass/fail/timeout reporting, ten refusal paths and no-overwrite behavior. Local Git blob hashes match the committed files: gate 634929b67c01a3bb6ae417c207173ba9d4e4f1cc; test 1e535ea7116da045b7c5891d6e83c1572a5629cf. The author environment still cannot resolve github.com for a direct checkout, and has no NEX or rustc binary; real compiler and runtime checks remain pending. CI uses the existing maintenance Go bootstrap, not an end-user dependency. No production runtime, goldens, tolerances, release publication or merge is changed.
