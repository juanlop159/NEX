# Visual integration checkpoint — 13 December 2026

This is an evidence snapshot, not a merge authorization. Check exact
head SHA and current CI before merging. Physical test work is now
shared by Claude Code and Codex in separate worktrees; preserve
the active Vision branch and independent fixes.

## Closed focused validation

PR #89 and #91 passed their focused suites on physical M4 and Linux.
PRs #93 through #96 passed eight focused scripts on both platforms.
See #55 comments 7675693491, 7675746634, 7682681622, 7682758916.
The #93 reconstructed-file discrepancy is closed: clean Git blob
ca77afb6a39deb9b9d58f913600c18b992ef3a8d matches Linux and M4.
Do not modify ro_network.nex or tolerances to resolve a reconstruction
artifact. #96 remains optional: its advantage over fitted scalar
confidence is approximately 0.20%.

PR #98 exact 75624818088d64ab11ef97106fdf2a9c7aa35752:
independent clean Linux build and full core/bridge tests passed both
hosted routes (combined bridge 38.058 s, interpret-only 35.533 s).
See #55 comment 7683114876. Local timeout is no longer a missing
Linux focused check. M4 physical and native/full CI still pending.
Retain negative full-blend texture result.

## Independent native bootstrap fix

PR #99 exact aa43a8165edc2163ed45384cb05cdf5c384f564d:
Linux x86-64/QEMU passed 16 argument cases and real spaced-path
native fixed point, SHA256 015c7cf15bd93605387df8ef54163d04557a701ef693fe3ef022dfa28c9672f4.
See #55 comment 7683057768. Still requires physical M4 and CI.
Prioritize this independent main-based PR when gates pass.
Do not invalidate already-tested SHAs by blindly merging parent
changes into all research branches.

## Remaining integration gates

- #55 exact cd711f13d7ffc85dcfc2abb2a6eb37424b5b739a:
  Actions 49029401206, last inspected Linux in progress, macOS
  cancelled. A cancelled job is not a failed test or a pass.
  Recheck latest exact workflow and parent changes before integration.
- #97 exact 09cd8338094f4841c0c6617eec6d728216b84274:
  coefficient checkpoint equal on Linux/M4; train.png SHA differs.
  Compare decoded RGB24 with FFmpeg and document codec version.
  Linux decoded hash dfe3d032c9d66d35933358d5587140089e10ebbde316957f613af5a335f626b4.
  Do not assume raster or encoding cause before comparison.
  See #55 comment 7682907910. Vision detail stays optional.
- #98 physical M4: run both complete scripts. #99 physical M4:
  run argument regression and native bootstrap through spaced alias.
- New texture-aware candidate: independent local regression complete
  in split hosted routes; extended studies run only. Clean Linux and
  physical M4, then native conformance. See accompanying evidence.
- Full visual parent stack #55 -> #82 -> #83 -> #86 -> #87 -> #88 ->
  #89 -> #91 -> #93 -> #94 -> #95 -> #96 -> #98 -> texture candidate.
  Review/merge in dependency order after exact gates, coordinating
  sibling Vision and audio stacks. No forced squash/closure that
  loses evidence. Neither focal results nor commit count imply
  production readiness or frontier creative quality.

Physical QA assignment posted in #55 comment 7683071406. Report
exact source/executable hashes, elapsed times, RSS, exit status,
decoded raster hashes and failure logs. Do not relax tests or
historical goldens. This snapshot does not change main or active
physical-validation branches.
