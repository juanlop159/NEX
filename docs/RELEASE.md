# Signed distribution

The updater is connected to this repository: release **v0.0.12** (ANVIL) is the first signed release, its manifest verifies against the official public key below, and `nex update --check` ran on the owner's Apple Silicon Mac against it. It is not an Apple notarization system. Linux end-to-end tests use signed fixtures with executable shell stubs.

## Owner: publish the first official release

1. The public repository is https://github.com/juanlop159/NEX, licensed under Apache-2.0. Review the source tree and release candidates before publishing. Keep keys, credentials, and user-specific history out of Git. Integrate local changes in a separate branch.
2. On the Mac, install the Go toolchain only if rebuilding/maintaining NEX; end users need no Go. From repository root, run `go test ./...`, `go build -trimpath -o bin/nex-darwin-arm64 ./cmd/nex`, `codesign --verify --strict bin/nex-darwin-arm64`, `sh test.sh`. Cross-build Linux with `GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -o bin/nex-linux-amd64 ./cmd/nex`. On a Linux runner also execute tests; do not publish until both environments pass. See GitHub Actions for the actual CI status. The first public AXIOM source CI completed successfully.
3. Create a private Ed25519 signing seed **outside** the repository (once):

```sh
mkdir -p "$HOME/.config/nex-release"
chmod 700 "$HOME/.config/nex-release"
go run ./cmd/release keygen "$HOME/.config/nex-release/signing.seed"
```

Store the printed public key in the project's public release instructions. Back up the private seed offline, never commit it or share it with third parties. Losing the key requires a new trust setup. Keep the initial public-key distribution independently authenticated. Do not use the fixture key as an official key.

4. Build the release from clean reviewed source with matching version in `cmd/nex/main.go` and `install.sh`, then sign and package:

```sh
go run ./cmd/release package VERSION "$HOME/.config/nex-release/signing.seed" dist
```

Upload `dist/manifest.json`, `dist/manifest.sig`, `dist/nex-darwin-arm64.zip` and `dist/nex-linux-amd64.zip` to a stable GitHub Release tagged `v<VERSION>` (the first one is `v0.0.12`). Use the GitHub web UI or authenticated `gh release create v0.0.9 dist/manifest.json dist/manifest.sig dist/nex-darwin-arm64.zip dist/nex-linux-amd64.zip --title 'NEX 0.0.9'`. Do not mark it latest until CI and review pass. Rebuild, test, and sign new versions with the same key. Release ZIPs contain the executable plus core/lib/examples/tests; the source tree remains in Git.

## Official public key

Ed25519, 2026-12-05, generated and held by the repository owner (the private seed never enters this repository):

```
f2cdba2e33f475627e30832603e0a2b9af2c7182ab9a4c254067a3be48c4fa0b
```

This file travels through the same repository as the releases, so it cannot authenticate itself. Before trusting a key, compare it with a copy published on a second channel controlled by the owner, such as the GitHub profile.

## Users: configure once

After installing 0.0.12 or later, run (substitute the independently verified public key):

```sh
nex update configure https://github.com/juanlop159/NEX/releases/latest/download PUBLIC_KEY_HEX
nex update --check
nex update
nex home
```

Configure enables automatic updates. Installed `nex run`, `nex build` and `nex check` check for an update at most once per 24 hours. No background daemon; if no command is run, no automatic check happens. New version takes effect on the next invocation. Network failure is nonfatal for ordinary commands; the initial check may delay invocation (HTTPS request deadlines apply). `nex update --manual` disables automation, `nex update --auto` re-enables it. `NEX_NO_UPDATE=1 nex run ...` skips it per invocation. `nex rollback` restores the previous executable and disables auto-update. Old version libraries remain available; `nex home` prints the matching path. Save personal programs outside the version directories. Offline execution does not depend on GitHub.

## Trust model and limitations

HTTPS transport, pinned Ed25519 verification over raw manifest bytes, SHA-256 and size verification of platform ZIP, bounded extraction and rejection of unsafe paths, version ordering, filesystem lock, versioned library directory, candidate version + i64 smoke test, macOS signature check, previous binary backup, and same-directory atomic executable replacement. No untrusted shell execution from the download. The signed executable itself is necessarily trusted code. Publication and initial installation still require a trusted channel. No Apple Developer ID or notarization; the Gatekeeper issue must be verified on the physical M4. Release automation is intentionally not configured with a private signing secret. No automatic key rotation, threshold signatures or freeze-attack protection; a replayed older release cannot downgrade an installed newer version, but may hide new updates. This is an experimental updater, not a fully audited secure update framework (e.g. TUF). A forced shutdown can leave staging files; user source files are outside updater-managed directories. Do not publish claims of production security.

## Native preview distribution

The 0.0.10 preview uses CI-built .tar.gz archives with SHA-256 sidecars, installed with the included install.sh. The release is a prerelease and deliberately not the signed updater channel. No Go is needed on the user machine for this route. Use a new version and the same owner-controlled key when promoting a later verified signed release. A checksum is not a signature and does not establish publisher identity on its own.

## FORGE preview

The 0.0.11 preview uses the same checksum-verified prebuilt installation route, with a new versioned data directory. It remains separate from the signed update channel. The package includes the regression script and embedded compiler bytecode for local validation. The FORGE SVG is generated by NEX and published with its checksum.

## ANVIL 0.0.12 (released, signed)

The proposed preview uses a fresh version directory, includes the Lab guide and the generated ANVIL executable study, and tests the installed REPL, snapshot round trip and scalar comparison with a Go-free PATH. Both platform archives must pass before a release can be published. The Linux-generated SVG and its SHA-256 sidecar are published separately; each archive includes its locally verified study. The publish gate still requires an explicit `[publish-native-preview]` marker on a push to the official main branch, and refuses to overwrite an existing release. It was published as the signed release v0.0.12 on the updater channel above; the previous 0.0.11 files are not modified.

## Creator distribution compatibility

Local source install and CI preview tarballs now include tools/ and
verify a no-weight installed Creator preflight in an isolated directory.
This is a packaging fix only; no release is published and version is
unchanged. The signed ZIP format and existing updater allowlist remain
unchanged: older installed updaters reject tools/ entries. Do not add
that directory to a signed ZIP without designing and testing backward
compatible distribution (or an explicit staged migration). Creator is
therefore not yet promised via the signed auto-update channel.

## Version-bound preview promotion (candidate)

The preview workflow now derives its immutable prerelease tag from
the version declared in cmd/nex/main.go, rather than reusing the
historical 0.0.12 tag. Each platform package must match the executable
version and install directory; the publication job checks both exact
source SHAs, both versions and archive checksums. The installed Creator
smoke is a release gate. With source version 0.0.18 the candidate tag
would be v0.0.18-preview.1, not a signed stable release. Publication
still requires the explicit owner-authorized marker on official main
and successful platform jobs. Existing tags are never overwritten.
The owner-held Ed25519 key and signed-update compatibility requirements
are unchanged. No signing key, signed archive or release is generated
by this candidate.

### Preview provenance gate

Before any tag or release action, `tools/preview_release_check.py`
requires precisely the two platform archives and their metadata, plus
the release SVG and its checksum. Every file must be nonempty and
regular (no symlinks). Both version/source metadata records must match
the checked-out build. The verifier accepts only a single canonical
SHA-256 line naming the corresponding payload, hashes payloads with
bounded streaming reads, and rejects extra files. This validates
provenance within the trusted CI run; it is not a cryptographic signing
mechanism or a substitute for the package conformance tests.

The publish job creates a new lightweight tag with the Git ref API
after the existing owner-approved publication condition, never updates
an existing ref, verifies the returned tag SHA against GITHUB_SHA, then
uses gh release create --verify-tag. A tag that already exists without
a release also blocks publication. If publishing fails after creating
the tag, no automatic deletion or retry is attempted; the owner must
inspect and resolve the partial publication. Restrict tag changes via
repository rules if concurrent privileged writers are a concern.

Author-side Linux executed the exact verifier blob
3a75a9f941029c3fc161482d2ab5b4b419b47ac2 and test blob
5271ca8fe50a41476b3b82b270e7d1cae2f7b953:
48 malformed artifact/metadata/checksum controls refused, valid
fixture accepted before and after each mutation. The fixture payloads
are small synthetic files; it is not an execution of the actual GitHub
publication API, a current-commit dual-platform build, or a release.
