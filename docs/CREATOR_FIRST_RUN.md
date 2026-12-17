# Creator first run / Primera prueba de Creator

This source-checkout smoke is deliberately small and uses no neural model
weights, credentials, or network service. It does not install or update
NEX. It produces a procedural Aurora PNG, a six-frame motion-graphics
clip, a silent PCM audio track and an MJPEG/PCM AVI. It is not a
text-to-image or text-to-video model, and does not measure learned quality.

## Run with a matching executable

Use a reviewed checkout and an executable built and verified from the
same revision. The source currently declares 0.0.18; that number alone
does not prove an official downloadable 0.0.18 release exists. Consult
[releases](https://github.com/juanlop159/NEX/releases) for published
versions, and [release security](RELEASE.md) for signing and verification.
A previous executable may not support the current source. CI artifacts
are development evidence, not signed releases. Do not disable Gatekeeper.

From the repository root, on Apple Silicon or Linux x86-64:

```sh
# Maintainers: source build requires Go; running a verified binary does not.
sh build.sh
# macOS ARM64:
sh tools/creator-first-run.sh "$PWD/bin/nex-darwin-arm64" "$HOME/nex-first-run"
# Linux x86-64 (instead):
sh tools/creator-first-run.sh "$PWD/bin/nex-linux-amd64" "$HOME/nex-first-run"
```

The output directory must not exist. The script refuses to overwrite
existing directories and stops if a stage fails. Partial outputs are
retained for inspection. SUCCESS.txt is written only after all steps
complete. It is a smoke marker, not an independent binary validation.

Outputs: aurora.png (64x40), preview.png and six numbered 64x48 frames,
resonance.wav (0.5 seconds at 48kHz stereo), first-run.avi, preflight and
render manifests and version/numeric/image logs. The preview must be
byte-identical to frame_002.png. The independent test additionally
checks PNG geometry, nonstatic video, PCM and AVI packet structure:

```sh
python3 -Bu tests/creator_first_run_check.py /absolute/path/to/nex
```

CI is configured to produce downloadable, SHA-256-listed evidence with
the exact source commit after successful tests on both supported runner
types. Check the actual run status; artifacts expire and may require
GitHub sign-in. They contain media evidence, not an installer.

## En español

Para probar Creator, utiliza una copia revisada del código y un binario
verificado de esa misma revisión. Ejecuta el comando de tu plataforma
en una carpeta de salida nueva. Obtendrás una imagen procedural, una
animación corta de seis fotogramas y un AVI con audio silencioso. No
necesitas descargar pesos de modelos ni dar acceso a cuentas externas.

La versión del código fuente no equivale a una versión publicada.
No instales binarios experimentales sin verificar y no desactives las
protecciones del sistema. Las funciones neuronales avanzadas se validan
por separado: este ejemplo no certifica generación realista por texto
ni equivalencia con servicios comerciales de imágenes y video.

## Installed-package regression

The first Linux archive trial (previously audited runtime 0.0.18,
artifact 16726717902, binary SHA-256
63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854)
generated Aurora but failed on the historical artwork font import.
The same stroke font is now in lib/stroke_font.nex, byte-identical
to original Git blob ea3cf9375885072df374fca6dab752c44b404494.
The original art path remains a compatibility import.

With the corrected library and exact first-run fixture/launcher
and test blobs, the extracted Linux package generated all media
in 0.80 s. The independent PNG geometry, changing frames, preview
parity, PCM, AVI packet and no-overwrite test passed. Installation
into a fresh HOME with a Go-free PATH and no installed art/ tree
also passed the complete first-run check.

This is actual author-side execution with an earlier audited
binary, not full CI of the new candidate. Apple Silicon and
exact-source package CI remain required. The PNG and AVI SHA-256:
- aurora.png: 8df578412de095f5aa79b14cfa995f9270d328f8e561275dc4212b1853dc2deb
- first-run.avi: bceb47ed3a797ca175eca3aa6c04aaddf9e3522fb350d5935aed2bab7f11dc62

No pretrained inference or signed release is claimed.

## Exact integration candidate and evidence verification

The Creator branch incorporates main 2a9c46a45b777f72578f7f5f9a96785dc0e9b400 via merge e1f59d812f600e7ead8763bd66e9e6f824f8e27b. A three-tree comparison verified all 940 leaf entries against the exact union, including modes; main changed only bootstrap/bootstrap.sh, tests/bootstrap_native.py and tests/bootstrap_paths_check.py relative to 9c778a7b44fd97f34d6505a7436544a9f529271c, disjoint from the fourteen Creator paths. No main ref or publication marker changed. Earlier runtime evidence does not establish conformance of this updated candidate.

The focused CI now independently checks the exact generated downloadable media directory before packaging it, in addition to checking a separate invocation and no-overwrite behavior. To repeat the existing structural checks on extracted evidence without invoking NEX:

    python3 -Bu tests/creator_first_run_check.py --verify-existing /absolute/extracted-media-directory

The artifact includes source-sha.txt, compiler-sha256.txt, and SHA256SUMS. Compare the source and binary digests to the reviewed run; these are provenance records, not signatures. The existing PNG header/geometry, preview parity, nonstatic frame, silent PCM and AVI packet checks are retained. They are not a full image/video decoder or a quality benchmark. The general conformance workflow also runs the bootstrap path regression before expensive native compilation. Exact-head Linux and Apple Silicon first-run and conformance gates remain required. No native test was run by the author on this updated candidate.
