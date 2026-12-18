#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
dest=${1:?supply a new absolute directory}
case "$dest" in /*) ;; *) exit 2;; esac
case "${2-full}" in full|atelier) ;; *) exit 2;; esac
mkdir "$dest"
export CGO_ENABLED=0 GOPROXY=off GOTOOLCHAIN=local
build() {
  GOOS=$1 GOARCH=$2 go build -tags nexoffline -trimpath -buildvcs=false -ldflags='-s -w' -o "$dest/$3" ./cmd/nex
}
build wasip1 wasm nex.wasm
build linux amd64 nex-linux-amd64
build linux arm64 nex-linux-arm64
cp tools/portable/sfumato.sh tools/portable/SFUMATO.md tools/portable/compose.sh tools/portable/atelier.sh tools/portable/ATELIER.md tools/portable/nex tools/portable/nex.mjs LICENSE NOTICE "$dest/"
cp "$(go env GOROOT)/LICENSE" "$dest/LICENSE-Go"
cp "$(go env GOROOT)/PATENTS" "$dest/PATENTS-Go"
mkdir -p "$dest/examples/creator" "$dest/docs"
cp examples/creator/sfumato.nex examples/creator/bloom.nex examples/creator/orrery.nex examples/creator/atelier.nex "$dest/examples/creator/"
if [ "${2-full}" = atelier ]; then
  mkdir "$dest/lib"
  cp lib/atelier.nex lib/atelier_brief.nex lib/iris_brief.nex "$dest/lib/"
  exit 0
fi
cp tools/portable/demo.sh tools/portable/iris.sh tools/portable/direct.sh tools/portable/david.sh tools/portable/DAVID.md tools/portable/orbit.sh tools/portable/ORBIT.md "$dest/"
cp -R lib "$dest/"
mkdir "$dest/assets"
cp assets/david.nxm "$dest/assets/"
cp examples/creator/david.nex examples/creator/orbit.nex examples/creator/director.nex examples/creator/iris.nex examples/creator/eclipse.nex examples/creator/tideglass*.nex examples/creator/transit.nex "$dest/examples/creator/"
cp docs/STUDIO.md "$dest/docs/"
cp tools/portable/START.md "$dest/"
