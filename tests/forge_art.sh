#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
case "$(uname -s):$(uname -m)" in Darwin:arm64) BIN="$ROOT/bin/nex-darwin-arm64";; Linux:x86_64) BIN="$ROOT/bin/nex-linux-amd64";; *) exit 1;; esac
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT HUP INT TERM
cd "$TMP"
"$BIN" run "$ROOT/examples/forge.nex" > result.txt
mv forge.svg first.svg
"$BIN" run "$ROOT/examples/forge.nex" > second.txt
cmp first.svg forge.svg
cmp result.txt second.txt
if [ "$(uname -s)" = Linux ]; then cmp forge.svg "$ROOT/assets/forge.svg"; fi
cmp "$ROOT/assets/forge.svg" "$ROOT/assets/forge-graphite.svg"
python3 - <<'PY'
import xml.etree.ElementTree as ET
r=ET.parse("forge.svg").getroot()
ns="{http://www.w3.org/2000/svg}"
g=next(x for x in r if x.get("id")=="call-graph")
assert len(g.findall(ns+"path"))==2288
assert len(g.findall(ns+"circle"))==1152
assert open("result.txt").read().splitlines()[-2:]==["2296","89"]
assert [x.get("id") for x in r.find(ns+"defs")][:3]==["paper","hatch","fine"]
assert len([x for x in r.iter(ns+"rect") if x.get("width")=="25"])==11
assert not list(r.iter(ns+"image"))
print("PASS deterministic FORGE artwork and recursive graph structure")
PY
