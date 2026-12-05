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
# Independent traversal, not the NEX atdepth recurrence.
depths=[0]*11
terminals=[0,0]
stack=[(11,0)]
while stack:
    n,d=stack.pop()
    depths[d]+=1
    if n<=1: terminals[n]+=1
    else: stack.extend([(n-1,d+1),(n-2,d+1)])
assert sum(depths)==287
assert 8*sum(terminals)==len(g.findall(ns+"circle"))
assert 8*(sum(depths)-1)==len(g.findall(ns+"path"))
profile=next(x for x in r.iter(ns+"g") if len([y for y in x.findall(ns+"rect") if y.get("width")=="25"])==11)
bars=profile.findall(ns+"rect")
labels=profile.findall(ns+"text")
assert len(labels)==22
for i,(bar,n) in enumerate(zip(bars,depths)):
    assert int(bar.get("x"))==110+46*i
    assert int(bar.get("height"))==int(n*1.1+0.5)
    assert int(bar.get("y"))==int(720-n*1.1+0.5)
    assert labels[2*i].text==str(n)
    assert labels[2*i+1].text==str(i)
# F(11) = number of F(1) terminal calls.
assert terminals[1]==89
assert any(x.text==str(terminals[1]) for x in r.iter(ns+"text"))
assert not list(r.iter(ns+"image"))
print("PASS deterministic FORGE artwork and recursive graph structure")
PY
