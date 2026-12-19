#!/bin/sh
# Run inside an empty scratch directory. Pass absolute paths to four inputs.
set -eu
nex=$1; score=$2; rust=$3; fused=$4
export NEX_NO_UPDATE=1 GOMAXPROCS=1
uname -sm
sha256sum "$nex" "$score" "$rust" "$fused"
"$nex" run "$score" 1 0
mv nex.wav bus.wav
"$nex" run "$score" 1 1
cmp nex.wav bus.wav
tail -c +45 bus.wav > bus.pcm
"$rust" 1
cmp ref.pcm bus.pcm
"$fused" 1
cmp ref.pcm bus.pcm
sha256sum bus.pcm
# Rotate the first implementation. Collect separate warm and steady measurements.
for i in 1 2 3 4 5 6; do
  case $i in
    1|4) order="bus rust fused" ;;
    2|5) order="rust fused bus" ;;
    3|6) order="fused bus rust" ;;
  esac
  for kind in $order; do
    case $kind in
      bus) "$nex" run "$score" 11 0 > "bus$i" ;;
      rust) "$rust" 11 > "rust$i" ;;
      fused) "$fused" 11 > "fused$i" ;;
    esac
  done
  "$nex" run "$score" 4 1 > "serial$i"
done
