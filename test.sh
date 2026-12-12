#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case "$(uname -s):$(uname -m)" in Darwin:arm64) BIN="$ROOT/bin/nex-darwin-arm64";; Linux:x86_64) BIN="$ROOT/bin/nex-linux-amd64";; *) exit 1;; esac
OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT HUP INT TERM
cd "$OUT"
"$BIN" > usage.txt
for flag in help --help -h; do
  "$BIN" "$flag" > help.txt
  cmp usage.txt help.txt
done
grep -F "self-build-ref" usage.txt >/dev/null
echo "PASS CLI help aliases"
"$BIN" run "$ROOT/tests/core.nex"
"$BIN" interpret "$ROOT/tests/core.nex"
"$BIN" run "$ROOT/tests/advanced.nex"
"$BIN" interpret "$ROOT/tests/advanced.nex"
"$BIN" self-build "$ROOT/core/main.nex" -o self.nxb
cmp self.nxb "$ROOT/cmd/nex/core.json"
"$BIN" self-build-ref "$ROOT/core/main.nex" -o self-ref.nxb
cmp self.nxb self-ref.nxb
echo 'PASS self-host fixed point (native and NEX reference VM)'
"$BIN" build "$ROOT/tests/fold.nex" -o folded.nxb
[ "$("$BIN" exec folded.nxb)" = 14 ]
[ "$("$BIN" interpret-bc folded.nxb)" = 14 ]
echo 'PASS constant folding execution'
"$BIN" run "$ROOT/examples/aurora.nex" 32 20
mv aurora.png aurora-fast.png
"$BIN" interpret "$ROOT/examples/aurora.nex" 32 20
cmp aurora.png aurora-fast.png
echo 'PASS aurora native/reference pixel bytes identical' 
"$BIN" run "$ROOT/tests/graphics_equivalence.nex"
for t in studio studio2 studio3 studio_lib studio_text studio_audio studio_analysis studio_react studio_legible studio_color studio_key studio_key_lib music score studio_voice score_render listen studio_fx space2 vector timeline; do
  "$BIN" run "$ROOT/tests/$t.nex"
done
echo 'PASS studio kernels and library agree with their NEX references'
if command -v python3 >/dev/null 2>&1; then python3 "$ROOT/tests/creator_check.py" "$BIN"; python3 "$ROOT/tests/creator_camera_check.py" "$BIN"; python3 "$ROOT/tests/creator_depth_check.py" "$BIN"; python3 "$ROOT/tests/creator_inpaint_check.py" "$BIN"; python3 "$ROOT/tests/creator_sd15_check.py" "$BIN"; python3 "$ROOT/tests/creator_sd15_transition_check.py" "$BIN"; python3 "$ROOT/tests/sd15_sequence_resume_check.py" "$BIN"; python3 "$ROOT/tests/sd15_render_profile_check.py"; python3 "$ROOT/tests/sd15_linear_render_ab_check.py"; python3 "$ROOT/tests/render_process_check.py"; python3 "$ROOT/tests/qa_progress_check.py"; python3 "$ROOT/tests/sd15_batch_audit_check.py"; python3 "$ROOT/tests/sd15_batch_kv_ab_check.py"; python3 "$ROOT/tests/sd15_batch_evidence_check.py"; fi
"$BIN" run "$ROOT/tests/image_foundation.nex" > image-fast.txt
"$BIN" interpret "$ROOT/tests/image_foundation.nex" > image-ref.txt
cmp image-fast.txt image-ref.txt
cat image-fast.txt
"$BIN" run "$ROOT/examples/image_lab.nex" > image-lab.txt
cat image-lab.txt
[ -s image-lab.png ]
if command -v python3 >/dev/null 2>&1; then
  python3 "$ROOT/tests/image_foundation_check.py" image-lab.txt image-lab.png
fi
for mode in run interpret; do
  "$BIN" "$mode" "$ROOT/tests/image_invalid.nex" 0
  for case_id in 1 2 3 4 5 6 7 8 9; do
    if "$BIN" "$mode" "$ROOT/tests/image_invalid.nex" "$case_id"; then
      echo "FAIL image invalid case $case_id in $mode" >&2; exit 1
    fi
  done
done
echo 'PASS image invalid-input refusals'
"$BIN" run "$ROOT/tests/video_model.nex" > video-fast.txt
"$BIN" interpret "$ROOT/tests/video_model.nex" > video-ref.txt
cmp video-fast.txt video-ref.txt
cat video-fast.txt
if command -v python3 >/dev/null 2>&1; then
  python3 "$ROOT/tests/weights_check.py" "$BIN"
  python3 "$ROOT/tests/transformer_check.py" "$BIN"
  python3 "$ROOT/tests/memory_compute_check.py" "$BIN"
  python3 "$ROOT/tests/conditioning_check.py" "$BIN"
  python3 "$ROOT/tests/latent_decoder_check.py" "$BIN"
  python3 "$ROOT/tests/generative_check.py" "$BIN"
  "$BIN" run "$ROOT/tests/taesd_primitives.nex"
  "$BIN" interpret "$ROOT/tests/taesd_primitives.nex"
  python3 "$ROOT/tests/taesd_kernels_check.py" "$BIN"
  python3 "$ROOT/tests/taesd_extended_check.py" "$BIN"
  python3 "$ROOT/tests/weight_ranges_check.py" "$BIN"
  python3 "$ROOT/tests/range_weights_check.py" "$BIN"
  python3 "$ROOT/tests/range_matmul_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_gemm_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_conv3_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_mha_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_cache_check.py" "$BIN"
  python3 "$ROOT/tests/online_attention_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_widen_check.py" "$BIN"
  python3 "$ROOT/tests/conv_tiles_check.py" "$BIN"
  python3 "$ROOT/tests/byte_bpe_check.py" "$BIN"
  python3 "$ROOT/tests/text_encoder_check.py" "$BIN"
  python3 "$ROOT/tests/text_conditioned_check.py" "$BIN"
  python3 "$ROOT/tests/bert_gelu_check.py" "$BIN"
  python3 "$ROOT/tests/wordpiece_check.py" "$BIN"
  python3 "$ROOT/tests/ddpm_check.py" "$BIN"
  python3 "$ROOT/tests/unet_ops_check.py" "$BIN"
  python3 "$ROOT/tests/unet_spatial_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_down2_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_crows_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_gsilu_check.py" "$BIN"
  python3 "$ROOT/tests/stream_decoder_check.py" "$BIN"
  python3 "$ROOT/tests/adaptive_flow_check.py" "$BIN"
  python3 "$ROOT/tests/motion_transport_check.py" "$BIN"
  python3 "$ROOT/tests/rain_transport_check.py" "$BIN"
  python3 "$ROOT/tests/address_noise_check.py" "$BIN"
  python3 "$ROOT/tests/multiscale_check.py" "$BIN"
  python3 "$ROOT/tests/sparse_multiscale_check.py" "$BIN"
  python3 "$ROOT/tests/sparse_edit_check.py" "$BIN"
  python3 "$ROOT/tests/activation_plan_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_graph_check.py" "$BIN"
  python3 "$ROOT/tests/incremental_canvas_check.py" "$BIN"
  python3 "$ROOT/tests/dirty_propagation_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_csel_check.py" "$BIN"
  python3 "$ROOT/tests/packed_conv_check.py" "$BIN"
  python3 "$ROOT/tests/conv_session_check.py" "$BIN"
  python3 "$ROOT/tests/conv_chain_check.py" "$BIN"
  python3 "$ROOT/tests/pixel_conv_session_check.py" "$BIN"
  python3 "$ROOT/tests/tensor_memory_check.py" "$BIN"
  python3 "$ROOT/tests/incremental_graph_check.py" "$BIN"
  python3 "$ROOT/tests/creator_noise_check.py" "$BIN"
  python3 "$ROOT/tests/camera_plane_check.py" "$BIN"
  python3 "$ROOT/tests/creator_stream_sample_check.py" "$BIN"
  python3 "$ROOT/tests/depth_project_check.py" "$BIN"
  python3 "$ROOT/tests/depth_repair_check.py" "$BIN"
  python3 "$ROOT/tests/harmonic_fill_check.py" "$BIN"
  python3 "$ROOT/tests/masked_diffusion_check.py" "$BIN"
  python3 "$ROOT/tests/clip_text_check.py" "$BIN"
  python3 "$ROOT/tests/sd_schedule_check.py" "$BIN"
  python3 "$ROOT/tests/sd_transformer_check.py" "$BIN"
  python3 "$ROOT/tests/sd_resnet_check.py" "$BIN"
  python3 "$ROOT/tests/sd_conv_gemm_check.py" "$BIN"
  python3 "$ROOT/tests/sd_linear_shared_check.py" "$BIN"
  python3 "$ROOT/tests/sd_unet_check.py" "$BIN"
  python3 "$ROOT/tests/sd_sampler_check.py" "$BIN"
  python3 "$ROOT/tests/clip_tokenizer_check.py" "$BIN"
  python3 "$ROOT/tests/sd_kv_cache_check.py" "$BIN"
  python3 "$ROOT/tests/sd_downsample_check.py" "$BIN"
  python3 "$ROOT/tests/oi_linear_check.py" "$BIN"
  python3 "$ROOT/tests/sd_geglu_rows_check.py" "$BIN"
  python3 "$ROOT/tests/sd_plan_check.py" "$BIN"
  python3 "$ROOT/tests/sd_cache_opt_check.py" "$BIN"
  python3 "$ROOT/tests/sd_journey_check.py" "$BIN"
  python3 "$ROOT/tests/creator_sd15_plan_check.py" "$BIN"
  python3 "$ROOT/tests/image_hosted_check.py" "$BIN"
  python3 "$ROOT/tests/sd_unet_profile_check.py" "$BIN"
fi
"$BIN" run "$ROOT/examples/graphics.nex"
"$BIN" build "$ROOT/examples/graphics.nex" -o graphics.nxb
mv graphics.png reference.png
"$BIN" exec graphics.nxb
cmp graphics.png reference.png
"$BIN" run "$ROOT/examples/physics.nex"
"$BIN" run "$ROOT/examples/intelligence.nex"
for name in bad_index bad_call bad_scope; do
  if "$BIN" run "$ROOT/tests/$name.nex"; then echo "FAIL: $name" >&2; exit 1; fi
  echo "PASS rejected $name"
done
"$BIN" run "$ROOT/tests/cinema.nex"
"$BIN" run "$ROOT/examples/cinema.nex" 32 24 3
"$BIN" movie . 24 3 test.avi
[ "$(head -c 4 test.avi)" = RIFF ]
if "$BIN" movie . 24 3601 toolong.avi 2>/dev/null; then echo 'movie accepted more than 3600 frames'; exit 1; fi
[ ! -e toolong.avi ]
echo 'PASS native AVI mux smoke test'
"$BIN" run "$ROOT/tests/physical.nex"
"$BIN" run "$ROOT/tests/option.nex" > option-fast.txt
"$BIN" interpret "$ROOT/tests/option.nex" > option-ref.txt
cmp option-fast.txt option-ref.txt
tail -1 option-fast.txt
"$BIN" run "$ROOT/tests/laws.nex" > laws-fast.txt
"$BIN" interpret "$ROOT/tests/laws.nex" > laws-ref.txt
cmp laws-fast.txt laws-ref.txt
tail -1 laws-fast.txt
"$BIN" run "$ROOT/tests/packages.nex" > packages-fast.txt
"$BIN" interpret "$ROOT/tests/packages.nex" > packages-ref.txt
cmp packages-fast.txt packages-ref.txt
tail -1 packages-fast.txt
mkdir pkgproj && (cd pkgproj
  printf '{"name":"app","version":"1.0.0","deps":{"util":"^1.0.0"},"files":["a.nex"]}\n' > nex.pkg
  printf 'fn main() { print(1); }\n' > a.nex
  printf '{"packages":{"util":{"1.0.0":{"sha256":"%s","deps":{}},"1.1.0":{"sha256":"%s","deps":{}}}}}\n' "$(printf 1%.0s $(seq 64))" "$(printf 2%.0s $(seq 64))" > registry.json
  "$BIN" run "$ROOT/tools/nexpkg.nex" 0 && cp nex.lock first.lock && "$BIN" run "$ROOT/tools/nexpkg.nex" 0 && cmp nex.lock first.lock
  "$BIN" run "$ROOT/tools/nexpkg.nex" 1
  "$BIN" run "$ROOT/tools/nexpkg.nex" 2 > pack1.txt && "$BIN" run "$ROOT/tools/nexpkg.nex" 2 > pack2.txt && cmp pack1.txt pack2.txt
  sed 's/2222/9999/' first.lock > nex.lock
  if "$BIN" run "$ROOT/tools/nexpkg.nex" 1 2> tamper.txt; then echo "FAIL: tampered lock accepted" >&2; exit 1; fi
  grep -F "hash of util" tamper.txt > /dev/null )
echo 'PASS package tool: reproducible lock and archive, tampered lock refused'
"$BIN" run "$ROOT/tests/systems.nex" > systems-fast.txt
"$BIN" interpret "$ROOT/tests/systems.nex" > systems-ref.txt
cmp systems-fast.txt systems-ref.txt
cat systems-fast.txt
"$BIN" run "$ROOT/tests/homeostasis.nex" > homeostasis-fast.txt
"$BIN" interpret "$ROOT/tests/homeostasis.nex" > homeostasis-ref.txt
cmp homeostasis-fast.txt homeostasis-ref.txt
cat homeostasis-fast.txt
"$BIN" run "$ROOT/tests/recovery.nex" > recovery-fast.txt
"$BIN" interpret "$ROOT/tests/recovery.nex" > recovery-ref.txt
cmp recovery-fast.txt recovery-ref.txt
cat recovery-fast.txt
"$BIN" run "$ROOT/examples/planet.nex" 32 24 2
"$BIN" run "$ROOT/examples/glass.nex" 32 24 2
"$BIN" run "$ROOT/examples/optical_cinema.nex" 48 32 3 2 1
"$BIN" movie . 24 3 optical.avi
echo 'PASS PHYSIS smoke tests'
"$BIN" run "$ROOT/tests/matter_math.nex"
"$BIN" run "$ROOT/examples/web.nex"
[ -s index.html ]
echo 'PASS matter and web smoke tests'
"$BIN" build-raw "$ROOT/tests/semantic.nex" -o raw.nxb
"$BIN" build "$ROOT/tests/semantic.nex" -o opt.nxb
"$BIN" exec raw.nxb 100000 3 5 > raw.txt
"$BIN" exec opt.nxb 100000 3 5 > opt.txt
cmp raw.txt opt.txt
"$BIN" interpret-bc opt.nxb 1000 4 6 > opt-ref.txt
"$BIN" exec raw.nxb 1000 4 6 > raw-ref.txt
cmp opt-ref.txt raw-ref.txt
"$BIN" explain "$ROOT/tests/semantic.nex" | grep '2 semantic rewrites'
echo 'PASS semantic rewrites'
"$BIN" run "$ROOT/tests/i64.nex" > integer.txt
"$BIN" interpret "$ROOT/tests/i64.nex" > integer-ref.txt
cmp integer.txt integer-ref.txt
cat integer.txt
for expression in 'i64("9223372036854775807")+i64(1)' 'i64("-9223372036854775808")/i64(-1)' 'i64(1)/i64(0)' 'i64(1)+1' 'f64(i64("9007199254740993"))' 'i64(9007199254740993)'; do
 printf 'fn main() { print(%s); }\n' "$expression" > badint.nex
 for mode in run interpret; do
  if "$BIN" "$mode" badint.nex; then echo "FAIL invalid integer $expression" >&2; exit 1; fi
 done
done
echo 'PASS integer traps native/reference'
if command -v python3 >/dev/null 2>&1; then python3 "$ROOT/tests/sd15_sequence_prompt_check.py" --nex "$BIN"; fi
if command -v python3 >/dev/null 2>&1; then python3 "$ROOT/tests/sd15_audio_ab_check.py"; fi
echo 'PASS all tests'  
