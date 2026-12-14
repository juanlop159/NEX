"""IMAGE-specific native NEX VM conformance; independent numerical oracles.

No automatic golden updates. Historical corpus remains exact. Unlike the
generic no-argument corpus, these tests must provide real binary fixtures and
selectors and require successful inference, not merely equal error messages.
"""
import math
import pathlib
import subprocess
import sys
import tempfile

import image_foundation_check as lab
import vision_native_check
import weights_check
import transformer_check
import memory_compute_check
import conditioning_check
import latent_decoder_check
import generative_check
import taesd_kernels_check
import weight_ranges_check
import range_weights_check
import range_matmul_check
import tensor_gemm_check
import tensor_conv3_check
import tensor_mha_check
import tensor_cache_check
import online_attention_check
import tensor_widen_check
import conv_tiles_check
import byte_bpe_check
import text_encoder_check
import text_conditioned_check
import bert_gelu_check
import wordpiece_check
import ddpm_check
import unet_ops_check
import unet_spatial_check
import tensor_down2_check
import tensor_crows_check
import tensor_gsilu_check
import stream_decoder_check
import adaptive_flow_check
import motion_transport_check
import rain_transport_check
import address_noise_check
import multiscale_check
import sparse_multiscale_check
import sparse_edit_check
import activation_plan_check
import tensor_graph_check
import incremental_canvas_check
import dirty_propagation_check
import tensor_csel_check
import packed_conv_check
import conv_session_check
import conv_chain_check
import pixel_conv_session_check
import tensor_memory_check
import incremental_graph_check
import creator_noise_check
import camera_plane_check
import creator_stream_sample_check
import depth_project_check
import depth_repair_check
import harmonic_fill_check
import masked_diffusion_check
import clip_text_check
import sd_schedule_check
import sd_transformer_check
import sd_resnet_check
import sd_unet_check
import sd_sampler_check
import clip_tokenizer_check
import sd_kv_cache_check
import sd_downsample_check
import oi_linear_check
import sd_geglu_rows_check
import sd_plan_check
import sd_cache_opt_check
import sd_journey_check
import taesd_extended_check
import sd_conv_gemm_check
import sd_linear_shared_check

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROGRAMS={
    "examples/image_lab.nex", "tests/image_foundation.nex", "tests/image_invalid.nex",
    "tests/video_model.nex", "tests/weights.nex", "tests/transformer.nex",
    "tests/memory_compute.nex", "tests/conditioning.nex", "tests/latent_decoder.nex", "tests/generative.nex", "tests/taesd_primitives.nex", "tests/taesd_kernels.nex", "tests/weight_ranges.nex", "tests/range_weights.nex", "tests/range_matmul.nex", "tests/tensor_gemm.nex", "tests/tensor_conv3.nex", "tests/tensor_mha.nex", "tests/tensor_cache.nex", "tests/online_attention.nex", "tests/tensor_widen.nex", "tests/conv_tiles.nex", "tests/byte_bpe.nex", "tests/text_encoder.nex", "tests/text_conditioned.nex", "tests/bert_gelu.nex", "tests/wordpiece.nex", "tests/ddpm.nex", "tests/unet_ops.nex", "tests/unet_spatial.nex", "tests/tensor_down2.nex", "tests/tensor_crows.nex", "tests/tensor_gsilu.nex", "tests/stream_decoder.nex", "tests/adaptive_flow.nex", "tests/motion_transport.nex", "tests/rain_transport.nex", "tests/address_noise.nex", "tests/multiscale.nex", "tests/sparse_multiscale.nex", "tests/sparse_edit.nex", "tests/activation_plan.nex", "tests/tensor_graph.nex", "tests/incremental_canvas.nex", "tests/dirty_propagation.nex", "tests/tensor_csel.nex", "tests/packed_conv.nex", "tests/conv_session.nex", "tests/conv_chain.nex", "tests/pixel_conv_session.nex", "tests/tensor_memory.nex", "tests/incremental_graph.nex",
    "tests/pixel_saturated_support.nex", "tests/incremental_graph_budget.nex", "tests/incremental_graph_live.nex", "tests/incremental_graph_local.nex", "tests/incremental_graph_calibrated.nex", "tests/incremental_graph_grouped.nex", "tests/recompute_plan.nex", "tests/incremental_graph_norm_calibrated.nex", "tests/recompute_astar.nex", "tests/recompute_hybrid.nex", "tests/recompute_generated.nex", "tests/creator_noise.nex", "tests/camera_plane.nex", "tests/creator_stream_sample.nex", "tests/depth_project.nex", "tests/depth_repair.nex", "tests/harmonic_fill.nex", "tests/masked_diffusion.nex", "tests/clip_text.nex", "tests/sd_schedule.nex", "tests/sd_transformer.nex", "tests/sd_resnet.nex", "tests/sd_unet.nex", "tests/sd_sampler.nex", "tests/clip_tokenizer.nex", "tests/sd_kv_cache.nex", "tests/sd_downsample.nex", "tests/oi_linear.nex", "tests/sd_geglu_rows.nex", "tests/sd_plan.nex", "tests/sd_cache_opt.nex", "tests/sd_journey.nex", "tests/taesd_extended.nex", "tests/sd_conv_gemm.nex", "tests/sd_linear_shared.nex",
}

CHECKS=(
    weights_check, transformer_check, memory_compute_check,
    conditioning_check, latent_decoder_check, generative_check,
    taesd_kernels_check, weight_ranges_check, range_weights_check,
    range_matmul_check, tensor_gemm_check, tensor_conv3_check,
    tensor_mha_check, tensor_cache_check, online_attention_check,
    tensor_widen_check, conv_tiles_check, byte_bpe_check,
    text_encoder_check, text_conditioned_check, bert_gelu_check,
    wordpiece_check, ddpm_check, unet_ops_check,
    unet_spatial_check, tensor_down2_check, tensor_crows_check,
    tensor_gsilu_check, stream_decoder_check, adaptive_flow_check,
    motion_transport_check, rain_transport_check, address_noise_check,
    multiscale_check, sparse_multiscale_check, sparse_edit_check,
    activation_plan_check, tensor_graph_check, incremental_canvas_check,
    dirty_propagation_check, tensor_csel_check, packed_conv_check,
    conv_session_check, conv_chain_check, pixel_conv_session_check,
    tensor_memory_check, incremental_graph_check, creator_noise_check,
    camera_plane_check, creator_stream_sample_check, depth_project_check,
    depth_repair_check, harmonic_fill_check, masked_diffusion_check,
    clip_text_check, sd_schedule_check, sd_transformer_check,
    sd_resnet_check, sd_unet_check, sd_sampler_check,
    clip_tokenizer_check, sd_kv_cache_check, sd_downsample_check,
    oi_linear_check, sd_geglu_rows_check, sd_plan_check,
    sd_cache_opt_check, sd_journey_check, taesd_extended_check,
    sd_conv_gemm_check, sd_linear_shared_check, vision_native_check,
)

def check(command, png_pixels, progress=None):
    command=list(map(str,command))
    if progress: progress("image_foundation_and_pixels",False)
    with tempfile.TemporaryDirectory() as tmp:
        work=pathlib.Path(tmp)
        def invoke(rel,*args):
            return subprocess.run(command+[str(ROOT/rel),*map(str,args)],cwd=work,
                                  capture_output=True,text=True,timeout=300)
        for name,marker in (
            ("image_foundation","PASS tensor and diffusion reference"),
            ("video_model","PASS spatiotemporal patch layout and flow integration"),
            ("taesd_primitives","PASS TAESD layout and activation contracts"),
            ("image_invalid","PASS invalid-input fixture compiles"),
        ):
            r=invoke("tests/"+name+".nex",*([0] if name=="image_invalid" else []))
            assert r.returncode==0 and r.stdout.strip()==marker,(name,r.returncode,r.stdout,r.stderr)
        for i in range(1,10):
            r=invoke("tests/image_invalid.nex",i)
            assert r.returncode==1 and "assert" in r.stderr.lower(),(i,r.returncode,r.stdout,r.stderr)
        r=invoke("examples/image_lab.nex")
        assert r.returncode==0 and "PASS learned synthetic image experiment" in r.stdout,(r.returncode,r.stdout,r.stderr)
        lines=r.stdout.splitlines()
        got=[float(lines[lines.index(k)+1]) for k in ("held-out class 0 MSE","held-out class 1 MSE","wrong-class MSE")]
        assert all(math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-8) for a,b in zip(got,lab.expected())),got
        w,h,rgb=png_pixels((work/"image-lab.png").read_bytes())
        assert (w,h)==(256,128)
        samples=[lab.sample(lab.model(k),2026) for k in range(2)]
        expected=bytearray()
        for y in range(h):
            for x in range(w):
                value=samples[x//128][(y//16)*8+(x//16)%8]
                pixel=math.floor(127.5*(1+value)+.5)
                expected.extend((pixel,pixel,pixel))
        assert rgb==expected,"native learned-image pixels differ from independent oracle"
    if progress: progress("image_foundation_and_pixels",True)
    # The fixture generators and numerical oracles are the same independent
    # references used against the hosted fast and reference paths.
    for module in CHECKS:
        if progress: progress(module.__name__,False)
        module.main(command=command)
        if progress: progress(module.__name__,True)
    print("PASS IMAGE suite: real checkpoint fixtures, learned image pixels and numerical contracts")
