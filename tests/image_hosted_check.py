#!/usr/bin/env python3
"""Explicit process-level IMAGE fixtures, not historical no-argument goldens.
These oracles exercise hosted subprocesses and persistence, not the native VM.
Keep their registration separate from the native IMAGE registry."""
import pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
ORACLES={
    "sd_extended_check.py": ("tests/sd_extended.nex",),
    "sd_journey_resume_check.py": ("tests/sd_journey_snapshot.nex",),
    "sd_resume_step_check.py": ("tests/sd_resume_step.nex",),
    "sd15_camera_path_check.py": ("tests/camera_path_probe.nex",),
    "sd15_camera_subpixel_check.py": ("tests/camera_subpixel_probe.nex",),
    "sd15_guidance_curve_check.py": ("tests/sd_guidance_curve_probe.nex",),
    "sd15_conditioning_path_check.py": ("tests/sd_conditioning_path_probe.nex",),
    "sd15_sequence_audio_check.py": ("tests/sd_sequence_audio_fixture.nex",),
    "sd15_audio_body_check.py": ("tests/audio_body_probe.nex",),
    "audio_orthotropic_check.py": ("tests/audio_orthotropic_probe.nex",),
    "audio_coupled_check.py": ("tests/audio_coupled_probe.nex",),
    "audio_network_check.py": ("tests/audio_network_probe.nex",),
    "audio_forced_network_check.py": ("tests/audio_forced_network_probe.nex",),
    "audio_hammer_check.py": ("tests/audio_hammer_probe.nex",),
    "audio_hammer_visco_check.py": ("tests/audio_hammer_visco_probe.nex",),
    "audio_bow_check.py": ("tests/audio_bow_probe.nex",),
    "audio_bow_bristle_check.py": ("tests/audio_bow_bristle_probe.nex",),
    "audio_string_grid_check.py": ("tests/audio_string_grid_probe.nex",),
    "audio_string_force_check.py": ("tests/audio_string_force_probe.nex",),
    "audio_string_bridge_check.py": ("tests/audio_string_bridge_probe.nex",),
    "audio_string_hammer_check.py": ("tests/audio_string_hammer_probe.nex",),
    "audio_string_bow_check.py": ("tests/audio_string_bow_probe.nex",),
    "audio_string_bristle_check.py": ("tests/audio_string_bristle_probe.nex",),
    "audio_string_stiff_check.py": ("tests/audio_string_stiff_probe.nex",),
    "sd15_audio_tempo_check.py": ("tests/audio_tempo_probe.nex",),
}
PROGRAMS={path for fixtures in ORACLES.values() for path in fixtures}
ADDITIONAL_ORACLES=("sd_resume_16_check.py","sd_resume_cfg_check.py","sd15_prompt_input_check.py","sd_resume_plan_check.py","sd15_state_location_check.py","sd_cut_schedule_check.py","sd15_adaptive_cuts_check.py","sd_snapshot_compact_check.py","sd_adaptive_trajectory_check.py","sd_kernel_ledger_check.py","sd_kernel_timing_check.py","sd15_camera_plan_check.py","sd15_audio_score_check.py","audio_hammer_sequence_check.py","audio_bow_render_check.py","audio_bow_bristle_render_check.py","audio_string_modes_check.py","audio_string_render_check.py","audio_string_bridge_render_check.py","audio_string_hammer_render_check.py","audio_string_bowed_render_check.py","audio_string_sequence_check.py")
def check_registration(native_programs,programs):
    assert PROGRAMS.isdisjoint(native_programs),"hosted/native fixture overlap"
    assert PROGRAMS<=set(programs),"missing hosted IMAGE fixture"
    assert sum(map(len,ORACLES.values()))==len(PROGRAMS),"duplicate hosted fixture"
    for oracle,fixtures in ORACLES.items():
        source=(ROOT/"tests"/oracle).read_text()
        for fixture in fixtures:
            assert pathlib.Path(fixture).name in source,(oracle,fixture)
    assert 'tests/image_hosted_check.py' in (ROOT/"test.sh").read_text()
def check(exe,progress=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(exe).resolve()
    for oracle in (*ORACLES,*ADDITIONAL_ORACLES):
        if progress: progress(oracle,False)
        p=subprocess.run([sys.executable,"-u",str(ROOT/"tests"/oracle),str(exe)],capture_output=True,text=True)
        print(p.stdout,end="")
        if p.stderr: print(p.stderr,file=sys.stderr,end="")
        assert p.returncode==0,(oracle,p.returncode)
        if progress: progress(oracle,True)
    print(f"PASS hosted IMAGE process-level oracles ({len(ORACLES)+len(ADDITIONAL_ORACLES)})")
if __name__=="__main__": check(sys.argv[1])
