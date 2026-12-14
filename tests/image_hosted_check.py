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
}
PROGRAMS={path for fixtures in ORACLES.values() for path in fixtures}
ADDITIONAL_ORACLES=("sd_resume_16_check.py","sd_resume_cfg_check.py","sd15_prompt_input_check.py","sd_resume_plan_check.py","sd15_state_location_check.py","sd_cut_schedule_check.py","sd15_adaptive_cuts_check.py","sd_snapshot_compact_check.py","sd_adaptive_trajectory_check.py","sd_kernel_ledger_check.py","sd_kernel_timing_check.py","semantic_scene_check.py","semantic_scene_edit_check.py","mesh_render_check.py","mesh_rotation_check.py","mesh_bounce_check.py","mesh_history_check.py","procedural_primitive_check.py","procedural_texture_check.py","procedural_mesh_check.py","film_composite_check.py","film_mask_check.py","film_repair_check.py","film_finish_check.py","original_field_check.py","rig_scene_check.py","conditional_flow_check.py","st_operator_check.py","st_refine_check.py","ca_operator_check.py","ca_render_check.py","ca_edit_check.py","ca_adam_check.py","ca_resume_check.py","ro_check.py","ro_render_check.py","rm_check.py","rm_adapter_check.py","rm_benchmark_check.py","ra_check.py","ra_scene_check.py","rc_check.py","mesh_transfer_check.py","mesh_transfer_bridge_check.py","texture_memory_check.py","texture_fixture_check.py","texture_gate_check.py","texture_gate_optimizer_check.py","texture_field_check.py","material_field_check.py","material_field_mesh_check.py","material_capture_check.py","material_patches_check.py","material_patch_import_check.py")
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
