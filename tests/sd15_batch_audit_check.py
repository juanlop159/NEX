"""No-weight independent audit grammar regression."""
import json
from sd15_batch_audit import parse_batch_audit,evaluated_indices
from sd15_camera_path import camera_manifest

def main():
    for pan,hold,expected in (([0,1],None,[0,1]),([0,-1],None,[0,1]),
                              ([0,0],None,[0]),([1,2],0,[0]),([0,2],None,[0,1,2])):
        job=dict(frames=3,pan=pan,reuse_identical=1)
        if hold is not None: job["hold_frame"]=hold
        assert evaluated_indices(job)==expected
    for reuse in (0,1):
        for crop in (False,True):
            job=dict(frames=3,kv_across_frames=reuse)
            if crop: job.update(pan=[0,1],reuse_identical=1)
            expected=[0,1] if crop else [0,1,2]
            manifest=dict(evaluated_frames=len(expected),unet_calls=2,sequence_unet_calls=2*len(expected))
            if reuse: manifest.update(planned_kv_pairs=16,planned_extra_avoided_kv_pairs=16*(len(expected)-1))
            lines=["NEX-BATCH-AUDIT/1"]
            for i in range(3):
                ran=int(i in expected); prior=16 if reuse and ran and i>0 else 0
                lines.append(f"FRAME {i} {ran} {prior} {16*ran}")
            total=16*(len(expected)-1) if reuse else 0
            lines.extend([f"TOTAL {len(expected)} {total}",json.dumps(manifest)])
            out=parse_batch_audit("\n".join(lines),job,manifest,16)
            assert out["extra_avoided_kv_pairs"]==total
            assert out["evaluated_frames"]==len(expected)
            for i,value in ((0,"BAD"),(1,"FRAME 0 1 1 16"),(2,"FRAME 0 1 0 16"),
                            (2,"FRAME 1 1 0 33"),(-2,"TOTAL 3 -1"),(-1,"{}")):
                bad=lines.copy(); bad[i]=value
                try: parse_batch_audit("\n".join(bad),job,manifest,16)
                except (AssertionError,ValueError,KeyError): pass
                else: raise AssertionError("bad audit accepted")
    job=dict(frames=5,camera_path_q8=[[0,0,0],[1,128,64],[2,0,0],[3,128,64],[4,0,0]],reuse_identical=2,kv_across_frames=1)
    manifest=dict(camera_manifest(job,0),evaluated_frames=2,unet_calls=2,sequence_unet_calls=4,
                  planned_kv_pairs=16,planned_extra_avoided_kv_pairs=16)
    lines=["NEX-BATCH-AUDIT/1","FRAME 0 1 0 16","FRAME 1 1 16 16","FRAME 2 0 0 0",
           "FRAME 3 0 0 0","FRAME 4 0 0 0","TOTAL 2 16",json.dumps(manifest)]
    assert parse_batch_audit("\n".join(lines),job,manifest)["extra_avoided_kv_pairs"]==16
    for bad in (dict(manifest,camera_source_frames=[0,1,2,1,0]),dict(manifest,world_width=99)):
        try: parse_batch_audit("\n".join(lines[:-1]+[json.dumps(bad)]),job,bad)
        except AssertionError: pass
        else: raise AssertionError("false camera evidence accepted")
    guided=dict(job,guidance=7.5,guidance_rescale_keys_q8=[[0,0],[1,128],[2,256],[3,128],[4,0]])
    manifest=dict(camera_manifest(guided,0),guidance_rescale_curve_q8=[0,128,256,128,0],
                  evaluated_frames=3,unet_calls=4,sequence_unet_calls=12,
                  planned_kv_pairs=32,planned_extra_avoided_kv_pairs=64)
    lines=["NEX-BATCH-AUDIT/1","FRAME 0 1 0 32","FRAME 1 1 32 32","FRAME 2 1 32 32",
           "FRAME 3 0 0 0","FRAME 4 0 0 0","TOTAL 3 64",json.dumps(manifest)]
    assert parse_batch_audit("\n".join(lines),guided,manifest)["evaluated_frames"]==3
    for bad in (dict(manifest,camera_source_frames=[0,1,0,1,0]),
                dict(manifest,guidance_rescale_curve_q8=[0,128,0,128,0]),
                dict(manifest,guidance_rescale_curve_q8=[False,128,256,128,0])):
        try: parse_batch_audit("\n".join(lines[:-1]+[json.dumps(bad)]),guided,manifest)
        except AssertionError: pass
        else: raise AssertionError("false guidance/crop evidence accepted")
    from sd15_conditioning_path import manifest_fields
    context_job=dict(frames=5,guidance=7.5,positive_ids=[1,2,3],negative_ids=[4,5],
                     positive_context_keys=[[0,[1,2,3]],[2,[7,8,9]],[4,[1,2,3]]],
                     camera_path_q8=[[0,0,0],[1,0,128],[2,0,0],[3,0,128],[4,0,0]],reuse_identical=2)
    context_sources=[0,1,2,3,0]
    manifest=dict(camera_manifest(context_job,0),**manifest_fields(context_job,context_sources,0,True),
                  fps=12,audio_samples_per_channel=20000,evaluated_frames=4,unet_calls=4,sequence_unet_calls=16)
    lines=["NEX-BATCH-AUDIT/1","FRAME 0 1 0 0","FRAME 1 1 0 0","FRAME 2 1 0 0",
           "FRAME 3 1 0 0","FRAME 4 0 0 0","TOTAL 4 0",json.dumps(manifest)]
    assert parse_batch_audit("\n".join(lines),context_job,manifest)["evaluated_frames"]==4
    for bad in (dict(manifest,camera_source_frames=[0,1,0,1,0]),
                dict(manifest,sequence_cold_clip_calls=8),dict(manifest,clip_calls=2),
                dict(manifest,positive_context_descriptors=[[False,0,0],*[list(x) for x in manifest["positive_context_descriptors"][1:]]])):
        try: parse_batch_audit("\n".join(lines[:-1]+[json.dumps(bad)]),context_job,bad)
        except AssertionError: pass
        else: raise AssertionError("false context evidence accepted")
    from sd15_sequence_audio import plan as audio_plan
    sounding=dict(context_job,audio_fps=12,audio_events=[[0,1000,440000,12000,0,0,1000,3,64,800]],
                  audio_room_taps=[[100,8192,1]])
    m=dict(manifest,**audio_plan(sounding))
    assert parse_batch_audit("\n".join(lines[:-1]+[json.dumps(m)]),sounding,m)["evaluated_frames"]==4
    for bad in (dict(m,audio_events=True),dict(m,audio_mode_samples=0),dict(m,audio_room_max_delay_samples=101)):
        try: parse_batch_audit("\n".join(lines[:-1]+[json.dumps(bad)]),sounding,bad)
        except AssertionError: pass
        else: raise AssertionError("false audio evidence accepted")
    musical=dict(context_job,audio_fps=12,audio_tempo_map=[[0,500000],[16,250000]],audio_ticks_per_beat=480,
                 audio_score=[[0,32,69,0,12000,0,100,2000,4,64,800]],
                 audio_plate_modes=[[600000,400000,5000,600,10000,3000,2,1,20000,8192,0]])
    m=dict(manifest,**audio_plan(musical))
    assert parse_batch_audit("\n".join(lines[:-1]+[json.dumps(m)]),musical,m)["evaluated_frames"]==4
    for bad in (dict(m,audio_tempo_map=[[0,500000],[16,250001]]),
                dict(m,audio_body_sample_pairs=0),dict(m,audio_body_resolved_modes=[[168455,20000,8192,0]]),
                dict(m,audio_resolved_events=[[0,1201,440000,12000,0,100,2000,4,64,800]])):
        try: parse_batch_audit("\n".join(lines[:-1]+[json.dumps(bad)]),musical,bad)
        except AssertionError: pass
        else: raise AssertionError("false musical/body evidence accepted")
    wood=[600000,400000,5000,450,12000,800,700,3000,2,1,20000,8192,0]
    orth=dict(musical); del orth["audio_plate_modes"]; orth["audio_orthotropic_modes"]=[wood]
    m=dict(manifest,**audio_plan(orth))
    assert m["audio_body_source"]=="ideal-orthotropic-plate/1"
    assert parse_batch_audit("\n".join(lines[:-1]+[json.dumps(m)]),orth,m)["evaluated_frames"]==4
    wrong=[row.copy() for row in m["audio_body_resolved_modes"]]; wrong[0][0]+=1
    for bad in (dict(m,audio_body_source="ideal-plate/1"),dict(m,audio_body_resolved_modes=wrong)):
        try: parse_batch_audit("\n".join(lines[:-1]+[json.dumps(bad)]),orth,bad)
        except AssertionError: pass
        else: raise AssertionError("false orthotropic material evidence accepted")
    print("PASS batch audit: 5 legacy crop plans, 10 valid ledgers, 42 invalid records")
if __name__=="__main__": main()
