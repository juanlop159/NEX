"""Hosted explicit-token Creator preflight, no weights required."""
import json,pathlib,subprocess,sys,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    job=json.loads((ROOT/"examples/creator/sd15.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); path=d/"sd15.json"
        def run(j,mode=-1):
            path.write_text(json.dumps(j))
            return subprocess.run([str(exe),"run",str(ROOT/"tools/creator_sd15.nex"),str(mode)],cwd=d,capture_output=True,text=True,timeout=300)
        for scale,calls in ((0,2),(1,2),(7.5,4)):
            r=run(dict(job,guidance=scale)); assert r.returncode==0,r.stderr
            assert json.loads(r.stdout)==dict(width=64,height=64,latent_side=8,unet_calls=calls)
            assert not (d/"sd15.png").exists()
        # Original SD widths: 12,480 total channels across 16 blocks.
        for scale,pairs,bytes_ in ((0,16,16*2*12480),(1,16,16*4*12480),(7.5,32,16*6*12480)):
            r=run(dict(job,guidance=scale,kv_cache_bytes=67108864)); assert r.returncode==0,r.stderr
            m=json.loads(r.stdout); assert m["planned_kv_bytes"]==bytes_ and m["planned_kv_pairs"]==pairs and m["planned_avoided_kv_pairs"]==pairs
            assert m["kv_cache_budget_bytes"]==67108864
            assert not (d/"sd15.png").exists()
        r=run(dict(job,kv_cache_bytes=1)); assert r.returncode==0,r.stderr
        m=json.loads(r.stdout); assert m["planned_kv_bytes"]==m["planned_kv_pairs"]==m["planned_avoided_kv_pairs"]==0
        # Unequal context lengths: exact global policy can fill a budget
        # which the equal split wastes. Independent subset-sum oracle.
        from sd_cache_opt_check import optimum,WIDTHS
        for scale in (0,1,2):
            for budget in (1,10240,400000,2000000):
                r=run(dict(job,guidance=scale,kv_cache_bytes=budget,kv_cache_policy=1))
                assert r.returncode==0,r.stderr
                m=json.loads(r.stdout); b,k=optimum(WIDTHS,4,2,scale,budget)
                assert m["kv_cache_policy"]==1 and m["planned_kv_bytes"]==b
                assert m["planned_kv_pairs"]==m["planned_avoided_kv_pairs"]==k
        r=run(dict(job,kv_cache_policy=1)); assert r.returncode==0,r.stderr
        assert json.loads(r.stdout)==dict(width=64,height=64,latent_side=8,unet_calls=2,kv_cache_policy=1)
        from sd_plan_check import reference as ledger
        # 128px direct route is opt-in. Include both CFG endpoints and
        # normal dual-context guidance, with exact independent static costs.
        for scale in (0,1,7.5):
            r=run(dict(job,latent_side=16,steps=16,guidance=scale))
            assert r.returncode==0,r.stderr
            active=([ledger(16,4)] if scale!=0 else [])+([ledger(16,2)] if scale!=1 else [])
            assert json.loads(r.stdout)==dict(width=128,height=128,latent_side=16,
                unet_calls=16*len(active),baseline_unet_mac_upper=16*sum(v[1] for v in active),
                max_unet_activation_elements=max(v[3] for v in active),experimental_resolution=1)
        assert json.loads(run(dict(job,latent_side=8)).stdout)==dict(width=64,height=64,latent_side=8,unet_calls=2)
        for bad in (dict(job,latent_side=32),dict(job,latent_side=0),dict(job,latent_side=8.5),dict(job,kv_cache_policy=2),dict(job,kv_cache_policy=-1),dict(job,kv_cache_policy=.5),dict(job,kv_cache_bytes=-1),dict(job,kv_cache_bytes=67108865),dict(job,kv_cache_bytes=1.5),dict(job,positive_ids=[]),dict(job,negative_ids=[49408]),dict(job,steps=1),dict(job,guidance=31),dict(job,seed=0),dict(job,positive_ids=[1]*78)):
            r=run(bad); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,r.stderr
        # Explicit zero strength preserves all prior preflight fields.
        for scale in (0,1,7.5):
            a=run(dict(job,guidance=scale)); b=run(dict(job,guidance=scale,guidance_rescale=0))
            assert a.returncode==b.returncode==0 and a.stdout==b.stdout
        for side in (8,16):
            for strength in (.5,1):
                a=run(dict(job,guidance=7.5,latent_side=side))
                b=run(dict(job,guidance=7.5,latent_side=side,guidance_rescale=strength))
                assert a.returncode==b.returncode==0,(a.stderr,b.stderr)
                plan=json.loads(b.stdout); assert plan.pop("guidance_rescale")==strength
                assert plan==json.loads(a.stdout)
        for scale,strength in ((0,.5),(1,.5),(.5,.5),(7.5,-.1),(7.5,1.1)):
            r=run(dict(job,guidance=scale,guidance_rescale=strength))
            assert r.returncode==1 and not r.stdout and "assert" in r.stderr
        path.write_text(json.dumps(dict(job,guidance=7.5,guidance_rescale=.5))[:-1]+',"guidance_rescale":0}')
        r=subprocess.run([str(exe),"run",str(ROOT/"tools/creator_sd15.nex"),"-1"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==1 and not r.stdout and "assert" in r.stderr
        for bad in (dict(job,guidance=7.5,guidance_rescale_keys_q8=[[0,0],[1,256]]),dict(job,guidance_rescale_ease=1)):
            r=run(bad); assert r.returncode!=0 and not r.stdout
        for bad in (dict(job,positive_context_keys=[[0,job["positive_ids"]],[1,job["positive_ids"]]]),dict(job,negative_context_keys=[]),dict(job,conditioning_ease=1)):
            r=run(bad); assert r.returncode!=0 and not r.stdout
        for bad in (dict(job,audio_fps=12),dict(job,audio_events=[]),dict(job,audio_string_designs=[]),dict(job,audio_room_taps=[]),dict(job,audio_body_modes=[]),dict(job,audio_plate_modes=[]),dict(job,audio_orthotropic_modes=[]),dict(job,audio_score=[]),dict(job,audio_string_score=[]),
                    dict(job,audio_tempo_milli=120000),dict(job,audio_tempo_map=[[0,500000]]),
                    dict(job,audio_ticks_per_beat=480),dict(job,audio_tuning_mhz=440000)):
            r=run(bad); assert r.returncode!=0 and not r.stdout
        r=run(job,1); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,r.stderr
        assert not (d/"sd15.png").exists()
    print("PASS Creator SD15 preflight: three guidance routes, seventeen cache plans, three 128px plans, sixteen legacy refusals, seven rescale plans, six rescale refusals, seventeen temporal/audio-only refusals, no checkpoint access")
if __name__=="__main__": main()
