"""Independent initial-noise/sequence contract, no checkpoints required."""
import json
import math
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
MOD = 2147483647

def gaussian(count, seed):
    out = []
    while len(out) < count:
        seed = seed * 16807 % MOD
        r = math.sqrt(-2 * math.log(seed / MOD))
        seed = seed * 16807 % MOD
        theta = 2 * math.pi * seed / MOD
        out.extend((r * math.cos(theta), r * math.sin(theta)))
    return out[:count]

def main():
    if not __debug__:
        raise SystemExit("assertions must be enabled")
    exe = pathlib.Path(sys.argv[1]).resolve()
    job = json.loads((ROOT / "examples/creator/sd15.json").read_text())
    job.update(end_seed=73, frames=5)
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        def run(mode, frame, j=job):
            (d / "sd15-transition.json").write_text(json.dumps(j))
            return subprocess.run([str(exe), "run", str(ROOT / "tools/creator_sd15_transition.nex"),
                                   str(mode), str(frame)], cwd=d, capture_output=True, text=True, timeout=300)
        for side in (8, 16):
            j = dict(job, latent_side=side)
            a, b = gaussian(side * side * 4, job["seed"]), gaussian(side * side * 4, job["end_seed"])
            for frame in range(5):
                r = run(1, frame, j)
                assert r.returncode == 0, r.stderr
                v = list(map(float, r.stdout.splitlines()))
                t = frame / 4
                expected = [(x*(1-t)+y*t)/math.hypot(1-t,t) for x,y in zip(a,b)]
                assert len(v) == len(expected)
                assert max(abs(x-y) for x,y in zip(v,expected)) < 1e-10
                r = run(-1, frame, j)
                assert r.returncode == 0, r.stderr
                assert json.loads(r.stdout) == dict(width=side*8,height=side*8,frame=frame,frames=5,
                                                     unet_calls=2,sequence_unet_calls=10)
            for scale in (0, 7.5):
                r = run(-1, 2, dict(j,guidance=scale))
                assert r.returncode == 0, r.stderr
                calls = 2 if scale == 0 else 4
                assert json.loads(r.stdout)["sequence_unet_calls"] == 5*calls
        for mode,frame,j in ((-1,-1,job),(-1,5,job),(-1,.5,job),(2,0,job),
                              (-1,0,dict(job,frames=1)),(-1,0,dict(job,frames=121)),
                              (-1,0,dict(job,end_seed=job["seed"])),(-1,0,dict(job,end_seed=0)),
                              (-1,0,dict(job,latent_side=32)),(-1,0,dict(job,guidance=31))):
            r = run(mode, frame, j)
            assert r.returncode != 0 and not r.stdout, (r.stdout,r.stderr)
        # Batch preflight counts CLIP encodings once, not once per frame.
        for side in (8, 16):
            for scale in (0, 1, 7.5):
                for fps in (4, 12, 24, 60):
                    r = run(-2, fps, dict(job,latent_side=side,guidance=scale))
                    assert r.returncode == 0, r.stderr
                    contexts = 1 if scale in (0,1) else 2
                    assert json.loads(r.stdout) == dict(width=side*8,height=side*8,
                        frame=0,frames=5,unet_calls=2*contexts,sequence_unet_calls=10*contexts,
                        fps=fps,clip_calls=contexts,audio_samples_per_channel=5*48000//fps)
        for fps,j in ((0,job),(3,job),(61,job),(29,job),(12.5,job),(4,dict(job,frames=41))):
            r = run(-2,fps,j)
            assert r.returncode != 0 and not r.stdout, (r.stdout,r.stderr)
        # Invalid batch render must refuse before attempting model access.
        r = run(3,29)
        assert r.returncode != 0 and not r.stdout
        assert not list(d.glob("*.png")) and not list(d.glob("*.wav"))
    print("PASS SD15 transition: 10 Gaussian bridges, 14 single and 24 batch preflights, 17 refusals; no weights accessed")

if __name__ == "__main__":
    main()
