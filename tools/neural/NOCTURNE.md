# NEX Nocturne · experimental portrait lighting

[Study and limitations in Spanish](nocturne-study/README.md) · [Sol](nocturne-study/Nocturno.mp4) · [Before and after](nocturne-study/Misma-calle.mp4) · [Iris](nocturne-study/Iris.mp4) · [Local CPU](nocturne-study/Puerto-Linux.mp4)

Use an authorized execution host. The default command plans a take without downloading assets, reserving a GPU or rendering. A client chat still needs access to a runtime or worker.

```sh
sh build.sh
NEX=bin/nex-linux-amd64  # or bin/nex-darwin-arm64
python3 -B tools/neural/nocturne_studio.py --nex "$NEX"
python3 -B tests/neural_nocturne_check.py "$NEX"
python3 -B tests/neural_nocturne_evidence.py "$NEX" --probe
```

Use Python 3 with NumPy and Pillow. Omit `--probe` to read saved stream metadata if ffprobe is absent. To render, follow the repository's [neural prerequisites](../../docs/CREATOR.md) and respect each model's license. The verified SD 1.5, tokenizer and TAESD assets stay on the host. The image inputs come from text and seeded noise. A calibrated rig, optical centres and silhouette are supplied for one generated actor. Substituting an arbitrary face prompt requires new calibration and visual review.

```sh
# Set WEIGHTS to the existing verified directory. Use cpu, metal or a configured cuda host.
python3 -B tools/neural/nocturne_studio.py --nex "$NEX" --backend cpu \
  --weights "$WEIGHTS" --render --out first --preview 0 40 91 120 161 210 280

# After inspecting the stills, reuse the exact assets on the same build.
python3 -B tools/neural/nocturne_studio.py --nex "$NEX" --backend cpu \
  --weights "$WEIGHTS" --actor first/actor --pose first/pose --scene first/scene \
  --render --out second
```

The cold plan uses 20 + 18 + 20 U-Net steps. A verified cache skips them and still runs the decoder for each picture. The tested studio invocation reused all three caches. The scene diffusion and paired free control were run separately with `recast.py`. An uninterrupted cold invocation of this new wrapper remains to be validated. Each run requires a fresh output directory. Inspect `plan.json`, `take/take.json`, the PNGs and, for a full take, `take/motion.avi`. The last sample repeats the first for loop validation. The published 20 fps MP4s omit that duplicate. The silent AVI contains the generated endpoint.

## For an assistant

> Plan Sol in a quiet street. Use passage.json. Show frames 0, 40, 91, 120, 161 and 210. Preserve the actor and the seed. Report the host and any missing assets before rendering. Return the PNGs, elapsed time, peak memory and failed controls.

- Change the environment in a copy of [the scene](scenes/sol-midnight.json). Supply `--street path.json` and omit `--scene` when regenerating the street. Keep `--actor` and `--pose` together.
- For timing edit [passage.json](performances/passage.json) and pass `--score path.json`. Rows use seconds for start, arrival, hold and release, then gaze X/Y, brow, smile and head cue. Blinks are frame indices. Try `--side -1`, `--wind 0` or `--turn 0` one at a time.
- Use [nocturne_take.py](nocturne_take.py) directly with the three cached paths for `--mode day` (same projection, bypass relighting and optics), `--mode diffuse` (relighting without corneal optics), or `--mode night`. Set `--wind -.41` to match the studio. Custom subjects need `--rig` and `--style`.
- NEX computes cues, delayed pupil response, light motion, wind, mask and movie assembly. The Python host projects a single-view height field, resamples learned features, decodes with TAESD and approximates light in linear RGB. Skin still contains baked lighting. The turn control is relative to a visible pose. Hidden surfaces, profile synthesis, accurate reflectance and unanchored identity remain open.
