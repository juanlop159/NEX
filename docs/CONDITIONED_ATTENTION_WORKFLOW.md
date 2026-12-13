# Agent workflow: original joint flow

Use a fresh trusted directory and an absolute path to a verified NEX
binary and source tree. This small experiment is a programmable neural
component, not a general prompt-to-video tool.

Copy examples/creator/ca-scene.json to ca-scene.json. The default example
describes 3 frames, 8x8, 4 midpoint steps, noise seed 71, shift 350,
speed -450, fps 24 and six palette bytes.

For the reproducible SGD fixture:

    nex run /path/to/NEX/tools/creator_ca_train.nex -1 17 64
    nex run /path/to/NEX/tools/creator_ca_train.nex 0 17 64
    nex run /path/to/NEX/tools/creator_ca_render.nex -1
    nex run /path/to/NEX/tools/creator_ca_render.nex 0

The first command validates; the second writes ca-weights.json.
Render mode -1 validates job and weights without output; 0 writes the
sequence; positive N renders only frame N-1 (the entire volume is still
integrated to provide context). Change shift, speed, noise seed or palette
for new scenes, within the documented bounds. Keep the original weights.

For resumable Adam, copy examples/creator/ca-train.json to ca-train.json:

    nex run /path/to/NEX/tools/creator_ca_resume.nex -1 0
    nex run /path/to/NEX/tools/creator_ca_resume.nex 0 0
    nex run /path/to/NEX/tools/creator_ca_resume.nex -1 1
    nex run /path/to/NEX/tools/creator_ca_resume.nex 0 1
    nex run /path/to/NEX/tools/creator_ca_export.nex 0

The second argument selects new state (0) or resume (1). With the example
this trains 8 then 8 more updates and exports 16-step inference weights.
Changing updates controls the next segment, not the cumulative target.
Do not change the stored seed, rate or clip when resuming. Existing state
or inference files may be overwritten on successful writes; preserve a
backup. A preflight report shows the current update count.

For mask-constrained generation supply aligned reference_NNN.png and
repair_NNN.png for every requested frame. The mask is RGB8 replicated
binary values: white selected, black preserved. Run:

    nex run /path/to/NEX/tools/creator_ca_edit.nex -1
    nex run /path/to/NEX/tools/creator_ca_edit.nex 0

The report separates selected and preserved pixels. This is compatible
with the naming/shape concepts of the existing depth transport and film
repair tools, but no learned end-to-end procedural scene integration is
validated here. A downstream agent should inspect and compare the result,
not assume a plausible edit from exact preservation.

The output sequence uses the existing frame_NNN.png naming. For a
three-frame 24fps job, the earlier creator_original_silence.nex and
movie command can assemble a silent AVI. This assembly was validated in
the previous original flow block; this new block's measured artifacts
are PNGs, not a newly tested AVI.
