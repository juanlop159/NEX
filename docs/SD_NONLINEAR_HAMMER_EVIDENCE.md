# Isolated nonlinear hammer evidence

Runtime: NEX 0.0.18, Linux AMD64, artifact 16617547341 from frozen
77d9994 CI run 48907178484. Included archive SHA-256 verified.
Executable SHA-256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.

Exact NEX source blobs verified by git hash-object against GitHub:

- audio_network_factor 922a62a22c137cdd779b1f6f465ba640da0fc700
- audio_modal_network df3f4f2cb2912843110aa3f52e4ce3597f98021c
- audio_network_energy a3b24de75a69a07324dfb62901f8d8bf296f4e0a
- audio_network_render d3622b7c1a3888d5f6d43d0a9685a95ad3c54e89
- audio_hammer_potential 10bad336ea65ec7a0757bcc3dc0e23d865afca99
- audio_hammer_contact 86c1be2888d9a782e4786b6f09e7e2d38d931f44
- audio_hammer_probe 05e98c08e79f08052b1261c41e8863b6ba933607
- audio_hammer_render efb64ea888df515e47665eacf904811abd95a140
- creator_hammer_audio 2e605834bb37477732020b7757efbcbd89b340af
- audio_hammer_visco_law 6aa0c48fe664145a0af8a7156bc1cbb29d03469e
- audio_hammer_visco 471395fd415fe3d1527326ddf68dc99c9585fc75
- audio_hammer_visco_probe 5590d07aea2ebb4ef193066d444cb853d94e3724
- audio_hammer_visco_render 0b8cc60244575558bb9c6bf4065c1b0651227ff9
- creator_hammer_visco 5b84ed7caacdca067c620446c8a3dc15f165b8de
- audio_hammer_sequence 51c69441201ca603ed90e3ada088c88d5239e034
- creator_hammer_sequence 5b59328e2081c6411f686027bb021dbc227b3778

The independent Python oracle modules had exact blobs
6b090c8b6bc5735abdc8fc51a7ab36401da0973b and
ef58deb9efb1c17142bd0f34c3ce10236bf7d124. The local harness used a
transcription of the existing full-state network solver and separate
invocation scripts, not the complete clean repository.

Host checks: 27 elastic trajectories/2112 steps/9 refusals;
30 damped trajectories/2496 steps/3 refusals. Isolated actual NEX
checks on run and interpret: 6 elastic cases, 1280 trajectory steps,
13568 reported values, 6 refusals; 7 damped cases, 1536 trajectory
steps, 17408 reported values. Maximum absolute deviation from the
independent host trajectory values 1.5142553877467435e-11 (mixed SI
state, force and energy quantities; not a dimensionless relative error).
Exact zero-damping route equality verified for one elastic/damped case.

Two-node 2400-sample stereo fixture:
elastic WAV hash
8523a8810fea88d4bea670ded548300f9cc0d59ca23b29c77109fd02567b1ea7;
damped WAV hash
d3a97e9a636797313476cd3caa1d9c0aac1107424e8f997a1157879c133182ce.
Both WAVs were byte-identical across run and interpret. The damped PCM
also passed the independent quantization oracle within one LSB.

Damped sequence WAV matched the standalone damped WAV exactly in both
hosted routes. The actual NEX movie command produced three MJPEG frames
at 60 fps and PCM stereo at 48000 Hz, 2400 samples/channel. Extracted PCM
was exactly the original 9600 bytes (ffprobe/ffmpeg used for independent
validation only). The checked-in regression tests do not need those
external validation tools.

The full hosted test runner exceeded the local command deadline, and
full Git clone remains blocked by DNS. Thus no full-suite, clean build,
native or Apple Silicon pass is claimed. No pretrained sequence,
instrument recording calibration, or real-time performance claim.
