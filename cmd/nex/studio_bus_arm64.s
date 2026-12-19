//go:build arm64 && !purego

#include "textflag.h"

// Four complete stereo frames per block. Each lane uses the same fused
// multiply-add as the scalar audio_mix expression on ARM64.
TEXT ·addStereo4(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD blocks+16(FP), R2
	MOVD gain+24(FP), R3
	VLD1 (R3), [V8.D2]
loop:
	VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R1), [V4.D2, V5.D2, V6.D2, V7.D2]
	VFMLA V8.D2, V4.D2, V0.D2
	VFMLA V8.D2, V5.D2, V1.D2
	VFMLA V8.D2, V6.D2, V2.D2
	VFMLA V8.D2, V7.D2, V3.D2
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	SUBS $1, R2
	BNE loop
	RET
