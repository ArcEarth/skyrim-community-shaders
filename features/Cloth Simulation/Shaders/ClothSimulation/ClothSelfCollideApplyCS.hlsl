#include "ClothSimulation/ClothCommon.hlsli"

// Race-free apply pass for multi-workgroup Point-Triangle self-collision.

StructuredBuffer<ClothSelfColScratch> ScratchIn : register(t0);
RWStructuredBuffer<ClothSimParticleState> Particles : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
	uint idx = dispatchThreadID.x;
	if (idx >= Counts.x)
		return;

	ClothSelfColScratch s = ScratchIn[idx];
	if (s.Pos.w > 0.5 && Particles[idx].Pos.w > 0.0) {
		Particles[idx].Pos.xyz = s.Pos.xyz;
		Particles[idx].Vel.xyz = s.Vel.xyz;
	}
}
