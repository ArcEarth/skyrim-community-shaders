#include "ClothSimulation/ClothCommon.hlsli"
#include "Common/OrgResources.hlsli"

// Race-free apply pass for multi-workgroup Point-Triangle self-collision.

#define CLOTH_SC_APPLY_RESOURCES(X)                                \
	X(CBUFFER, ClothSimFrameCB, ClothFrame, 0)                     \
	X(SRV, StructuredBuffer<ClothSelfColScratch>, ScratchIn, 0)    \
	X(UAV, RWStructuredBuffer<ClothSimParticleState>, Particles, 0)
ORG_PUSH_BLOCK(CLOTH_SC_APPLY_RESOURCES(ORG_HANDLE))
CLOTH_SC_APPLY_RESOURCES(ORG_RESOURCE)

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
	uint idx = dispatchThreadID.x;
	if (idx >= ORG_CB(ClothFrame).Counts.x)
		return;

	uint scratchOffset = ORG_CB(ClothFrame).OutputSlice.y;
	ClothSelfColScratch s = ScratchIn[scratchOffset + idx];
	if (s.Pos.w > 0.5 && Particles[idx].Pos.w > 0.0) {
		Particles[idx].Pos.xyz = s.Pos.xyz;
		Particles[idx].Vel.xyz = s.Vel.xyz;
	}
}
