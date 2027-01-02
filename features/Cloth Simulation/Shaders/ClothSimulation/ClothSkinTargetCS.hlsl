#include "ClothSimulation/ClothCommon.hlsli"
#include "Common/OrgResources.hlsli"

#define CLOTH_SKIN_TARGET_RESOURCES(X)                                  \
	X(CBUFFER, ClothSimFrameCB, ClothFrame, 0)                          \
	X(SRV, StructuredBuffer<ClothSimRestParticle>, SimRestParticles, 0) \
	X(SRV, StructuredBuffer<float4>, CurBones, 1)                       \
	X(UAV, RWStructuredBuffer<ClothSimParticleState>, Particles, 0)
ORG_PUSH_BLOCK(CLOTH_SKIN_TARGET_RESOURCES(ORG_HANDLE))
CLOTH_SKIN_TARGET_RESOURCES(ORG_RESOURCE)

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
	uint idx = dispatchThreadID.x;
	if (idx >= ORG_CB(ClothFrame).Counts.x)
		return;

	ClothSimRestParticle rp = SimRestParticles[idx];
	float3x4 curMat = ClothBlendBoneMatrix(CurBones, ORG_CB(ClothFrame).BoneSlice.x, rp.BoneIndices, rp.BoneWeights, ORG_CB(ClothFrame).Counts.z);
	float3x3 curRot = float3x3(curMat[0].xyz, curMat[1].xyz, curMat[2].xyz);

	float3 targetPos = mul(curMat, float4(rp.PosBind.xyz, 1.0));
	float3 targetNormal = ClothSafeNormalize(mul(curRot, rp.NormalBind.xyz), float3(0.0, -1.0, 0.0));

	float invMass = rp.PosBind.w;
	float maxDist = rp.NormalBind.w;
	float tetherLen = rp.TetherData.x;
	float backstopDepth = rp.TetherData.y;

	if (ORG_CB(ClothFrame).Flags.x != 0u || ORG_CB(ClothFrame).Flags.y != 0u) {
		ClothSimParticleState st;
		st.Pos = float4(targetPos, invMass);
		st.PrevSubPos = float4(targetPos, 0.0);
		st.Vel = float4(0.0, 0.0, 0.0, 0.0);
		st.LastFramePos = float4(targetPos, 0.0);
		st.TargetPos = float4(targetPos, maxDist);
		st.PrevTargetPos = float4(targetPos, backstopDepth);
		st.TargetNormal = float4(targetNormal, tetherLen);
		Particles[idx] = st;
		return;
	}

	ClothSimParticleState st = Particles[idx];

	// Record end-of-previous-frame actor-local position for exact motion vectors
	st.LastFramePos = float4(st.Pos.xyz, 0.0);
	st.PrevTargetPos = float4(st.TargetPos.xyz, backstopDepth);
	st.TargetPos = float4(targetPos, maxDist);
	st.TargetNormal = float4(targetNormal, tetherLen);
	st.Pos.w = invMass;

	if (invMass <= 0.0) {
		// Pinned particles start the substep loop at their previous target and interpolate smoothly to targetPos
		st.Pos.xyz = st.PrevTargetPos.xyz;
		st.PrevSubPos.xyz = st.PrevTargetPos.xyz;
		st.Vel.xyz = 0.0;
	} else {
		// Chaos Cloth / NvCloth local-space inertia: map previous position into new actor-root frame, clamped
		float inertiaScale = saturate(ORG_CB(ClothFrame).SolverParams0.z);
		float maxInertiaStep = max(ORG_CB(ClothFrame).SolverParams0.w, 1.0);
		float3 posInNewRoot = mul(ORG_CB(ClothFrame).DeltaRootLocal, float4(st.Pos.xyz, 1.0));
		float3 deltaPos = (posInNewRoot - st.Pos.xyz) * inertiaScale;
		float deltaLen = length(deltaPos);
		if (deltaLen > maxInertiaStep) {
			deltaPos *= (maxInertiaStep / deltaLen);
		}
		st.Pos.xyz += deltaPos;
		st.PrevSubPos.xyz = st.Pos.xyz;

		float3x3 deltaRot = float3x3(
			ORG_CB(ClothFrame).DeltaRootLocal[0].xyz,
			ORG_CB(ClothFrame).DeltaRootLocal[1].xyz,
			ORG_CB(ClothFrame).DeltaRootLocal[2].xyz);
		float3 rotVel = mul(deltaRot, st.Vel.xyz);
		st.Vel.xyz = lerp(st.Vel.xyz, rotVel, inertiaScale);
	}

	Particles[idx] = st;
}
