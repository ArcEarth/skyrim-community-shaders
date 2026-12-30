#ifndef __CLOTH_COMMON_HLSLI__
#define __CLOTH_COMMON_HLSLI__

// Shared GPU layouts mirrored in ClothTopology.h, ClothColliderRig.h, and ClothSimulation.h.

static const uint CLOTH_INVALID_SIM_INDEX = 0xFFFFFFFFu;
static const uint CLOTH_MAX_CAPSULES = 32u;
static const uint CLOTH_MAX_ENV_PLANES = 6u;
static const uint CLOTH_MAX_FORCE_FIELDS = 4u;

struct ClothSimRestParticle
{
	float4 PosBind;        // xyz = bind-pose position, w = invMass (0 = pinned, >0 = free)
	float4 NormalBind;     // xyz = bind-pose normal, w = maxDistance (0 = pinned)
	float4 TetherData;     // x = tetherLength, y = backstopDepth, z = freeWeight, w = windScale
	float4 BoneWeights;    // 4 normalized bone weights
	uint4 BoneIndices;     // 4 global bone indices into CurBones
	uint TetherAnchor;     // activeSimIndex of nearest pinned anchor (or CLOTH_INVALID_SIM_INDEX)
	uint3 Pad;
};

struct ClothRenderRestVertex
{
	float4 PosBind;        // xyz = bind-pose position, w = blendWeight (0 = rigid vanilla, 1 = cloth)
	float4 NormalBind;     // xyz = bind-pose normal, w = tangent.x
	float4 BitangentBind;  // xyz = bind-pose bitangent, w = tangent.y
	float4 TangentExtra;   // x = tangent.z, y = freeWeight, z = unused, w = unused
	float4 BoneWeights;    // 4 normalized bone weights
	uint4 BoneIndices;     // 4 global bone indices
	uint ActiveSimIdx;     // direct sim particle index, or proxy triangle index when ProxyBary.w > 0.5
	uint TriListOffset;    // offset into RenderAdjTris
	uint TriListCount;     // number of incident cloth triangles
	uint Pad0;
	float4 ProxyBary;      // x = baryU, y = baryV, z = signedNormalOffset, w = 1 if proxy-bound else 0
};

struct ClothEdgeConstraint
{
	uint V0;
	uint V1;
	float RestLength;
	float ComplianceScale;
};

struct ClothSimTriangle
{
	uint V0;
	uint V1;
	uint V2;
	uint Pad0;
};

struct ClothSimParticleState
{
	float4 Pos;            // xyz = current actor-local position, w = invMass
	float4 PrevSubPos;     // xyz = position at start of substep, w = unused
	float4 Vel;            // xyz = actor-local velocity, w = unused
	float4 LastFramePos;   // xyz = position at end of previous frame (exact motion vectors), w = unused
	float4 TargetPos;      // xyz = current skinned actor-local target pos, w = maxDistance
	float4 PrevTargetPos;  // xyz = previous frame skinned actor-local target pos, w = backstopDepth
	float4 TargetNormal;   // xyz = current skinned actor-local unit normal, w = tetherLength
};

struct ClothTaperedCapsule
{
	float4 P0Radius0;      // xyz = start endpoint (actor-local), w = radius at P0
	float4 P1Radius1;      // xyz = end endpoint (actor-local), w = radius at P1
};

struct ClothOutputVertex
{
	float4 PosLocal;        // xyz = actor-root-local current position, w = cloth blend weight (0 = vanilla skinning, 1 = cloth)
	float4 PrevPosLocal;    // xyz = actor-root-local previous position, w = debug scalar
	float4 NormalLocal;     // xyz = actor-root-local unit normal, w = unused
	float4 BitangentLocal;  // xyz = actor-root-local unit bitangent, w = unused
	float4 TangentLocal;    // xyz = actor-root-local unit tangent, w = unused
};

cbuffer ClothSimFrameCB : register(b0)
{
	row_major float3x4 DeltaRootLocal;  // inv(curRoot) * prevRoot for local-space inertia transfer
	float4 GravityLocal;                // xyz = gravity accel in actor-local space, w = damping
	float4 WindLocal;                   // xyz = ambient wind velocity in actor-local space, w = gust turbulence
	float4 SolverParams0;               // x = frameDt, y = subDt, z = inertiaScale, w = maxInertiaStep
	float4 SolverParams1;               // x = dragCoeff, y = liftCoeff, z = animDrive, w = maxSpeed
	float4 CollideParams;               // x = maxDistScale, y = backstopStrength, z = collisionMargin, w = friction
	float4 FloorAndTime;                // x = floorLocalZ, y = simTime, z = prevSimTime, w = tetherSlack
	uint4 Counts;                       // x = activeSimCount, y = renderVertexCount, z = boneCount, w = capsuleCount
	uint4 Flags;                        // x = resetSim, y = debugBypassSim, z = overrideAllVerts, w = compactFinalize
	float4 FusedParams;                 // x = stretchCompliance, y = bendCompliance, z = seamFadeDist, w = overfitFraction
	uint4 BatchCounts;                  // x = stretchBatchCount, y = bendBatchCount, z = activeRenderVertCount, w = substeps
	uint4 BoneSlice;                    // x = boneBaseFloat4Offset, y = envPlaneCount, z = selfCapsuleCount, w = forceFieldCount
	ClothTaperedCapsule Capsules[CLOTH_MAX_CAPSULES];
	float4 ClothWaterParams;                        // x = waterLocalZ (-1e5 if dry), y = buoyancyAccel, z = waterDragRate, w = enabled (0/1)
	float4 ClothEnvPlanes[CLOTH_MAX_ENV_PLANES];    // xyz = unit outward normal (actor-local), w = plane offset d
	float4 ClothForcePosRadius[CLOTH_MAX_FORCE_FIELDS];    // xyz = originLocal, w = radius
	float4 ClothForceDirStrength[CLOTH_MAX_FORCE_FIELDS];  // xyz = unit dirLocal or 0 for radial, w = strength
};

float3x4 ClothLoadBoneMatrix(StructuredBuffer<float4> bones, uint boneIdx, uint boneCount)
{
	uint safeIdx = min(boneIdx, max(boneCount, 1u) - 1u);
	uint base = BoneSlice.x + safeIdx * 3u;
	return float3x4(bones[base], bones[base + 1u], bones[base + 2u]);
}

float3x4 ClothBlendBoneMatrix(StructuredBuffer<float4> bones, uint4 indices, float4 weights, uint boneCount)
{
	float3x4 m0 = ClothLoadBoneMatrix(bones, indices.x, boneCount);
	float3x4 m1 = ClothLoadBoneMatrix(bones, indices.y, boneCount);
	float3x4 m2 = ClothLoadBoneMatrix(bones, indices.z, boneCount);
	float3x4 m3 = ClothLoadBoneMatrix(bones, indices.w, boneCount);
	return m0 * weights.x + m1 * weights.y + m2 * weights.z + m3 * weights.w;
}

float3 ClothSafeNormalize(float3 v, float3 fallback)
{
	float lenSq = dot(v, v);
	return lenSq > 1e-10 ? v * rsqrt(lenSq) : fallback;
}

#endif  // __CLOTH_COMMON_HLSLI__
