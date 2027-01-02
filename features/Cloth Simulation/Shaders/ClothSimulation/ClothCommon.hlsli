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
	uint RefNeighborIdx;   // longest tangential 1-ring proxy neighbor (for smooth frame), or CLOTH_INVALID_SIM_INDEX
	uint ProxyAdjOffset;   // CSR offset into ProxyAdjTris (proxy mode)
	uint ProxyAdjCount;    // incident proxy triangle count (proxy mode)
};

struct ClothProxyVertexFrame
{
	float4 SmoothNormal;    // xyz = unit smooth deformed proxy vertex normal, w = 0
	float4 DeformQuat;      // xyzw = unit quaternion mapping bind-pose frame -> deformed frame
	float4 PrevDeformQuat;  // xyzw = unit quaternion for LastFramePos (exact motion vectors)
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

struct ClothSignedLayerConstraint
{
	uint OuterIdx;
	uint InnerTriV0;
	uint InnerTriV1;
	uint InnerTriV2;
	float BaryU;
	float BaryV;
	float MinSignedSep;
	float SignFlip;
};

struct ClothSelfColScratch
{
	float4 Pos;  // xyz = new actor-local position, w = modified flag (0/1)
	float4 Vel;  // xyz = new actor-local velocity, w = unused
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

// Mirrors ClothSimulation::SimFrameCB in ClothSimulation.h.
// Bound as a CBUFFER (per-dispatch constant view) in compute passes via Common/OrgResources.hlsli.
struct ClothSimFrameCB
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
	ClothTaperedCapsule ClothPetticoatCapsules[2];
	float4 ClothPetticoatParams;  // x = softStiffness (0..1), y = solverFeatureFlags bitmask (1=SubsteppedInertia, 2=AntiTunneling, 4=TrapUnwind), z = hasSignedLayerConstraints (0/1), w = bodyCoreCapsuleCount
	float4 ClothBodyCenter;      // xyz = pelvis centerline (actor-local), w = valid (0/1)
	float4 ClothSelfColParams;   // x = thickness (surface radius), y = friction (0..1), z = stiffness (0..1), w = cellSize
	uint4 ClothSelfColCounts;    // x = mode (0=off, 1=point, 2=triangle), y = simTriCount, z = substepStride (1..), w = flags
	uint4 OutputSlice;           // x = outputArenaVertexOffset, y = scratchVertexOffset, z = reserved, w = reserved
};

// Per-dispatch push constants for the multi-dispatch (>1024 particle) XPBD solver fallback.
struct ClothSubstepCB
{
	uint BatchOffset;
	uint BatchCount;
	float BatchCompliance;
	float SubstepAlpha;
};

float3x4 ClothLoadBoneMatrix(StructuredBuffer<float4> bones, uint boneBaseFloat4Offset, uint boneIdx, uint boneCount)
{
	uint safeIdx = min(boneIdx, max(boneCount, 1u) - 1u);
	uint base = boneBaseFloat4Offset + safeIdx * 3u;
	return float3x4(bones[base], bones[base + 1u], bones[base + 2u]);
}

float3x4 ClothBlendBoneMatrix(StructuredBuffer<float4> bones, uint boneBaseFloat4Offset, uint4 indices, float4 weights, uint boneCount)
{
	float3x4 m0 = ClothLoadBoneMatrix(bones, boneBaseFloat4Offset, indices.x, boneCount);
	float3x4 m1 = ClothLoadBoneMatrix(bones, boneBaseFloat4Offset, indices.y, boneCount);
	float3x4 m2 = ClothLoadBoneMatrix(bones, boneBaseFloat4Offset, indices.z, boneCount);
	float3x4 m3 = ClothLoadBoneMatrix(bones, boneBaseFloat4Offset, indices.w, boneCount);
	return m0 * weights.x + m1 * weights.y + m2 * weights.z + m3 * weights.w;
}

float3 ClothSafeNormalize(float3 v, float3 fallback)
{
	float lenSq = dot(v, v);
	return lenSq > 1e-10 ? v * rsqrt(lenSq) : fallback;
}

float3 ClothQuatRotate(float4 q, float3 v)
{
	float3 t = 2.0 * cross(q.xyz, v);
	return v + q.w * t + cross(q.xyz, t);
}

// Shepperd's numerically stable 3x3 orthonormal matrix (rows r0, r1, r2) -> unit quaternion (x, y, z, w)
float4 ClothMat3ToQuat(float3 r0, float3 r1, float3 r2)
{
	float trace = r0.x + r1.y + r2.z;
	float4 q;
	if (trace > 0.0) {
		float s = sqrt(trace + 1.0) * 2.0;
		q.w = 0.25 * s;
		q.x = (r2.y - r1.z) / s;
		q.y = (r0.z - r2.x) / s;
		q.z = (r1.x - r0.y) / s;
	} else if (r0.x > r1.y && r0.x > r2.z) {
		float s = sqrt(max(1.0 + r0.x - r1.y - r2.z, 1e-8)) * 2.0;
		q.w = (r2.y - r1.z) / s;
		q.x = 0.25 * s;
		q.y = (r0.y + r1.x) / s;
		q.z = (r0.z + r2.x) / s;
	} else if (r1.y > r2.z) {
		float s = sqrt(max(1.0 + r1.y - r0.x - r2.z, 1e-8)) * 2.0;
		q.w = (r0.z - r2.x) / s;
		q.x = (r0.y + r1.x) / s;
		q.y = 0.25 * s;
		q.z = (r1.z + r2.y) / s;
	} else {
		float s = sqrt(max(1.0 + r2.z - r0.x - r1.y, 1e-8)) * 2.0;
		q.w = (r1.x - r0.y) / s;
		q.x = (r0.z + r2.x) / s;
		q.y = (r1.z + r2.y) / s;
		q.z = 0.25 * s;
	}
	float lenSq = dot(q, q);
	return lenSq > 1e-10 ? q * rsqrt(lenSq) : float4(0.0, 0.0, 0.0, 1.0);
}

// Minimal-arc quaternion rotating unit vector a -> unit vector b
float4 ClothQuatFromTwoUnitVecs(float3 a, float3 b)
{
	float d = dot(a, b);
	if (d < -0.9995) {
		float3 ortho = abs(a.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
		float3 axis = ClothSafeNormalize(cross(a, ortho), float3(1.0, 0.0, 0.0));
		return float4(axis, 0.0);
	}
	float4 q = float4(cross(a, b), 1.0 + d);
	float lenSq = dot(q, q);
	return lenSq > 1e-10 ? q * rsqrt(lenSq) : float4(0.0, 0.0, 0.0, 1.0);
}

// Ericson Real-Time Collision Detection closest point on triangle (a, b, c) to point p.
// Returns closest point and outputs barycentric weights (wA, wB, wC) summing to 1.
float3 ClothClosestPointOnTriangle(float3 p, float3 a, float3 b, float3 c, out float3 bary)
{
	float3 ab = b - a;
	float3 ac = c - a;
	float3 ap = p - a;
	float d1 = dot(ab, ap);
	float d2 = dot(ac, ap);
	if (d1 <= 0.0 && d2 <= 0.0) {
		bary = float3(1.0, 0.0, 0.0);
		return a;
	}

	float3 bp = p - b;
	float d3 = dot(ab, bp);
	float d4 = dot(ac, bp);
	if (d3 >= 0.0 && d4 <= d3) {
		bary = float3(0.0, 1.0, 0.0);
		return b;
	}

	float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
		float v = d1 / max(d1 - d3, 1e-10);
		bary = float3(1.0 - v, v, 0.0);
		return a + ab * v;
	}

	float3 cp = p - c;
	float d5 = dot(ab, cp);
	float d6 = dot(ac, cp);
	if (d6 >= 0.0 && d5 <= d6) {
		bary = float3(0.0, 0.0, 1.0);
		return c;
	}

	float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
		float w = d2 / max(d2 - d6, 1e-10);
		bary = float3(1.0 - w, 0.0, w);
		return a + ac * w;
	}

	float va = d3 * d6 - d5 * d4;
	if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
		float w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-10);
		bary = float3(0.0, 1.0 - w, w);
		return b + (c - b) * w;
	}

	float denom = max(va + vb + vc, 1e-10);
	float v = vb / denom;
	float w = vc / denom;
	bary = float3(1.0 - v - w, v, w);
	return a + ab * v + ac * w;
}

#endif  // __CLOTH_COMMON_HLSLI__
