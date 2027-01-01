#include "ClothSimulation/ClothCommon.hlsli"
#include "Common/OrgResources.hlsli"

// Computes smooth area-weighted per-proxy-vertex normals and bind-to-deformed frame quaternions
// (both current frame and previous frame for exact TAA/DLSS/FSR motion vectors).
// Eliminates per-triangle faceting / "pixelated" shading when upsampling coarse proxy meshes.

#define CLOTH_PROXY_NORMALS_RESOURCES(X)                               \
	X(CBUFFER, ClothSimFrameCB, ClothFrame, 0)                         \
	X(SRV, StructuredBuffer<ClothSimRestParticle>, SimRestParticles, 0) \
	X(SRV, StructuredBuffer<ClothSimParticleState>, Particles, 1)      \
	X(SRV, StructuredBuffer<ClothSimTriangle>, ClothTriangles, 2)      \
	X(SRV, StructuredBuffer<uint>, ProxyAdjTris, 3)                    \
	X(UAV, RWStructuredBuffer<ClothProxyVertexFrame>, ProxyFrames, 0)
ORG_PUSH_BLOCK(CLOTH_PROXY_NORMALS_RESOURCES(ORG_HANDLE))
CLOTH_PROXY_NORMALS_RESOURCES(ORG_RESOURCE)

float4 BuildFrameDeformQuat(float3 rT, float3 rB, float3 rN, float3 cEdge, float3 cN)
{
	float3 proj = cEdge - cN * dot(cEdge, cN);
	float projLenSq = dot(proj, proj);
	if (projLenSq < 1e-8) {
		return ClothQuatFromTwoUnitVecs(rN, cN);
	}
	float3 cT = proj * rsqrt(projLenSq);
	float3 cB = ClothSafeNormalize(cross(cN, cT), cross(rN, rT));

	float3 row0 = cT.x * rT + cB.x * rB + cN.x * rN;
	float3 row1 = cT.y * rT + cB.y * rB + cN.y * rN;
	float3 row2 = cT.z * rT + cB.z * rB + cN.z * rN;
	return ClothMat3ToQuat(row0, row1, row2);
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
	uint v = dispatchThreadID.x;
	uint activeCount = ORG_CB(ClothFrame).Counts.x;
	if (v >= activeCount)
		return;

	ClothSimRestParticle rp = SimRestParticles[v];
	ClothSimParticleState st = Particles[v];

	float3 rPos = rp.PosBind.xyz;
	float3 rN = ClothSafeNormalize(rp.NormalBind.xyz, float3(0.0, -1.0, 0.0));
	float3 refN = ClothSafeNormalize(st.TargetNormal.xyz, rN);

	float3 accumCurN = float3(0.0, 0.0, 0.0);
	float3 accumPrevN = float3(0.0, 0.0, 0.0);

	uint triCount = min(rp.ProxyAdjCount, 32u);
	[loop]
	for (uint ti = 0u; ti < triCount; ++ti) {
		uint triIdx = ProxyAdjTris[rp.ProxyAdjOffset + ti];
		ClothSimTriangle tri = ClothTriangles[triIdx];

		ClothSimParticleState s0 = Particles[tri.V0];
		ClothSimParticleState s1 = Particles[tri.V1];
		ClothSimParticleState s2 = Particles[tri.V2];

		accumCurN += cross(s1.Pos.xyz - s0.Pos.xyz, s2.Pos.xyz - s0.Pos.xyz);
		accumPrevN += cross(s1.LastFramePos.xyz - s0.LastFramePos.xyz, s2.LastFramePos.xyz - s0.LastFramePos.xyz);
	}

	float3 cN = refN;
	if (dot(accumCurN, accumCurN) > 1e-10) {
		cN = normalize(accumCurN);
		if (dot(cN, refN) < 0.0)
			cN = -cN;
	}

	float3 prevN = cN;
	if (dot(accumPrevN, accumPrevN) > 1e-10) {
		prevN = normalize(accumPrevN);
		if (dot(prevN, cN) < 0.0)
			prevN = -prevN;
	}

	uint nb = rp.RefNeighborIdx;
	float4 qCur;
	float4 qPrev;
	if (nb < activeCount && nb != v) {
		float3 rEdge = SimRestParticles[nb].PosBind.xyz - rPos;
		float3 rProj = rEdge - rN * dot(rEdge, rN);
		if (dot(rProj, rProj) > 1e-8) {
			float3 rT = normalize(rProj);
			float3 rB = ClothSafeNormalize(cross(rN, rT), float3(0.0, 1.0, 0.0));
			float3 cEdge = Particles[nb].Pos.xyz - st.Pos.xyz;
			float3 pEdge = Particles[nb].LastFramePos.xyz - st.LastFramePos.xyz;
			qCur = BuildFrameDeformQuat(rT, rB, rN, cEdge, cN);
			qPrev = BuildFrameDeformQuat(rT, rB, rN, pEdge, prevN);
		} else {
			qCur = ClothQuatFromTwoUnitVecs(rN, cN);
			qPrev = ClothQuatFromTwoUnitVecs(rN, prevN);
		}
	} else {
		qCur = ClothQuatFromTwoUnitVecs(rN, cN);
		qPrev = ClothQuatFromTwoUnitVecs(rN, prevN);
	}

	ClothProxyVertexFrame outFrame;
	outFrame.SmoothNormal = float4(cN, 0.0);
	outFrame.DeformQuat = qCur;
	outFrame.PrevDeformQuat = qPrev;
	ProxyFrames[v] = outFrame;
}
