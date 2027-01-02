#include "ClothSimulation/ClothCommon.hlsli"
#include "Common/OrgResources.hlsli"

// Fast multi-workgroup UE Chaos-style Point-Triangle self-collision solver.
// Cooperatively tiles 64 deformed proxy triangles into LDS (~4.5 KB -> high CU occupancy)
// so every active cloth particle is tested in parallel across all GPU compute units.

#define CLOTH_SC_TRI_RESOURCES(X)                                      \
	X(CBUFFER, ClothSimFrameCB, ClothFrame, 0)                         \
	X(SRV, StructuredBuffer<ClothSimParticleState>, ParticlesIn, 0)    \
	X(SRV, StructuredBuffer<ClothSimRestParticle>, SimRestParticles, 1) \
	X(SRV, StructuredBuffer<ClothSimTriangle>, SimTriangles, 2)        \
	X(SRV, StructuredBuffer<float4>, SelfColData, 3)                   \
	X(UAV, RWStructuredBuffer<ClothSelfColScratch>, ScratchOut, 0)
ORG_PUSH_BLOCK(CLOTH_SC_TRI_RESOURCES(ORG_HANDLE))
CLOTH_SC_TRI_RESOURCES(ORG_RESOURCE)

static const uint SC_TILE = 64u;

groupshared float3 gsTriA[SC_TILE];
groupshared float3 gsTriB[SC_TILE];
groupshared float3 gsTriC[SC_TILE];
groupshared float3 gsTriMin[SC_TILE];
groupshared float3 gsTriMax[SC_TILE];
groupshared uint4 gsTriIdx[SC_TILE];  // xyz = V0, V1, V2, w = participates (0/1)

[numthreads(SC_TILE, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupThreadID : SV_GroupThreadID)
{
	uint idx = dispatchThreadID.x;
	uint gtid = groupThreadID.x;
	uint activeCount = ORG_CB(ClothFrame).Counts.x;
	uint triCount = ORG_CB(ClothFrame).ClothSelfColCounts.y;
	uint scratchOffset = ORG_CB(ClothFrame).OutputSlice.y;
	float scThickness = ORG_CB(ClothFrame).ClothSelfColParams.x;
	float scFriction = saturate(ORG_CB(ClothFrame).ClothSelfColParams.y);
	float scStiff = saturate(ORG_CB(ClothFrame).ClothSelfColParams.z);
	float maxSpeed = max(ORG_CB(ClothFrame).SolverParams1.w, 50.0);
	float maxSpeedSq = maxSpeed * maxSpeed;

	bool activeThread = (idx < activeCount);
	float4 p = float4(0.0, 0.0, 0.0, 0.0);
	float3 vel = float3(0.0, 0.0, 0.0);
	float3 bindP = float3(0.0, 0.0, 0.0);
	float3 prevSubI = float3(0.0, 0.0, 0.0);
	float4 scI = float4(0.0, 0.0, 0.0, 0.0);
	bool participate = false;

	if (activeThread) {
		p = ParticlesIn[idx].Pos;
		vel = ParticlesIn[idx].Vel.xyz;
		scI = SelfColData[idx];
		if (p.w > 0.0 && scI.x > 0.01 && scThickness > 0.01) {
			participate = true;
			bindP = SimRestParticles[idx].PosBind.xyz;
			prevSubI = ParticlesIn[idx].PrevSubPos.xyz;
		}
	}

	float3 corrSum = float3(0.0, 0.0, 0.0);
	float3 velSum = float3(0.0, 0.0, 0.0);
	float hitCount = 0.0;
	float aabbMargin = scThickness * 2.0;

	[loop]
	for (uint tileBase = 0u; tileBase < triCount; tileBase += SC_TILE) {
		uint triIdx = tileBase + gtid;
		if (triIdx < triCount) {
			ClothSimTriangle tr = SimTriangles[triIdx];
			bool valid = (tr.V0 < activeCount && tr.V1 < activeCount && tr.V2 < activeCount);
			if (valid) {
				float maxW = max(SelfColData[tr.V0].x, max(SelfColData[tr.V1].x, SelfColData[tr.V2].x));
				if (maxW > 0.01) {
					float3 ta = ParticlesIn[tr.V0].Pos.xyz;
					float3 tb = ParticlesIn[tr.V1].Pos.xyz;
					float3 tc = ParticlesIn[tr.V2].Pos.xyz;
					gsTriA[gtid] = ta;
					gsTriB[gtid] = tb;
					gsTriC[gtid] = tc;
					gsTriMin[gtid] = min(ta, min(tb, tc)) - aabbMargin;
					gsTriMax[gtid] = max(ta, max(tb, tc)) + aabbMargin;
					gsTriIdx[gtid] = uint4(tr.V0, tr.V1, tr.V2, 1u);
				} else {
					gsTriIdx[gtid] = uint4(0u, 0u, 0u, 0u);
				}
			} else {
				gsTriIdx[gtid] = uint4(0u, 0u, 0u, 0u);
			}
		} else {
			gsTriIdx[gtid] = uint4(0u, 0u, 0u, 0u);
		}

		GroupMemoryBarrierWithGroupSync();

		if (participate) {
			[loop]
			for (uint k = 0u; k < SC_TILE; ++k) {
				uint4 ti = gsTriIdx[k];
				if (ti.w == 0u || idx == ti.x || idx == ti.y || idx == ti.z)
					continue;

				if (any(p.xyz < gsTriMin[k]) || any(p.xyz > gsTriMax[k]))
					continue;

				float3 a = gsTriA[k];
				float3 b = gsTriB[k];
				float3 c = gsTriC[k];

				float3 bary;
				float3 closest = ClothClosestPointOnTriangle(p.xyz, a, b, c, bary);
				float4 sc0 = SelfColData[ti.x];
				float4 sc1 = SelfColData[ti.y];
				float4 sc2 = SelfColData[ti.z];
				float triScW = bary.x * sc0.x + bary.y * sc1.x + bary.z * sc2.x;
				if (triScW <= 0.01)
					continue;

				float pairThick = scThickness * (scI.x + triScW);
				float3 diff = p.xyz - closest;
				float dSq = dot(diff, diff);
				if (dSq >= pairThick * pairThick)
					continue;

				float3 bindA = SimRestParticles[ti.x].PosBind.xyz;
				float3 bindB = SimRestParticles[ti.y].PosBind.xyz;
				float3 bindC = SimRestParticles[ti.z].PosBind.xyz;
				float3 bindClosest = bary.x * bindA + bary.y * bindB + bary.z * bindC;
				float bindDist = length(bindP - bindClosest);
				bool sameShell = (abs(scI.z - sc0.z) < 0.5 || abs(scI.z - sc1.z) < 0.5 || abs(scI.z - sc2.z) < 0.5);
				float effThick = pairThick;
				if (sameShell) {
					float avgEdge = (length(bindB - bindA) + length(bindC - bindB) + length(bindA - bindC)) * (1.0 / 3.0);
					if (bindDist < max(pairThick * 1.75, max(2.4, avgEdge * 0.85)))
						continue;
				} else {
					effThick = min(pairThick, max(bindDist * 0.85, 0.35));
					if (dSq >= effThick * effThick)
						continue;
				}

				float3 triN = ClothSafeNormalize(cross(b - a, c - a), float3(0.0, 0.0, 1.0));
				float3 prevTriClosest =
					bary.x * ParticlesIn[ti.x].PrevSubPos.xyz +
					bary.y * ParticlesIn[ti.y].PrevSubPos.xyz +
					bary.z * ParticlesIn[ti.z].PrevSubPos.xyz;
				float sdPrev = dot(prevSubI - prevTriClosest, triN);
				float sdCur = dot(p.xyz - closest, triN);
				float3 n;
				float pen;
				bool handledBindSide = false;
				if (!sameShell && bindDist < 5.0) {
					float3 bindTriN = ClothSafeNormalize(cross(bindB - bindA, bindC - bindA), float3(0.0, 0.0, 1.0));
					float bindSide = dot(bindP - bindClosest, bindTriN);
					if (abs(bindSide) > 0.05) {
						n = (bindSide >= 0.0) ? triN : -triN;
						if (sdCur * bindSide < 0.0) {
							pen = effThick + abs(sdCur);
						} else {
							pen = effThick - abs(sdCur);
							if (pen <= 0.0)
								continue;
						}
						handledBindSide = true;
					}
				}
				if (!handledBindSide) {
					if (sdPrev * sdCur < 0.0 && abs(sdPrev) > 0.05) {
						n = (sdPrev >= 0.0) ? triN : -triN;
						pen = effThick + abs(sdCur);
					} else {
						float dist = sqrt(max(dSq, 1e-8));
						n = (dSq > 1e-8) ? (diff / dist) : ((sdPrev >= 0.0) ? triN : -triN);
						pen = effThick - dist;
					}
				}

				float wTri =
					bary.x * ParticlesIn[ti.x].Pos.w +
					bary.y * ParticlesIn[ti.y].Pos.w +
					bary.z * ParticlesIn[ti.z].Pos.w;
				float wSum = p.w + wTri;
				float share = (wSum > 1e-6) ? (p.w / wSum) : 0.0;
				corrSum += n * (pen * share);
				velSum +=
					bary.x * ParticlesIn[ti.x].Vel.xyz +
					bary.y * ParticlesIn[ti.y].Vel.xyz +
					bary.z * ParticlesIn[ti.z].Vel.xyz;
				hitCount += 1.0;
			}
		}

		GroupMemoryBarrierWithGroupSync();
	}

	if (!activeThread)
		return;

	ClothSelfColScratch outVal;
	if (participate && hitCount > 0.0) {
		float3 corr = (corrSum / hitCount) * scStiff;
		float maxStep = min(scThickness * 0.65, 0.35);
		float corrLenSq = dot(corr, corr);
		if (corrLenSq > maxStep * maxStep) {
			corr *= maxStep * rsqrt(corrLenSq);
			corrLenSq = maxStep * maxStep;
		}
		float3 corrPos = p.xyz + corr;

		if (corrLenSq > 1e-8) {
			float3 cn = corr * rsqrt(corrLenSq);
			float3 avgVel = velSum / hitCount;
			float3 relVel = vel - avgVel;
			float vn = dot(relVel, cn);
			if (vn < 0.0) {
				relVel -= cn * vn;
			}
			float3 vt = relVel - cn * dot(relVel, cn);
			relVel -= vt * scFriction;
			vel = avgVel + relVel;
			float speedSq = dot(vel, vel);
			if (speedSq > maxSpeedSq) {
				vel *= maxSpeed * rsqrt(speedSq);
			}
		}

		outVal.Pos = float4(corrPos, 1.0);
		outVal.Vel = float4(vel, 0.0);
	} else {
		outVal.Pos = float4(p.xyz, 0.0);
		outVal.Vel = float4(vel, 0.0);
	}
	ScratchOut[scratchOffset + idx] = outVal;
}
