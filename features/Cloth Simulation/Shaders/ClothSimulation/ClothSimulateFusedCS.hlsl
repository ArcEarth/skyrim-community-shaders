#include "ClothSimulation/ClothCommon.hlsli"
#include "Common/OrgResources.hlsli"

// Single-dispatch Chaos-style Substepped XPBD solver running positions in LDS (groupshared memory).
// Fuses SkinTarget + all substeps (Predict -> Graph-Colored Stretch -> Graph-Colored Bend -> Collide/Tether)
// into 1 compute dispatch per cloth instance with zero inter-batch VRAM traffic.

#define CLOTH_FUSED_RESOURCES(X)                               \
	X(CBUFFER, ClothSimFrameCB, ClothFrame, 0)                 \
	X(SRV, StructuredBuffer<ClothSimRestParticle>, SimRestParticles, 0) \
	X(SRV, StructuredBuffer<float4>, CurBones, 1)              \
	X(SRV, StructuredBuffer<ClothEdgeConstraint>, StretchConstraints, 2) \
	X(SRV, StructuredBuffer<ClothEdgeConstraint>, BendConstraints, 3)    \
	X(SRV, StructuredBuffer<uint2>, StretchBatches, 4)         \
	X(SRV, StructuredBuffer<uint2>, BendBatches, 5)            \
	X(SRV, StructuredBuffer<ClothSignedLayerConstraint>, LayerConstraints, 6) \
	X(SRV, StructuredBuffer<ClothSimTriangle>, SimTriangles, 7) \
	X(SRV, StructuredBuffer<float4>, SelfColData, 8)           \
	X(UAV, RWStructuredBuffer<ClothSimParticleState>, Particles, 0)
ORG_PUSH_BLOCK(CLOTH_FUSED_RESOURCES(ORG_HANDLE))
CLOTH_FUSED_RESOURCES(ORG_RESOURCE)

static const uint CLOTH_FUSED_THREADS = 256u;
static const uint CLOTH_FUSED_MAX_PARTICLES = 1024u;
static const uint CLOTH_SC_HASH_BUCKETS = 256u;
static const uint CLOTH_SC_MAX_ITEMS = CLOTH_FUSED_MAX_PARTICLES;

groupshared float4 gsPos[CLOTH_FUSED_MAX_PARTICLES];  // xyz = actor-local position, w = invMass (16 KB)
groupshared uint gsHashStart[CLOTH_SC_HASH_BUCKETS];  // 1 KB
groupshared uint gsHashCount[CLOTH_SC_HASH_BUCKETS];  // 1 KB
groupshared uint gsScanTmp[CLOTH_SC_HASH_BUCKETS];    // 1 KB
groupshared uint gsHashIds[CLOTH_SC_MAX_ITEMS];       // 4 KB (Total LDS = 23 KB < 32 KB cap)

uint ClothSelfColHashCell(int3 c)
{
	return (((uint)c.x * 73856093u) ^ ((uint)c.y * 19349663u) ^ ((uint)c.z * 83492791u)) & (CLOTH_SC_HASH_BUCKETS - 1u);
}

bool ClothMarkBucketVisited(inout uint v0, inout uint v1, inout uint v2, inout uint v3, inout uint v4, inout uint v5, inout uint v6, inout uint v7, uint h)
{
	uint word = h >> 5u;
	uint bit = 1u << (h & 31u);
	bool seen = false;
	if (word == 0u) { seen = (v0 & bit) != 0u; v0 |= bit; }
	else if (word == 1u) { seen = (v1 & bit) != 0u; v1 |= bit; }
	else if (word == 2u) { seen = (v2 & bit) != 0u; v2 |= bit; }
	else if (word == 3u) { seen = (v3 & bit) != 0u; v3 |= bit; }
	else if (word == 4u) { seen = (v4 & bit) != 0u; v4 |= bit; }
	else if (word == 5u) { seen = (v5 & bit) != 0u; v5 |= bit; }
	else if (word == 6u) { seen = (v6 & bit) != 0u; v6 |= bit; }
	else { seen = (v7 & bit) != 0u; v7 |= bit; }
	return seen;
}

float3 ComputeSubstepInertiaStep(float3 frameStartPos, bool useSubsteppedInertia)
{
	if (!useSubsteppedInertia)
		return float3(0.0, 0.0, 0.0);
	float inertiaScale = saturate(ORG_CB(ClothFrame).SolverParams0.z);
	float maxInertiaStep = max(ORG_CB(ClothFrame).SolverParams0.w, 1.0);
	float3 posInNewRoot = mul(ORG_CB(ClothFrame).DeltaRootLocal, float4(frameStartPos, 1.0));
	float3 deltaPos = (posInNewRoot - frameStartPos) * inertiaScale;
	float deltaLen = length(deltaPos);
	if (deltaLen > maxInertiaStep) {
		deltaPos *= (maxInertiaStep / deltaLen);
	}
	float invSub = 1.0 / max((float)ORG_CB(ClothFrame).BatchCounts.w, 1.0);
	float3 stepVec = deltaPos * invSub;
	float subLenSq = dot(stepVec, stepVec);
	if (subLenSq > 4.0) {
		stepVec *= 2.0 * rsqrt(subLenSq);
	}
	return stepVec;
}

void SolveEdgeBatchLDS(
	StructuredBuffer<ClothEdgeConstraint> constraints,
	uint batchOffset,
	uint batchCount,
	float baseCompliance,
	float invSubDtSq,
	uint tid)
{
	[loop]
	for (uint localIdx = tid; localIdx < batchCount; localIdx += CLOTH_FUSED_THREADS) {
		ClothEdgeConstraint c = constraints[batchOffset + localIdx];
		float4 p0 = gsPos[c.V0];
		float4 p1 = gsPos[c.V1];

		float w0 = p0.w;
		float w1 = p1.w;
		float wSum = w0 + w1;
		if (wSum <= 0.0)
			continue;

		float3 delta = p1.xyz - p0.xyz;
		float lenSq = dot(delta, delta);
		if (lenSq < 1e-10)
			continue;

		float len = sqrt(lenSq);
		float C = len - c.RestLength;
		float alphaTilde = (baseCompliance * c.ComplianceScale) * invSubDtSq;
		float denom = wSum + alphaTilde;
		if (denom <= 1e-10)
			continue;

		float lambda = -C / denom;
		float3 corr = (delta / len) * lambda;

		if (w0 > 0.0)
			gsPos[c.V0].xyz = p0.xyz - corr * w0;
		if (w1 > 0.0)
			gsPos[c.V1].xyz = p1.xyz + corr * w1;
	}
}

[numthreads(CLOTH_FUSED_THREADS, 1, 1)]
void main(uint3 groupThreadID : SV_GroupThreadID)
{
	uint tid = groupThreadID.x;
	uint activeCount = min(ORG_CB(ClothFrame).Counts.x, CLOTH_FUSED_MAX_PARTICLES);
	uint boneCount = ORG_CB(ClothFrame).Counts.z;
	uint boneBase = ORG_CB(ClothFrame).BoneSlice.x;
	bool doReset = (ORG_CB(ClothFrame).Flags.x | ORG_CB(ClothFrame).Flags.y) != 0u;
	uint solverFeatureFlags = (uint)round(max(ORG_CB(ClothFrame).ClothPetticoatParams.y, 0.0));
	bool useSubsteppedInertia = (solverFeatureFlags & 1u) != 0u;
	bool useAntiTunneling = (solverFeatureFlags & 2u) != 0u;
	bool useTrapUnwind = (solverFeatureFlags & 4u) != 0u;

	// 1. SkinTarget phase: update skinned target & inertia, populate gsPos in LDS and L1-cached Particles
	[loop]
	for (uint idx = tid; idx < activeCount; idx += CLOTH_FUSED_THREADS) {
		ClothSimRestParticle rp = SimRestParticles[idx];
		float3x4 curMat = ClothBlendBoneMatrix(CurBones, boneBase, rp.BoneIndices, rp.BoneWeights, boneCount);
		float3x3 curRot = float3x3(curMat[0].xyz, curMat[1].xyz, curMat[2].xyz);

		float3 targetPos = mul(curMat, float4(rp.PosBind.xyz, 1.0));
		float3 targetNormal = ClothSafeNormalize(mul(curRot, rp.NormalBind.xyz), float3(0.0, -1.0, 0.0));

		float invMass = rp.PosBind.w;
		float maxDist = rp.NormalBind.w;
		float tetherLen = rp.TetherData.x;
		float backstopDepth = rp.TetherData.y;

		ClothSimParticleState st;
		if (doReset) {
			st.Pos = float4(targetPos, invMass);
			st.PrevSubPos = float4(targetPos, 0.0);
			st.Vel = float4(0.0, 0.0, 0.0, 0.0);
			st.LastFramePos = float4(targetPos, 0.0);
			st.TargetPos = float4(targetPos, maxDist);
			st.PrevTargetPos = float4(targetPos, backstopDepth);
			st.TargetNormal = float4(targetNormal, tetherLen);
		} else {
			st = Particles[idx];
			st.LastFramePos = float4(st.Pos.xyz, 0.0);
			st.PrevTargetPos = float4(st.TargetPos.xyz, backstopDepth);
			st.TargetPos = float4(targetPos, maxDist);
			st.TargetNormal = float4(targetNormal, tetherLen);
			st.Pos.w = invMass;

			if (invMass <= 0.0) {
				st.Pos.xyz = st.PrevTargetPos.xyz;
				st.PrevSubPos.xyz = st.PrevTargetPos.xyz;
				st.Vel.xyz = 0.0;
			} else {
				float inertiaScale = saturate(ORG_CB(ClothFrame).SolverParams0.z);
				float maxInertiaStep = max(ORG_CB(ClothFrame).SolverParams0.w, 1.0);
				float3 posInNewRoot = mul(ORG_CB(ClothFrame).DeltaRootLocal, float4(st.Pos.xyz, 1.0));
				float3 deltaPos = (posInNewRoot - st.Pos.xyz) * inertiaScale;
				float deltaLen = length(deltaPos);
				if (deltaLen > maxInertiaStep) {
					deltaPos *= (maxInertiaStep / deltaLen);
				}
				if (!useSubsteppedInertia) {
					st.Pos.xyz += deltaPos;
				}
				st.PrevSubPos.xyz = st.Pos.xyz;

				float3x3 deltaRot = float3x3(
					ORG_CB(ClothFrame).DeltaRootLocal[0].xyz,
					ORG_CB(ClothFrame).DeltaRootLocal[1].xyz,
					ORG_CB(ClothFrame).DeltaRootLocal[2].xyz);
				float3 rotVel = mul(deltaRot, st.Vel.xyz);
				st.Vel.xyz = lerp(st.Vel.xyz, rotVel, inertiaScale);
			}
		}

		gsPos[idx] = st.Pos;
		Particles[idx] = st;
	}

	GroupMemoryBarrierWithGroupSync();

	float subDt = ORG_CB(ClothFrame).SolverParams0.y;
	uint substeps = ORG_CB(ClothFrame).BatchCounts.w;

	// 2. Substepped XPBD loop: Predict -> LDS Stretch/Bend batches -> Collide/Tether
	if (!doReset && subDt > 1e-6 && substeps > 0u) {
		float safeSubDt = max(subDt, 1e-4);
		float invSubDtSq = 1.0 / (safeSubDt * safeSubDt);
		float stretchCompliance = ORG_CB(ClothFrame).FusedParams.x;
		float bendCompliance = ORG_CB(ClothFrame).FusedParams.y;
		uint stretchBatchCount = ORG_CB(ClothFrame).BatchCounts.x;
		uint bendBatchCount = ORG_CB(ClothFrame).BatchCounts.y;
		float maxSpeed = max(ORG_CB(ClothFrame).SolverParams1.w, 50.0);
		float maxSpeedSq = maxSpeed * maxSpeed;
		float3 gravityLocal = ORG_CB(ClothFrame).GravityLocal.xyz;
		float dampingRate = max(ORG_CB(ClothFrame).GravityLocal.w, 0.0);
		float3 windLocal = ORG_CB(ClothFrame).WindLocal.xyz;
		float windMag = length(windLocal);
		float gust = ORG_CB(ClothFrame).WindLocal.w;
		float simTime = ORG_CB(ClothFrame).FloorAndTime.y;
		float floorZ = ORG_CB(ClothFrame).FloorAndTime.x;
		float tetherSlack = 1.0 + ORG_CB(ClothFrame).FloorAndTime.w;
		float maxDistScale = max(ORG_CB(ClothFrame).CollideParams.x, 0.05);
		float backstopStrength = saturate(ORG_CB(ClothFrame).CollideParams.y);
		float margin = max(ORG_CB(ClothFrame).CollideParams.z, 0.0);
		float seamFadeDist = ORG_CB(ClothFrame).FusedParams.z;
		float frictionDecay = exp(-saturate(ORG_CB(ClothFrame).CollideParams.w) * 18.0 * safeSubDt);
		uint capsuleCount = min(ORG_CB(ClothFrame).Counts.w, CLOTH_MAX_CAPSULES);
		float4 waterParams = ORG_CB(ClothFrame).ClothWaterParams;
		float4 solverParams1 = ORG_CB(ClothFrame).SolverParams1;
		float4 pettiParams = ORG_CB(ClothFrame).ClothPetticoatParams;
		float4 bodyCenter = ORG_CB(ClothFrame).ClothBodyCenter;
		uint selfCapCount = ORG_CB(ClothFrame).BoneSlice.z;
		uint envPlaneCount = min(ORG_CB(ClothFrame).BoneSlice.y, CLOTH_MAX_ENV_PLANES);
		uint forceCount = min(ORG_CB(ClothFrame).BoneSlice.w, CLOTH_MAX_FORCE_FIELDS);
		float overfitFrac = saturate(ORG_CB(ClothFrame).FusedParams.w);
		uint bodyCoreCount = (uint)round(max(pettiParams.w, 0.0));
		uint scMode = ORG_CB(ClothFrame).ClothSelfColCounts.x;
		uint scStride = max(ORG_CB(ClothFrame).ClothSelfColCounts.z, 1u);
		float4 scParams = ORG_CB(ClothFrame).ClothSelfColParams;

		[loop]
		for (uint s = 0u; s < substeps; ++s) {
			float alpha = (float)(s + 1u) / (float)substeps;

			// 2a. Predict
			[loop]
			for (uint idxP = tid; idxP < activeCount; idxP += CLOTH_FUSED_THREADS) {
				float4 p = gsPos[idxP];
				ClothSimParticleState st = Particles[idxP];
				float3 subTarget = lerp(st.PrevTargetPos.xyz, st.TargetPos.xyz, alpha);

				if (p.w <= 0.0) {
					st.PrevSubPos.xyz = p.xyz;
					st.Vel.xyz = 0.0;
					gsPos[idxP].xyz = subTarget;
					Particles[idxP].PrevSubPos.xyz = p.xyz;
					Particles[idxP].Vel.xyz = 0.0;
				} else {
					float windWeight = SimRestParticles[idxP].TetherData.w;
					float phase = simTime * 3.1 + dot(p.xyz, float3(0.09, 0.07, 0.13));
					float3 turb = float3(
						sin(phase) + 0.4 * sin(phase * 2.3 + 1.1),
						cos(phase * 1.17 + 0.7) + 0.35 * sin(phase * 2.9),
						0.25 * sin(phase * 1.7 + 2.0));
					float submerge = (waterParams.w > 0.5) ? saturate((waterParams.x - p.z) / 10.0) : 0.0;
					float3 localWind = (windLocal + turb * (windMag * (0.28 + 0.45 * gust) + 12.0 * gust)) * (windWeight * (1.0 - submerge));
					if (submerge > 0.001) {
						float wPhase = simTime * 1.1 + dot(p.xyz, float3(0.06, 0.05, 0.08));
						float3 waterCurrent = float3(
							sin(wPhase) + 0.35 * sin(wPhase * 1.7 + 0.9),
							cos(wPhase * 0.93 + 0.4),
							0.30 * sin(wPhase * 1.3 + 1.4));
						localWind += waterCurrent * (18.0 * submerge);
					}

					float3 relVel = localWind - st.Vel.xyz;
					float3 n = ClothSafeNormalize(st.TargetNormal.xyz, float3(0.0, -1.0, 0.0));
					float vn = dot(relVel, n);
					float3 aeroAccel = relVel * solverParams1.x + n * (vn * solverParams1.y);
					float3 animAccel = (subTarget - p.xyz) * solverParams1.z;

					// Gameplay radial blast & directional shout/projectile force fields
					float3 forceAccel = float3(0.0, 0.0, 0.0);
					[loop]
					for (uint fi = 0u; fi < forceCount; ++fi) {
						float4 fPosR = ORG_CB(ClothFrame).ClothForcePosRadius[fi];
						float4 fDirS = ORG_CB(ClothFrame).ClothForceDirStrength[fi];
						float radius = max(fPosR.w, 1.0);
						float3 toVert = p.xyz - fPosR.xyz;
						float distSq = dot(toVert, toVert);
						if (distSq < radius * radius) {
							float dist = sqrt(distSq);
							float falloff = 1.0 - dist / radius;
							falloff *= falloff;
							float3 radialDir = dist > 1e-4 ? (toVert / dist) : float3(0.0, 0.0, 1.0);
							float dirLenSq = dot(fDirS.xyz, fDirS.xyz);
							float3 pushDir = (dirLenSq > 0.25)
								? ClothSafeNormalize(lerp(radialDir, fDirS.xyz, 0.78), fDirS.xyz)
								: ClothSafeNormalize(radialDir + float3(0.0, 0.0, 0.25), radialDir);
							forceAccel += pushDir * (fDirS.w * falloff * windWeight);
						}
					}

					float3 effGrav = lerp(gravityLocal, gravityLocal * 0.12 + float3(0.0, 0.0, waterParams.y), submerge);
					float effDamp = exp(-(dampingRate + submerge * waterParams.z) * subDt);
					float3 vel = st.Vel.xyz * effDamp + (effGrav + aeroAccel + animAccel + forceAccel) * subDt;
					float speedSq = dot(vel, vel);
					if (speedSq > maxSpeedSq) {
						vel *= maxSpeed * rsqrt(speedSq);
					}

					float3 basePos = p.xyz + ComputeSubstepInertiaStep(st.LastFramePos.xyz, useSubsteppedInertia);
					Particles[idxP].PrevSubPos.xyz = basePos;
					Particles[idxP].Vel.xyz = vel;
					gsPos[idxP].xyz = basePos + vel * subDt;
				}
			}

			GroupMemoryBarrierWithGroupSync();

			// 2b. Graph-colored Stretch + Double-Shell Thickness batches (100% in LDS!)
			[loop]
			for (uint bi = 0u; bi < stretchBatchCount; ++bi) {
				uint2 batch = StretchBatches[bi];
				SolveEdgeBatchLDS(StretchConstraints, batch.x, batch.y, stretchCompliance, invSubDtSq, tid);
				GroupMemoryBarrierWithGroupSync();
			}

			// 2c. Graph-colored Bending batches (100% in LDS!)
			[loop]
			for (uint bj = 0u; bj < bendBatchCount; ++bj) {
				uint2 batch = BendBatches[bj];
				SolveEdgeBatchLDS(BendConstraints, batch.x, batch.y, bendCompliance, invSubDtSq, tid);
				GroupMemoryBarrierWithGroupSync();
			}

			// 2d. LRA Tethers, Max-Distance, Backstop, Tapered Capsules, Floor, Velocity Update
			[loop]
			for (uint idxC = tid; idxC < activeCount; idxC += CLOTH_FUSED_THREADS) {
				float4 p = gsPos[idxC];
				if (p.w <= 0.0)
					continue;

				ClothSimParticleState st = Particles[idxC];
				float3 pos = p.xyz;
				float3 subTarget = lerp(st.PrevTargetPos.xyz, st.TargetPos.xyz, alpha);
				bool collided = false;

				uint anchorIdx = SimRestParticles[idxC].TetherAnchor;
				float tetherLen = st.TargetNormal.w * tetherSlack;
				if (anchorIdx < activeCount && tetherLen > 0.001) {
					float3 anchorPos = gsPos[anchorIdx].xyz;
					float3 toVert = pos - anchorPos;
					float distSq = dot(toVert, toVert);
					if (distSq > tetherLen * tetherLen) {
						pos = anchorPos + toVert * (tetherLen * rsqrt(distSq));
					}
				}

				float maxDist = st.TargetPos.w * maxDistScale;
				if (maxDist > 0.001) {
					float3 offset = pos - subTarget;
					float distSq = dot(offset, offset);
					if (distSq > maxDist * maxDist) {
						pos = subTarget + offset * (maxDist * rsqrt(distSq));
					}
				}

				if (backstopStrength > 0.001) {
					float3 n = ClothSafeNormalize(st.TargetNormal.xyz, float3(0.0, -1.0, 0.0));
					float3 radialOut = float3(subTarget.x, subTarget.y, 0.0);
					if (dot(n, radialOut) > 0.0) {
						float signedDist = dot(pos - subTarget, n);
						if (signedDist < -st.PrevTargetPos.w) {
							pos += n * ((-st.PrevTargetPos.w - signedDist) * backstopStrength);
							collided = true;
						}
					}
				}

				float seamFactor = (seamFadeDist > 0.01 && st.TargetNormal.w > 0.001) ? smoothstep(0.0, seamFadeDist, st.TargetNormal.w) : 1.0;
				float effMargin = margin * seamFactor;
				float extMargin = max(effMargin, margin * 0.5);
				float radiusAtten = 1.0 - overfitFrac * (1.0 - seamFactor);

				// Soft adaptive petticoat / crinoline support (elastic push-out, no friction stick)
				float pettiStiff = saturate(pettiParams.x);
				if (pettiStiff > 0.001) {
					float pettiBlend = saturate(pettiStiff * 0.45) * seamFactor;
					[unroll]
					for (uint pc = 0u; pc < 2u; ++pc) {
						float3 pp0 = ORG_CB(ClothFrame).ClothPetticoatCapsules[pc].P0Radius0.xyz;
						float pr0 = ORG_CB(ClothFrame).ClothPetticoatCapsules[pc].P0Radius0.w;
						float3 pp1 = ORG_CB(ClothFrame).ClothPetticoatCapsules[pc].P1Radius1.xyz;
						float pr1 = ORG_CB(ClothFrame).ClothPetticoatCapsules[pc].P1Radius1.w;
						if (pr0 <= 0.01 && pr1 <= 0.01)
							continue;
						float3 pseg = pp1 - pp0;
						float psegLenSq = dot(pseg, pseg);
						float pt = psegLenSq > 1e-6 ? saturate(dot(pos - pp0, pseg) / psegLenSq) : 0.0;
						float3 pclosest = pp0 + pseg * pt;
						float pradius = lerp(pr0, pr1, pt);
						float3 pdiff = pos - pclosest;
						float pdistSq = dot(pdiff, pdiff);
						if (pdistSq < pradius * pradius) {
							float pdist = sqrt(max(pdistSq, 1e-8));
							float3 ppush = pdistSq > 1e-8 ? (pdiff / pdist) : float3(0.0, -1.0, 0.0);
							pos += ppush * ((pradius - pdist) * pettiBlend);
						}
					}
				}

				float3 prevSub = st.PrevSubPos.xyz;
				[loop]
				for (uint ci = 0u; ci < capsuleCount; ++ci) {
					float3 p0 = ORG_CB(ClothFrame).Capsules[ci].P0Radius0.xyz;
					float r0 = ORG_CB(ClothFrame).Capsules[ci].P0Radius0.w;
					float3 p1 = ORG_CB(ClothFrame).Capsules[ci].P1Radius1.xyz;
					float r1 = ORG_CB(ClothFrame).Capsules[ci].P1Radius1.w;

					float3 seg = p1 - p0;
					float segLenSq = dot(seg, seg);
					float t = segLenSq > 1e-6 ? saturate(dot(pos - p0, seg) / segLenSq) : 0.0;
					float3 closest = p0 + seg * t;
					bool isExternal = (selfCapCount > 0u && ci >= selfCapCount);
					bool isBodyCore = (ci < bodyCoreCount);
					float radius = isExternal ? (lerp(r0, r1, t) + extMargin) : (lerp(r0, r1, t) * radiusAtten + effMargin);

					float3 diff = pos - closest;
					float distSq = dot(diff, diff);
					if (distSq < radius * radius) {
						float3 rawDir = distSq > 1e-8 ? (diff * rsqrt(distSq)) : float3(0.0, -1.0, 0.0);
						float3 pushDir = rawDir;
						if (useAntiTunneling && isBodyCore && distSq < (0.45 * radius) * (0.45 * radius)) {
							float3 targetDiff = subTarget - closest;
							if (dot(targetDiff, targetDiff) > 4.0) {
								float3 restDir = normalize(targetDiff);
								if (dot(rawDir, restDir) < -0.50) {
									pushDir = ClothSafeNormalize(lerp(rawDir, restDir, 0.55), restDir);
								}
							}
						}
						pos = closest + pushDir * radius;
						collided = true;
					} else if (useAntiTunneling && isBodyCore) {
						float3 stepVec = pos - prevSub;
						if (dot(stepVec, stepVec) > 1.0) {
							float3 midPos = 0.5 * (prevSub + pos);
							float tMid = segLenSq > 1e-6 ? saturate(dot(midPos - p0, seg) / segLenSq) : 0.0;
							float3 closestMid = p0 + seg * tMid;
							if (dot(pos - closestMid, prevSub - closestMid) < 0.0) {
								float3 midDiff = midPos - closestMid;
								float coreR = radius * 0.70;
								if (dot(midDiff, midDiff) < coreR * coreR) {
									float3 entryDir = ClothSafeNormalize(prevSub - closestMid, float3(0.0, 1.0, 0.0));
									pos = closestMid + entryDir * radius;
									collided = true;
								}
							}
						}
					}
				}

				if (useTrapUnwind && bodyCenter.w > 0.5) {
					float2 restXY = subTarget.xy - bodyCenter.xy;
					float2 curXY = pos.xy - bodyCenter.xy;
					if (dot(restXY, restXY) > 49.0 && subTarget.z < bodyCenter.z + 4.0) {
						float restLen = sqrt(dot(restXY, restXY));
						float2 restDirXY = restXY / restLen;
						float curR = sqrt(max(dot(curXY, curXY), 1e-6));
						float2 curDirXY = curR > 0.01 ? (curXY / curR) : restDirXY;
						if (dot(curDirXY, restDirXY) < -0.65) {
							float crossZ = curDirXY.x * restDirXY.y - curDirXY.y * restDirXY.x;
							float signT = (crossZ >= 0.0) ? 1.0 : -1.0;
							float2 tanXY = float2(-curDirXY.y * signT, curDirXY.x * signT);
							float safeR = max(curR, min(restLen, 10.0));
							float2 nudgedDir = normalize(curDirXY + tanXY * 0.08);
							float2 newXY = bodyCenter.xy + nudgedDir * safeR;
							float2 unwindDelta = newXY - pos.xy;
							pos.xy = newXY;
							Particles[idxC].PrevSubPos.xy += unwindDelta;
							collided = true;
						}
					}
				}

				float envMargin = effMargin * 0.5 + 0.5;
				[loop]
				for (uint pi = 0u; pi < envPlaneCount; ++pi) {
					float4 plane = ORG_CB(ClothFrame).ClothEnvPlanes[pi];
					float sd = dot(pos, plane.xyz) - plane.w;
					if (sd < envMargin) {
						pos += plane.xyz * (envMargin - sd);
						collided = true;
					}
				}

				if (pos.z < floorZ) {
					pos.z = floorZ;
					collided = true;
				}

				gsPos[idxC].xyz = pos;
				Particles[idxC].PrevSubPos.w = collided ? 1.0 : 0.0;
			}

			// 2e. Velocity-neutral soft one-sided signed layer separation
			if (pettiParams.z > 0.5) {
				GroupMemoryBarrierWithGroupSync();
				[loop]
				for (uint idxL = tid; idxL < activeCount; idxL += CLOTH_FUSED_THREADS) {
					float4 p = gsPos[idxL];
					if (p.w <= 0.0)
						continue;
					float3 prevSub = Particles[idxL].PrevSubPos.xyz;
					float didCol = Particles[idxL].PrevSubPos.w;
					float3 newVel = (p.xyz - prevSub) / safeSubDt;
					float3 corrPos = p.xyz;
					ClothSignedLayerConstraint lc = LayerConstraints[idxL];
					if (lc.InnerTriV0 < activeCount && lc.InnerTriV1 < activeCount && lc.InnerTriV2 < activeCount) {
						float3 q0 = gsPos[lc.InnerTriV0].xyz;
						float3 q1 = gsPos[lc.InnerTriV1].xyz;
						float3 q2 = gsPos[lc.InnerTriV2].xyz;
						float w0 = 1.0 - lc.BaryU - lc.BaryV;
						float3 pInner = w0 * q0 + lc.BaryU * q1 + lc.BaryV * q2;
						float3 triCross = cross(q1 - q0, q2 - q0);
						float3 avgTargetN = ClothSafeNormalize(
							w0 * Particles[lc.InnerTriV0].TargetNormal.xyz +
							lc.BaryU * Particles[lc.InnerTriV1].TargetNormal.xyz +
							lc.BaryV * Particles[lc.InnerTriV2].TargetNormal.xyz,
							float3(0.0, -1.0, 0.0));
						float3 triN = ClothSafeNormalize(triCross, avgTargetN);
						float3 baseN = (dot(triCross, triCross) < 1e-6 || dot(triN, avgTargetN) < 0.15)
							? avgTargetN
							: ClothSafeNormalize(lerp(triN, avgTargetN, 0.35), avgTargetN);
						float3 nInner = baseN * lc.SignFlip;
						float tetherD = Particles[idxL].TargetNormal.w;
						float sFactor = (seamFadeDist > 0.01 && tetherD > 0.001) ? smoothstep(0.0, seamFadeDist, tetherD) : 1.0;
						float effMinSep = lc.MinSignedSep * sFactor;
						float sd = dot(corrPos - pInner, nInner);
						if (sd < effMinSep) {
							float sepGain = p.w / (p.w + 0.00008 * invSubDtSq);
							float pushDist = min((effMinSep - sd) * sepGain, 0.25);
							corrPos += nInner * pushDist;
							float3 vInner = w0 * Particles[lc.InnerTriV0].Vel.xyz + lc.BaryU * Particles[lc.InnerTriV1].Vel.xyz + lc.BaryV * Particles[lc.InnerTriV2].Vel.xyz;
							float vRelN = dot(newVel - vInner, nInner);
							if (vRelN < 0.0) {
								newVel -= nInner * vRelN;
							}
							newVel = lerp(newVel, vInner, 0.15);
						}
					}
					if (didCol > 0.5) {
						newVel *= frictionDecay;
					}
					float speedSq = dot(newVel, newVel);
					if (speedSq > maxSpeedSq) {
						newVel *= maxSpeed * rsqrt(speedSq);
					}
					Particles[idxL].Pos.xyz = corrPos;
					Particles[idxL].Vel.xyz = newVel;
				}
				GroupMemoryBarrierWithGroupSync();
				[loop]
				for (uint idxSync = tid; idxSync < activeCount; idxSync += CLOTH_FUSED_THREADS) {
					if (gsPos[idxSync].w > 0.0)
						gsPos[idxSync].xyz = Particles[idxSync].Pos.xyz;
				}
			} else {
				[loop]
				for (uint idxV = tid; idxV < activeCount; idxV += CLOTH_FUSED_THREADS) {
					float4 p = gsPos[idxV];
					if (p.w <= 0.0)
						continue;
					float3 prevSub = Particles[idxV].PrevSubPos.xyz;
					float didCol = Particles[idxV].PrevSubPos.w;
					float3 newVel = (p.xyz - prevSub) / safeSubDt;
					if (didCol > 0.5) {
						newVel *= frictionDecay;
					}
					float speedSq = dot(newVel, newVel);
					if (speedSq > maxSpeedSq) {
						newVel *= maxSpeed * rsqrt(speedSq);
					}
					Particles[idxV].Vel.xyz = newVel;
				}
			}

			GroupMemoryBarrierWithGroupSync();

			// 2f. UE Chaos-style GPU Self-Collision — Mode 1 (Point-Point) fast path in LDS.
			// Mode 2 (Point-Triangle) runs in the dedicated multi-workgroup ClothSelfCollideTriCS pass.
			float scThickness = scParams.x;
			bool runSelfCol = (scMode == 1u && scThickness > 0.01 && (((s + 1u) % scStride == 0u) || (s + 1u == substeps)));
			[branch]
			if (runSelfCol) {
				float scFriction = saturate(scParams.y);
				float scStiff = saturate(scParams.z);
				float cellSize = max(scThickness * 2.5, 2.0);
				float invCell = 1.0 / cellSize;

				gsHashCount[tid] = 0u;
				GroupMemoryBarrierWithGroupSync();

				uint itemIters = (activeCount + CLOTH_FUSED_THREADS - 1u) / CLOTH_FUSED_THREADS;
				[loop]
				for (uint ik = 0u; ik < itemIters; ++ik) {
					uint ii = ik * CLOTH_FUSED_THREADS + tid;
					if (ii < activeCount && SelfColData[ii].x > 0.01) {
						int3 cell = (int3)floor(gsPos[ii].xyz * invCell);
						InterlockedAdd(gsHashCount[ClothSelfColHashCell(cell)], 1u);
					}
				}
				GroupMemoryBarrierWithGroupSync();

				gsHashStart[tid] = gsHashCount[tid];
				GroupMemoryBarrierWithGroupSync();
				[unroll]
				for (uint offset = 1u; offset < CLOTH_SC_HASH_BUCKETS; offset <<= 1u) {
					uint prev = (tid >= offset) ? gsHashStart[tid - offset] : 0u;
					gsScanTmp[tid] = gsHashStart[tid] + prev;
					GroupMemoryBarrierWithGroupSync();
					gsHashStart[tid] = gsScanTmp[tid];
					GroupMemoryBarrierWithGroupSync();
				}
				gsHashStart[tid] = gsHashStart[tid] - gsHashCount[tid];
				GroupMemoryBarrierWithGroupSync();

				[loop]
				for (uint sk = 0u; sk < itemIters; ++sk) {
					uint si = sk * CLOTH_FUSED_THREADS + tid;
					if (si < activeCount && SelfColData[si].x > 0.01) {
						int3 cell = (int3)floor(gsPos[si].xyz * invCell);
						uint h = ClothSelfColHashCell(cell);
						uint dst = 0u;
						InterlockedAdd(gsHashStart[h], 1u, dst);
						if (dst < CLOTH_SC_MAX_ITEMS)
							gsHashIds[dst] = si;
					}
				}
				GroupMemoryBarrierWithGroupSync();

				[loop]
				for (uint pk = 0u; pk < itemIters; ++pk) {
					uint idxSC = pk * CLOTH_FUSED_THREADS + tid;
					if (idxSC >= activeCount)
						continue;
					float4 p = gsPos[idxSC];
					float3 vel = Particles[idxSC].Vel.xyz;
					float3 corrPos = p.xyz;
					float4 scI = SelfColData[idxSC];

					if (p.w > 0.0 && scI.x > 0.01) {
						float3 bindP = SimRestParticles[idxSC].PosBind.xyz;
						int3 baseCell = (int3)floor(p.xyz * invCell);
						uint v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u, v4 = 0u, v5 = 0u, v6 = 0u, v7 = 0u;
						float3 corrSum = float3(0.0, 0.0, 0.0);
						float3 velSum = float3(0.0, 0.0, 0.0);
						float hitCount = 0.0;
						float rI = min(scThickness * scI.x, scI.y);

						[loop]
						for (int dz = -1; dz <= 1; ++dz) {
							[loop]
							for (int dy = -1; dy <= 1; ++dy) {
								[loop]
								for (int dx = -1; dx <= 1; ++dx) {
									uint h = ClothSelfColHashCell(baseCell + int3(dx, dy, dz));
									if (ClothMarkBucketVisited(v0, v1, v2, v3, v4, v5, v6, v7, h))
										continue;
									uint rawEnd = gsHashStart[h];
									uint bCnt = gsHashCount[h];
									uint bStart = (rawEnd >= bCnt) ? (rawEnd - bCnt) : 0u;
									uint bEnd = min(rawEnd, CLOTH_SC_MAX_ITEMS);

									[loop]
									for (uint bi = bStart; bi < bEnd; ++bi) {
										uint item = gsHashIds[bi];
										if (item >= activeCount || item == idxSC)
											continue;
										float4 pJ = gsPos[item];
										float4 scJ = SelfColData[item];
										float rJ = min(scThickness * scJ.x, scJ.y);
										float pairThick = rI + rJ;
										float3 diff = p.xyz - pJ.xyz;
										float dSq = dot(diff, diff);
										if (dSq >= pairThick * pairThick)
											continue;

										float3 bindJ = SimRestParticles[item].PosBind.xyz;
										float bindDist = length(bindP - bindJ);
										float effThick = pairThick;
										if (abs(scI.z - scJ.z) < 0.5) {
											if (bindDist < max(pairThick * 1.80, 2.8))
												continue;
										} else {
											effThick = min(pairThick, max(bindDist * 0.85, 0.35));
											if (dSq >= effThick * effThick)
												continue;
										}

										float dist = sqrt(max(dSq, 1e-8));
										float3 n = (dSq > 1e-8) ? (diff / dist) : ClothSafeNormalize(bindP - bindJ, float3(0.0, 0.0, 1.0));
										float pen = effThick - dist;
										float wSum = p.w + pJ.w;
										float share = (wSum > 1e-6) ? (p.w / wSum) : 0.0;
										corrSum += n * (pen * share);
										velSum += Particles[item].Vel.xyz;
										hitCount += 1.0;
									}
								}
							}
						}

						if (hitCount > 0.0) {
							float3 corr = (corrSum / hitCount) * scStiff;
							float maxStep = min(scThickness * 0.45, 0.25);
							float corrLenSq = dot(corr, corr);
							if (corrLenSq > maxStep * maxStep) {
								corr *= maxStep * rsqrt(corrLenSq);
								corrLenSq = maxStep * maxStep;
							}
							corrPos += corr;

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
						}
					}

					Particles[idxSC].Pos.xyz = corrPos;
					Particles[idxSC].PrevSubPos.xyz = vel;
				}
				GroupMemoryBarrierWithGroupSync();

				[loop]
				for (uint idxSCW = tid; idxSCW < activeCount; idxSCW += CLOTH_FUSED_THREADS) {
					if (gsPos[idxSCW].w > 0.0) {
						gsPos[idxSCW].xyz = Particles[idxSCW].Pos.xyz;
						Particles[idxSCW].Vel.xyz = Particles[idxSCW].PrevSubPos.xyz;
					}
				}
				GroupMemoryBarrierWithGroupSync();
			}
		}

		// 3. Flush final solved positions from LDS back to Particles
		[loop]
		for (uint idxF = tid; idxF < activeCount; idxF += CLOTH_FUSED_THREADS) {
			Particles[idxF].Pos.xyz = gsPos[idxF].xyz;
		}
	}
}
