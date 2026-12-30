#include "ClothSimulation/ClothCommon.hlsli"

// Single-dispatch Chaos-style Substepped XPBD solver running positions in LDS (groupshared memory).
// Fuses SkinTarget + all substeps (Predict -> Graph-Colored Stretch -> Graph-Colored Bend -> Collide/Tether)
// into 1 compute dispatch per cloth instance with zero substepCB updates and zero inter-batch VRAM traffic.

static const uint CLOTH_FUSED_THREADS = 256u;
static const uint CLOTH_FUSED_MAX_PARTICLES = 1024u;

StructuredBuffer<ClothSimRestParticle> SimRestParticles : register(t0);
StructuredBuffer<float4> CurBones : register(t1);
StructuredBuffer<ClothEdgeConstraint> StretchConstraints : register(t2);
StructuredBuffer<ClothEdgeConstraint> BendConstraints : register(t3);
StructuredBuffer<uint2> StretchBatches : register(t4);
StructuredBuffer<uint2> BendBatches : register(t5);

RWStructuredBuffer<ClothSimParticleState> Particles : register(u0);

groupshared float4 gsPos[CLOTH_FUSED_MAX_PARTICLES];  // xyz = actor-local position, w = invMass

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
	uint activeCount = min(Counts.x, CLOTH_FUSED_MAX_PARTICLES);
	uint boneCount = Counts.z;
	bool doReset = (Flags.x != 0u || Flags.y != 0u);

	// 1. SkinTarget phase: update skinned target & inertia, populate gsPos in LDS and L1-cached Particles
	[loop]
	for (uint idx = tid; idx < activeCount; idx += CLOTH_FUSED_THREADS) {
		ClothSimRestParticle rp = SimRestParticles[idx];
		float3x4 curMat = ClothBlendBoneMatrix(CurBones, rp.BoneIndices, rp.BoneWeights, boneCount);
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
				float inertiaScale = saturate(SolverParams0.z);
				float maxInertiaStep = max(SolverParams0.w, 1.0);
				float3 posInNewRoot = mul(DeltaRootLocal, float4(st.Pos.xyz, 1.0));
				float3 deltaPos = (posInNewRoot - st.Pos.xyz) * inertiaScale;
				float deltaLen = length(deltaPos);
				if (deltaLen > maxInertiaStep) {
					deltaPos *= (maxInertiaStep / deltaLen);
				}
				st.Pos.xyz += deltaPos;
				st.PrevSubPos.xyz = st.Pos.xyz;

				float3x3 deltaRot = float3x3(DeltaRootLocal[0].xyz, DeltaRootLocal[1].xyz, DeltaRootLocal[2].xyz);
				float3 rotVel = mul(deltaRot, st.Vel.xyz);
				st.Vel.xyz = lerp(st.Vel.xyz, rotVel, inertiaScale);
			}
		}

		gsPos[idx] = st.Pos;
		Particles[idx] = st;
	}

	GroupMemoryBarrierWithGroupSync();

	float subDt = SolverParams0.y;
	uint substeps = BatchCounts.w;

	// 2. Substepped XPBD loop: Predict -> LDS Stretch/Bend batches -> Collide/Tether
	if (!doReset && subDt > 1e-6 && substeps > 0u) {
		float safeSubDt = max(subDt, 1e-4);
		float invSubDtSq = 1.0 / (safeSubDt * safeSubDt);
		float stretchCompliance = FusedParams.x;
		float bendCompliance = FusedParams.y;
		uint stretchBatchCount = BatchCounts.x;
		uint bendBatchCount = BatchCounts.y;
		float maxSpeed = max(SolverParams1.w, 50.0);
		float maxSpeedSq = maxSpeed * maxSpeed;
		float damping = exp(-max(GravityLocal.w, 0.0) * subDt);
		float windMag = length(WindLocal.xyz);
		float gust = WindLocal.w;
		float simTime = FloorAndTime.y;
		float floorZ = FloorAndTime.x;
		float tetherSlack = 1.0 + FloorAndTime.w;
		float maxDistScale = max(CollideParams.x, 0.05);
		float backstopStrength = saturate(CollideParams.y);
		float margin = max(CollideParams.z, 0.0);
		float frictionDecay = exp(-saturate(CollideParams.w) * 18.0 * safeSubDt);
		uint capsuleCount = min(Counts.w, CLOTH_MAX_CAPSULES);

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
					float submerge = (ClothWaterParams.w > 0.5) ? saturate((ClothWaterParams.x - p.z) / 10.0) : 0.0;
					float3 localWind = (WindLocal.xyz + turb * (windMag * (0.28 + 0.45 * gust) + 12.0 * gust)) * (windWeight * (1.0 - submerge));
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
					float3 aeroAccel = relVel * SolverParams1.x + n * (vn * SolverParams1.y);
					float3 animAccel = (subTarget - p.xyz) * SolverParams1.z;

					// Gameplay radial blast & directional shout/projectile force fields
					float3 forceAccel = float3(0.0, 0.0, 0.0);
					uint forceCount = min(BoneSlice.w, CLOTH_MAX_FORCE_FIELDS);
					[loop]
					for (uint fi = 0u; fi < forceCount; ++fi) {
						float4 fPosR = ClothForcePosRadius[fi];
						float4 fDirS = ClothForceDirStrength[fi];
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

					float3 effGrav = lerp(GravityLocal.xyz, GravityLocal.xyz * 0.12 + float3(0.0, 0.0, ClothWaterParams.y), submerge);
					float effDamp = exp(-(max(GravityLocal.w, 0.0) + submerge * ClothWaterParams.z) * subDt);
					float3 vel = st.Vel.xyz * effDamp + (effGrav + aeroAccel + animAccel + forceAccel) * subDt;
					float speedSq = dot(vel, vel);
					if (speedSq > maxSpeedSq) {
						vel *= maxSpeed * rsqrt(speedSq);
					}

					Particles[idxP].PrevSubPos.xyz = p.xyz;
					Particles[idxP].Vel.xyz = vel;
					gsPos[idxP].xyz = p.xyz + vel * subDt;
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

				uint selfCapCount = BoneSlice.z;
				float seamFadeDist = FusedParams.z;
				float overfitFrac = saturate(FusedParams.w);
				float seamFactor = (seamFadeDist > 0.01 && st.TargetNormal.w > 0.001) ? smoothstep(0.0, seamFadeDist, st.TargetNormal.w) : 1.0;
				float effMargin = margin * seamFactor;
				float extMargin = max(effMargin, margin * 0.5);
				float radiusAtten = 1.0 - overfitFrac * (1.0 - seamFactor);

				[loop]
				for (uint ci = 0u; ci < capsuleCount; ++ci) {
					float3 p0 = Capsules[ci].P0Radius0.xyz;
					float r0 = Capsules[ci].P0Radius0.w;
					float3 p1 = Capsules[ci].P1Radius1.xyz;
					float r1 = Capsules[ci].P1Radius1.w;

					float3 seg = p1 - p0;
					float segLenSq = dot(seg, seg);
					float t = segLenSq > 1e-6 ? saturate(dot(pos - p0, seg) / segLenSq) : 0.0;
					float3 closest = p0 + seg * t;
					bool isExternal = (selfCapCount > 0u && ci >= selfCapCount);
					float radius = isExternal ? (lerp(r0, r1, t) + extMargin) : (lerp(r0, r1, t) * radiusAtten + effMargin);

					float3 diff = pos - closest;
					float distSq = dot(diff, diff);
					if (distSq < radius * radius) {
						float3 pushDir = distSq > 1e-8 ? (diff * rsqrt(distSq)) : float3(0.0, -1.0, 0.0);
						pos = closest + pushDir * radius;
						collided = true;
					}
				}

				uint envPlaneCount = min(BoneSlice.y, CLOTH_MAX_ENV_PLANES);
				float envMargin = effMargin * 0.5 + 0.5;
				[loop]
				for (uint pi = 0u; pi < envPlaneCount; ++pi) {
					float4 plane = ClothEnvPlanes[pi];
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

				float3 newVel = (pos - st.PrevSubPos.xyz) / safeSubDt;
				if (collided) {
					newVel *= frictionDecay;
				}
				float speedSq = dot(newVel, newVel);
				if (speedSq > maxSpeedSq) {
					newVel *= maxSpeed * rsqrt(speedSq);
				}

				gsPos[idxC].xyz = pos;
				Particles[idxC].Vel.xyz = newVel;
			}

			GroupMemoryBarrierWithGroupSync();
		}

		// 3. Flush final solved positions from LDS back to Particles
		[loop]
		for (uint idxF = tid; idxF < activeCount; idxF += CLOTH_FUSED_THREADS) {
			Particles[idxF].Pos.xyz = gsPos[idxF].xyz;
		}
	}
}
