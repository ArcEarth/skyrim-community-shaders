#include "ClothSimulation/ClothCommon.hlsli"
#include "Common/OrgResources.hlsli"

#define CLOTH_COLLIDE_RESOURCES(X)                                        \
	X(CBUFFER, ClothSimFrameCB, ClothFrame, 0)                            \
	X(SRV, StructuredBuffer<ClothSimRestParticle>, SimRestParticles, 0)   \
	X(SRV, StructuredBuffer<ClothSignedLayerConstraint>, LayerConstraints, 1) \
	X(UAV, RWStructuredBuffer<ClothSimParticleState>, Particles, 0)       \
	X(PUSH, ClothSubstepCB, Substep, 1)
ORG_PUSH_BLOCK(CLOTH_COLLIDE_RESOURCES(ORG_HANDLE))
CLOTH_COLLIDE_RESOURCES(ORG_RESOURCE)

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
	uint idx = dispatchThreadID.x;
	if (idx >= ORG_CB(ClothFrame).Counts.x)
		return;

	ClothSimParticleState st = Particles[idx];
	if (st.Pos.w <= 0.0)
		return;

	float3 pos = st.Pos.xyz;
	float3 subTarget = lerp(st.PrevTargetPos.xyz, st.TargetPos.xyz, Substep.SubstepAlpha);
	bool collided = false;

	// 1. Long-Range Attachment (LRA) tether: prevents rubbery stretching away from pinned shoulder seam
	uint anchorIdx = SimRestParticles[idx].TetherAnchor;
	float tetherLen = st.TargetNormal.w * (1.0 + ORG_CB(ClothFrame).FloorAndTime.w);
	if (anchorIdx < ORG_CB(ClothFrame).Counts.x && tetherLen > 0.001) {
		float3 anchorPos = Particles[anchorIdx].Pos.xyz;
		float3 toVert = pos - anchorPos;
		float distSq = dot(toVert, toVert);
		if (distSq > tetherLen * tetherLen) {
			pos = anchorPos + toVert * (tetherLen * rsqrt(distSq));
		}
	}

	// 2. Chaos Cloth / NvCloth max-distance sphere around skinned pose
	float maxDist = st.TargetPos.w * max(ORG_CB(ClothFrame).CollideParams.x, 0.05);
	if (maxDist > 0.001) {
		float3 offset = pos - subTarget;
		float distSq = dot(offset, offset);
		if (distSq > maxDist * maxDist) {
			pos = subTarget + offset * (maxDist * rsqrt(distSq));
		}
	}

	// 3. Backstop plane (opt-in; only push along outward-facing normals so double-sided inner walls never lock the cloth)
	float backstopStrength = saturate(ORG_CB(ClothFrame).CollideParams.y);
	if (backstopStrength > 0.001) {
		float3 n = ClothSafeNormalize(st.TargetNormal.xyz, float3(0.0, -1.0, 0.0));
		float3 radialOut = float3(subTarget.x, subTarget.y, 0.0);
		if (dot(n, radialOut) > 0.0) {
			float backstopDepth = st.PrevTargetPos.w;
			float signedDist = dot(pos - subTarget, n);
			if (signedDist < -backstopDepth) {
				pos += n * ((-backstopDepth - signedDist) * backstopStrength);
				collided = true;
			}
		}
	}

	// 4. Analytical tapered body, gear & external actor/mount capsule collisions
	uint capsuleCount = min(ORG_CB(ClothFrame).Counts.w, CLOTH_MAX_CAPSULES);
	uint selfCapCount = ORG_CB(ClothFrame).BoneSlice.z;
	float margin = max(ORG_CB(ClothFrame).CollideParams.z, 0.0);
	float seamFadeDist = ORG_CB(ClothFrame).FusedParams.z;
	float overfitFrac = saturate(ORG_CB(ClothFrame).FusedParams.w);
	float seamFactor = (seamFadeDist > 0.01 && st.TargetNormal.w > 0.001) ? smoothstep(0.0, seamFadeDist, st.TargetNormal.w) : 1.0;
	float effMargin = margin * seamFactor;
	float extMargin = max(effMargin, margin * 0.5);
	float radiusAtten = 1.0 - overfitFrac * (1.0 - seamFactor);

	// 3b. Soft adaptive petticoat / crinoline support (elastic push-out, no friction stick)
	float pettiStiff = saturate(ORG_CB(ClothFrame).ClothPetticoatParams.x);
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

	uint solverFeatureFlags = (uint)round(ORG_CB(ClothFrame).ClothPetticoatParams.y);
	bool useAntiTunneling = (solverFeatureFlags & 2u) != 0u;
	bool useTrapUnwind = (solverFeatureFlags & 4u) != 0u;
	uint bodyCoreCount = (uint)round(ORG_CB(ClothFrame).ClothPetticoatParams.w);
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

	// 4a. Opposite-side trap tangential unwind: slides skirt gently around pelvis back to its rest side (velocity-neutral)
	if (useTrapUnwind && ORG_CB(ClothFrame).ClothBodyCenter.w > 0.5) {
		float2 restXY = subTarget.xy - ORG_CB(ClothFrame).ClothBodyCenter.xy;
		float2 curXY = pos.xy - ORG_CB(ClothFrame).ClothBodyCenter.xy;
		if (dot(restXY, restXY) > 49.0 && subTarget.z < ORG_CB(ClothFrame).ClothBodyCenter.z + 4.0) {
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
				float2 newXY = ORG_CB(ClothFrame).ClothBodyCenter.xy + nudgedDir * safeR;
				float2 unwindDelta = newXY - pos.xy;
				pos.xy = newXY;
				st.PrevSubPos.xy += unwindDelta;
				collided = true;
			}
		}
	}

	// 4b. Havok environment contact planes (sloped ground, sitting furniture, nearby walls)
	uint envPlaneCount = min(ORG_CB(ClothFrame).BoneSlice.y, CLOTH_MAX_ENV_PLANES);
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

	// 5. Analytical floor plane under actor feet
	float floorZ = ORG_CB(ClothFrame).FloorAndTime.x;
	if (pos.z < floorZ) {
		pos.z = floorZ;
		collided = true;
	}

	// 5b. Velocity-neutral soft one-sided signed layer separation + XPBD velocity update
	float subDt = max(ORG_CB(ClothFrame).SolverParams0.y, 1e-4);
	float3 newVel = (pos - st.PrevSubPos.xyz) / subDt;
	if (ORG_CB(ClothFrame).ClothPetticoatParams.z > 0.5) {
		ClothSignedLayerConstraint lc = LayerConstraints[idx];
		if (lc.InnerTriV0 < ORG_CB(ClothFrame).Counts.x && lc.InnerTriV1 < ORG_CB(ClothFrame).Counts.x && lc.InnerTriV2 < ORG_CB(ClothFrame).Counts.x) {
			float3 q0 = Particles[lc.InnerTriV0].Pos.xyz;
			float3 q1 = Particles[lc.InnerTriV1].Pos.xyz;
			float3 q2 = Particles[lc.InnerTriV2].Pos.xyz;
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
			float effMinSep = lc.MinSignedSep * seamFactor;
			float sd = dot(pos - pInner, nInner);
			if (sd < effMinSep) {
				float invSubDtSq = 1.0 / (subDt * subDt);
				float sepGain = st.Pos.w / (st.Pos.w + 0.00008 * invSubDtSq);
				float pushDist = min((effMinSep - sd) * sepGain, 0.25);
				pos += nInner * pushDist;
				float3 vInner = w0 * Particles[lc.InnerTriV0].Vel.xyz + lc.BaryU * Particles[lc.InnerTriV1].Vel.xyz + lc.BaryV * Particles[lc.InnerTriV2].Vel.xyz;
				float vRelN = dot(newVel - vInner, nInner);
				if (vRelN < 0.0) {
					newVel -= nInner * vRelN;
				}
				newVel = lerp(newVel, vInner, 0.15);
			}
		}
	}

	// 6. Gentle per-substep contact friction + safety speed clamp
	if (collided) {
		float friction = saturate(ORG_CB(ClothFrame).CollideParams.w);
		newVel *= exp(-friction * 18.0 * subDt);
	}
	float maxSpeed = max(ORG_CB(ClothFrame).SolverParams1.w, 50.0);
	float speedSq = dot(newVel, newVel);
	if (speedSq > maxSpeed * maxSpeed) {
		newVel *= maxSpeed * rsqrt(speedSq);
	}

	st.Pos.xyz = pos;
	st.Vel.xyz = newVel;
	Particles[idx] = st;
}
