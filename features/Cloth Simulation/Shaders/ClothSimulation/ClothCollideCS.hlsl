#include "ClothSimulation/ClothCommon.hlsli"

cbuffer ClothSubstepCB : register(b1)
{
	uint BatchOffset;
	uint BatchCount;
	float BatchCompliance;
	float SubstepAlpha;
};

StructuredBuffer<ClothSimRestParticle> SimRestParticles : register(t0);
RWStructuredBuffer<ClothSimParticleState> Particles : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
	uint idx = dispatchThreadID.x;
	if (idx >= Counts.x)
		return;

	ClothSimParticleState st = Particles[idx];
	if (st.Pos.w <= 0.0)
		return;

	float3 pos = st.Pos.xyz;
	float3 subTarget = lerp(st.PrevTargetPos.xyz, st.TargetPos.xyz, SubstepAlpha);
	bool collided = false;

	// 1. Long-Range Attachment (LRA) tether: prevents rubbery stretching away from pinned shoulder seam
	uint anchorIdx = SimRestParticles[idx].TetherAnchor;
	float tetherLen = st.TargetNormal.w * (1.0 + FloorAndTime.w);
	if (anchorIdx < Counts.x && tetherLen > 0.001) {
		float3 anchorPos = Particles[anchorIdx].Pos.xyz;
		float3 toVert = pos - anchorPos;
		float distSq = dot(toVert, toVert);
		if (distSq > tetherLen * tetherLen) {
			pos = anchorPos + toVert * (tetherLen * rsqrt(distSq));
		}
	}

	// 2. Chaos Cloth / NvCloth max-distance sphere around skinned pose
	float maxDist = st.TargetPos.w * max(CollideParams.x, 0.05);
	if (maxDist > 0.001) {
		float3 offset = pos - subTarget;
		float distSq = dot(offset, offset);
		if (distSq > maxDist * maxDist) {
			pos = subTarget + offset * (maxDist * rsqrt(distSq));
		}
	}

	// 3. Backstop plane (opt-in; only push along outward-facing normals so double-sided inner walls never lock the cloth)
	float backstopStrength = saturate(CollideParams.y);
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
	uint capsuleCount = min(Counts.w, CLOTH_MAX_CAPSULES);
	uint selfCapCount = BoneSlice.z;
	float margin = max(CollideParams.z, 0.0);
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

	// 4b. Havok environment contact planes (sloped ground, sitting furniture, nearby walls)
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

	// 5. Analytical floor plane under actor feet
	float floorZ = FloorAndTime.x;
	if (pos.z < floorZ) {
		pos.z = floorZ;
		collided = true;
	}

	// 6. XPBD velocity update + gentle per-substep contact friction + safety speed clamp
	float subDt = max(SolverParams0.y, 1e-4);
	float3 newVel = (pos - st.PrevSubPos.xyz) / subDt;
	if (collided) {
		float friction = saturate(CollideParams.w);
		newVel *= exp(-friction * 18.0 * subDt);
	}
	float maxSpeed = max(SolverParams1.w, 50.0);
	float speedSq = dot(newVel, newVel);
	if (speedSq > maxSpeed * maxSpeed) {
		newVel *= maxSpeed * rsqrt(speedSq);
	}

	st.Pos.xyz = pos;
	st.Vel.xyz = newVel;
	Particles[idx] = st;
}
