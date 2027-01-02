#include "ClothSimulation/ClothCommon.hlsli"
#include "Common/OrgResources.hlsli"

#define CLOTH_PREDICT_RESOURCES(X)                                      \
	X(CBUFFER, ClothSimFrameCB, ClothFrame, 0)                          \
	X(SRV, StructuredBuffer<ClothSimRestParticle>, SimRestParticles, 0) \
	X(UAV, RWStructuredBuffer<ClothSimParticleState>, Particles, 0)     \
	X(PUSH, ClothSubstepCB, Substep, 1)
ORG_PUSH_BLOCK(CLOTH_PREDICT_RESOURCES(ORG_HANDLE))
CLOTH_PREDICT_RESOURCES(ORG_RESOURCE)

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
	uint idx = dispatchThreadID.x;
	if (idx >= ORG_CB(ClothFrame).Counts.x)
		return;

	ClothSimParticleState st = Particles[idx];
	float3 subTarget = lerp(st.PrevTargetPos.xyz, st.TargetPos.xyz, Substep.SubstepAlpha);

	if (st.Pos.w <= 0.0) {
		st.PrevSubPos.xyz = st.Pos.xyz;
		st.Pos.xyz = subTarget;
		st.Vel.xyz = 0.0;
		Particles[idx] = st;
		return;
	}

	float subDt = ORG_CB(ClothFrame).SolverParams0.y;
	if (subDt <= 1e-6)
		return;

	st.PrevSubPos.xyz = st.Pos.xyz;

	// Spatially varying wind turbulence scaled by optional UV mask alpha wind weight
	float windWeight = SimRestParticles[idx].TetherData.w;
	float simTime = ORG_CB(ClothFrame).FloorAndTime.y;
	float gust = ORG_CB(ClothFrame).WindLocal.w;
	float phase = simTime * 3.1 + dot(st.Pos.xyz, float3(0.09, 0.07, 0.13));
	float3 turb = float3(
		sin(phase) + 0.4 * sin(phase * 2.3 + 1.1),
		cos(phase * 1.17 + 0.7) + 0.35 * sin(phase * 2.9),
		0.25 * sin(phase * 1.7 + 2.0));
	float submerge = (ORG_CB(ClothFrame).ClothWaterParams.w > 0.5) ? saturate((ORG_CB(ClothFrame).ClothWaterParams.x - st.Pos.z) / 10.0) : 0.0;
	float windMag = length(ORG_CB(ClothFrame).WindLocal.xyz);
	float3 localWind = (ORG_CB(ClothFrame).WindLocal.xyz + turb * (windMag * (0.28 + 0.45 * gust) + 12.0 * gust)) * (windWeight * (1.0 - submerge));

	// Gentle slow underwater current sway
	if (submerge > 0.001) {
		float wPhase = simTime * 1.1 + dot(st.Pos.xyz, float3(0.06, 0.05, 0.08));
		float3 waterCurrent = float3(
			sin(wPhase) + 0.35 * sin(wPhase * 1.7 + 0.9),
			cos(wPhase * 0.93 + 0.4),
			0.30 * sin(wPhase * 1.3 + 1.4));
		localWind += waterCurrent * (18.0 * submerge);
	}

	// Aerodynamic / hydrodynamic drag + surface normal lift (Chaos Cloth style)
	float3 relVel = localWind - st.Vel.xyz;
	float3 n = ClothSafeNormalize(st.TargetNormal.xyz, float3(0.0, -1.0, 0.0));
	float vn = dot(relVel, n);
	float3 aeroAccel = relVel * ORG_CB(ClothFrame).SolverParams1.x + n * (vn * ORG_CB(ClothFrame).SolverParams1.y);

	// Gentle optional anim-drive toward skinned pose (prevents sag in extreme poses)
	float3 animAccel = (subTarget - st.Pos.xyz) * ORG_CB(ClothFrame).SolverParams1.z;

	// Gameplay radial blast & directional shout/projectile force fields
	float3 forceAccel = float3(0.0, 0.0, 0.0);
	uint forceCount = min(ORG_CB(ClothFrame).BoneSlice.w, CLOTH_MAX_FORCE_FIELDS);
	[loop]
	for (uint fi = 0u; fi < forceCount; ++fi) {
		float4 fPosR = ORG_CB(ClothFrame).ClothForcePosRadius[fi];
		float4 fDirS = ORG_CB(ClothFrame).ClothForceDirStrength[fi];
		float radius = max(fPosR.w, 1.0);
		float3 toVert = st.Pos.xyz - fPosR.xyz;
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

	float3 effGrav = lerp(ORG_CB(ClothFrame).GravityLocal.xyz, ORG_CB(ClothFrame).GravityLocal.xyz * 0.12 + float3(0.0, 0.0, ORG_CB(ClothFrame).ClothWaterParams.y), submerge);
	float damping = exp(-(max(ORG_CB(ClothFrame).GravityLocal.w, 0.0) + submerge * ORG_CB(ClothFrame).ClothWaterParams.z) * subDt);
	float3 vel = st.Vel.xyz * damping + (effGrav + aeroAccel + animAccel + forceAccel) * subDt;

	float maxSpeed = max(ORG_CB(ClothFrame).SolverParams1.w, 50.0);
	float speedSq = dot(vel, vel);
	if (speedSq > maxSpeed * maxSpeed) {
		vel *= maxSpeed * rsqrt(speedSq);
	}

	st.Vel.xyz = vel;
	st.Pos.xyz += vel * subDt;
	Particles[idx] = st;
}
