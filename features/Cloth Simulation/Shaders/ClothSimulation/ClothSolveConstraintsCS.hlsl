#include "ClothSimulation/ClothCommon.hlsli"
#include "Common/OrgResources.hlsli"

#define CLOTH_SOLVE_RESOURCES(X)                                  \
	X(CBUFFER, ClothSimFrameCB, ClothFrame, 0)                    \
	X(SRV, StructuredBuffer<ClothEdgeConstraint>, Constraints, 0) \
	X(UAV, RWStructuredBuffer<ClothSimParticleState>, Particles, 0) \
	X(PUSH, ClothSubstepCB, Substep, 1)
ORG_PUSH_BLOCK(CLOTH_SOLVE_RESOURCES(ORG_HANDLE))
CLOTH_SOLVE_RESOURCES(ORG_RESOURCE)

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
	uint localIdx = dispatchThreadID.x;
	if (localIdx >= Substep.BatchCount)
		return;

	ClothEdgeConstraint c = Constraints[Substep.BatchOffset + localIdx];
	float4 p0 = Particles[c.V0].Pos;
	float4 p1 = Particles[c.V1].Pos;

	float w0 = p0.w;
	float w1 = p1.w;
	float wSum = w0 + w1;
	if (wSum <= 0.0)
		return;

	float3 delta = p1.xyz - p0.xyz;
	float lenSq = dot(delta, delta);
	if (lenSq < 1e-10)
		return;

	float len = sqrt(lenSq);
	float C = len - c.RestLength;

	float subDt = max(ORG_CB(ClothFrame).SolverParams0.y, 1e-4);
	float alphaTilde = (Substep.BatchCompliance * c.ComplianceScale) / (subDt * subDt);
	float denom = wSum + alphaTilde;
	if (denom <= 1e-10)
		return;

	float lambda = -C / denom;
	float3 dir = delta / len;
	float3 corr = dir * lambda;

	if (w0 > 0.0)
		Particles[c.V0].Pos.xyz = p0.xyz - corr * w0;
	if (w1 > 0.0)
		Particles[c.V1].Pos.xyz = p1.xyz + corr * w1;
}
