#include "ClothSimulation/ClothCommon.hlsli"

StructuredBuffer<ClothRenderRestVertex> RenderRestVertices : register(t0);
StructuredBuffer<ClothSimParticleState> Particles : register(t1);
StructuredBuffer<ClothSimTriangle> ClothTriangles : register(t2);
StructuredBuffer<uint> RenderAdjTris : register(t3);
StructuredBuffer<float4> CurBones : register(t4);
StructuredBuffer<uint> ActiveRenderIndices : register(t5);
StructuredBuffer<ClothSimRestParticle> SimRestParticles : register(t6);

RWStructuredBuffer<ClothOutputVertex> OutVertices : register(u0);

void BuildTriFrame(float3 a, float3 b, float3 c, float3 fbN, float3 fbT, out float3 outT, out float3 outB, out float3 outN)
{
	float3 e1 = b - a;
	float3 e2 = c - a;
	outT = ClothSafeNormalize(e1, fbT);
	outN = ClothSafeNormalize(cross(e1, e2), fbN);
	outB = ClothSafeNormalize(cross(outN, outT), ClothSafeNormalize(cross(fbN, fbT), float3(0.0, 1.0, 0.0)));
	outT = ClothSafeNormalize(cross(outB, outN), outT);
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
	uint vid;
	if (Flags.w != 0u) {
		if (dispatchThreadID.x >= BatchCounts.z)
			return;
		vid = ActiveRenderIndices[dispatchThreadID.x];
	} else {
		vid = dispatchThreadID.x;
		if (vid >= Counts.y)
			return;
	}

	ClothRenderRestVertex rv = RenderRestVertices[vid];
	float blendWeight = Flags.z != 0u ? 1.0 : rv.PosBind.w;

	if (rv.ActiveSimIdx == CLOTH_INVALID_SIM_INDEX || blendWeight <= 0.0001) {
		ClothOutputVertex rigidOut;
		rigidOut.PosLocal = float4(0.0, 0.0, 0.0, 0.0);
		rigidOut.PrevPosLocal = float4(0.0, 0.0, 0.0, 0.0);
		rigidOut.NormalLocal = float4(0.0, 0.0, 1.0, 0.0);
		rigidOut.BitangentLocal = float4(0.0, 1.0, 0.0, 0.0);
		rigidOut.TangentLocal = float4(1.0, 0.0, 0.0, 0.0);
		OutVertices[vid] = rigidOut;
		return;
	}

	float3 tBind = float3(rv.NormalBind.w, rv.BitangentBind.w, rv.TangentExtra.x);
	float3 nBind = rv.NormalBind.xyz;
	float3 bBind = rv.BitangentBind.xyz;
	float handednessBind = dot(cross(nBind, tBind), bBind) < 0.0 ? -1.0 : 1.0;

	// Proxy surface deformer path: reconstruct high-res position & TBN from bound coarse proxy triangle
	if (rv.ProxyBary.w > 0.5) {
		ClothSimTriangle tri = ClothTriangles[rv.ActiveSimIdx];
		float3 r0 = SimRestParticles[tri.V0].PosBind.xyz;
		float3 r1 = SimRestParticles[tri.V1].PosBind.xyz;
		float3 r2 = SimRestParticles[tri.V2].PosBind.xyz;

		ClothSimParticleState s0 = Particles[tri.V0];
		ClothSimParticleState s1 = Particles[tri.V1];
		ClothSimParticleState s2 = Particles[tri.V2];
		float3 p0 = s0.Pos.xyz;
		float3 p1 = s1.Pos.xyz;
		float3 p2 = s2.Pos.xyz;
		float3 q0 = s0.LastFramePos.xyz;
		float3 q1 = s1.LastFramePos.xyz;
		float3 q2 = s2.LastFramePos.xyz;

		float u = rv.ProxyBary.x;
		float v = rv.ProxyBary.y;
		float w0 = 1.0 - u - v;
		float h = rv.ProxyBary.z;

		float3 rT, rB, rN;
		BuildTriFrame(r0, r1, r2, nBind, tBind, rT, rB, rN);
		float3 cT, cB, cN;
		BuildTriFrame(p0, p1, p2, rN, rT, cT, cB, cN);
		float3 prevN = ClothSafeNormalize(cross(q1 - q0, q2 - q0), cN);

		// Keep normal hemisphere aligned with the rest-to-deformed frame
		float3 simPos = w0 * p0 + u * p1 + v * p2 + cN * h;
		float3 prevPos = w0 * q0 + u * q1 + v * q2 + prevN * h;

		// Rotate high-res bind-pose normal & tangent from rest triangle frame into deformed triangle frame
		float3 simN = ClothSafeNormalize(cT * dot(nBind, rT) + cB * dot(nBind, rB) + cN * dot(nBind, rN), cN);
		float3 rawT = cT * dot(tBind, rT) + cB * dot(tBind, rB) + cN * dot(tBind, rN);
		float3 simT = ClothSafeNormalize(rawT - simN * dot(rawT, simN), cT);
		float3 simB = ClothSafeNormalize(cross(simN, simT) * handednessBind, cB);

		ClothOutputVertex outVert;
		outVert.PosLocal = float4(simPos, blendWeight);
		outVert.PrevPosLocal = float4(prevPos, rv.TangentExtra.y);
		outVert.NormalLocal = float4(simN, 0.0);
		outVert.BitangentLocal = float4(simB, 0.0);
		outVert.TangentLocal = float4(simT, 0.0);
		OutVertices[vid] = outVert;
		return;
	}

	ClothSimParticleState st = Particles[rv.ActiveSimIdx];

	// Compute reference skinned TBN in actor-local space (used for tangent direction & normal hemisphere check)
	float3x4 curMat = ClothBlendBoneMatrix(CurBones, rv.BoneIndices, rv.BoneWeights, Counts.z);
	float3x3 curRot = float3x3(curMat[0].xyz, curMat[1].xyz, curMat[2].xyz);

	float3 refN = ClothSafeNormalize(mul(curRot, nBind), float3(0.0, -1.0, 0.0));
	float3 refB = ClothSafeNormalize(mul(curRot, bBind), float3(0.0, 0.0, 1.0));
	float3 refT = ClothSafeNormalize(mul(curRot, tBind), float3(1.0, 0.0, 0.0));

	// Recompute area-weighted smooth normal from simulated adjacent cloth triangles (zero atomics!)
	float3 accumN = float3(0.0, 0.0, 0.0);
	uint triCount = min(rv.TriListCount, 32u);
	[loop]
	for (uint ti = 0u; ti < triCount; ++ti) {
		uint triIdx = RenderAdjTris[rv.TriListOffset + ti];
		ClothSimTriangle tri = ClothTriangles[triIdx];
		float3 p0 = Particles[tri.V0].Pos.xyz;
		float3 p1 = Particles[tri.V1].Pos.xyz;
		float3 p2 = Particles[tri.V2].Pos.xyz;
		accumN += cross(p1 - p0, p2 - p0);
	}

	float3 simN = refN;
	if (dot(accumN, accumN) > 1e-10) {
		simN = normalize(accumN);
		// Keep hemisphere consistent with rest face orientation so double-walled capes never invert normals
		if (dot(simN, refN) < 0.0)
			simN = -simN;
	}

	// Gram-Schmidt orthogonalize tangent and bitangent onto the simulated smooth normal, preserving UV handedness
	float handedness = dot(cross(refN, refT), refB) < 0.0 ? -1.0 : 1.0;
	float3 simT = ClothSafeNormalize(refT - simN * dot(refT, simN), refT);
	float3 simB = ClothSafeNormalize(cross(simN, simT) * handedness, refB);

	ClothOutputVertex outVert;
	outVert.PosLocal = float4(st.Pos.xyz, blendWeight);
	outVert.PrevPosLocal = float4(st.LastFramePos.xyz, rv.TangentExtra.y);
	outVert.NormalLocal = float4(simN, 0.0);
	outVert.BitangentLocal = float4(simB, 0.0);
	outVert.TangentLocal = float4(simT, 0.0);
	OutVertices[vid] = outVert;
}
