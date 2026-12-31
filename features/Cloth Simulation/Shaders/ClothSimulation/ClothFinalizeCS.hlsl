#include "ClothSimulation/ClothCommon.hlsli"

StructuredBuffer<ClothRenderRestVertex> RenderRestVertices : register(t0);
StructuredBuffer<ClothSimParticleState> Particles : register(t1);
StructuredBuffer<ClothSimTriangle> ClothTriangles : register(t2);
StructuredBuffer<uint> RenderAdjTris : register(t3);
StructuredBuffer<float4> CurBones : register(t4);
StructuredBuffer<uint> ActiveRenderIndices : register(t5);
StructuredBuffer<ClothSimRestParticle> SimRestParticles : register(t6);
StructuredBuffer<ClothProxyVertexFrame> ProxyFrames : register(t7);

RWStructuredBuffer<ClothOutputVertex> OutVertices : register(u0);

float3 EvalPhongSurface(float3 a, float3 b, float3 c, float3 na, float3 nb, float3 nc, float w0, float u, float v)
{
	float3 pLin = w0 * a + u * b + v * c;
	float3 pa = pLin - dot(pLin - a, na) * na;
	float3 pb = pLin - dot(pLin - b, nb) * nb;
	float3 pc = pLin - dot(pLin - c, nc) * nc;
	return lerp(pLin, w0 * pa + u * pb + v * pc, 0.65);
}

float4 NlerpQuat3(float4 q0, float4 q1, float4 q2, float w0, float u, float v)
{
	// Align quaternion hemispheres to q0 so antipodal flips never cancel during interpolation
	if (dot(q0, q1) < 0.0) q1 = -q1;
	if (dot(q0, q2) < 0.0) q2 = -q2;
	float4 q = w0 * q0 + u * q1 + v * q2;
	float lenSq = dot(q, q);
	return lenSq > 1e-10 ? q * rsqrt(lenSq) : q0;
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

	// Smooth Phong + per-proxy-vertex quaternion surface deformer: eliminates proxy triangle faceting / pixelation
	if (rv.ProxyBary.w > 0.5) {
		ClothSimTriangle tri = ClothTriangles[rv.ActiveSimIdx];
		ClothSimRestParticle rp0 = SimRestParticles[tri.V0];
		ClothSimRestParticle rp1 = SimRestParticles[tri.V1];
		ClothSimRestParticle rp2 = SimRestParticles[tri.V2];

		float3 r0 = rp0.PosBind.xyz;
		float3 r1 = rp1.PosBind.xyz;
		float3 r2 = rp2.PosBind.xyz;
		float3 rN0 = ClothSafeNormalize(rp0.NormalBind.xyz, nBind);
		float3 rN1 = ClothSafeNormalize(rp1.NormalBind.xyz, nBind);
		float3 rN2 = ClothSafeNormalize(rp2.NormalBind.xyz, nBind);

		ClothSimParticleState s0 = Particles[tri.V0];
		ClothSimParticleState s1 = Particles[tri.V1];
		ClothSimParticleState s2 = Particles[tri.V2];
		float3 p0 = s0.Pos.xyz;
		float3 p1 = s1.Pos.xyz;
		float3 p2 = s2.Pos.xyz;
		float3 prev0 = s0.LastFramePos.xyz;
		float3 prev1 = s1.LastFramePos.xyz;
		float3 prev2 = s2.LastFramePos.xyz;

		ClothProxyVertexFrame f0 = ProxyFrames[tri.V0];
		ClothProxyVertexFrame f1 = ProxyFrames[tri.V1];
		ClothProxyVertexFrame f2 = ProxyFrames[tri.V2];

		float u = rv.ProxyBary.x;
		float v = rv.ProxyBary.y;
		float w0 = 1.0 - u - v;

		float4 qSmooth = NlerpQuat3(f0.DeformQuat, f1.DeformQuat, f2.DeformQuat, w0, u, v);
		float4 qPrevSmooth = NlerpQuat3(f0.PrevDeformQuat, f1.PrevDeformQuat, f2.PrevDeformQuat, w0, u, v);

		// Exact 3D bind-pose residual from smooth rest Phong surface (zero seam step, preserves sculpted pleats & thickness)
		float3 rSmooth = EvalPhongSurface(r0, r1, r2, rN0, rN1, rN2, w0, u, v);
		float3 restOffset = rv.PosBind.xyz - rSmooth;
		float offLenSq = dot(restOffset, restOffset);
		if (offLenSq > 256.0) {
			restOffset *= 16.0 * rsqrt(offLenSq);
		}

		float3 cN0 = f0.SmoothNormal.xyz;
		float3 cN1 = f1.SmoothNormal.xyz;
		float3 cN2 = f2.SmoothNormal.xyz;
		float3 pSmooth = EvalPhongSurface(p0, p1, p2, cN0, cN1, cN2, w0, u, v);

		float3 prevN0 = ClothQuatRotate(f0.PrevDeformQuat, rN0);
		float3 prevN1 = ClothQuatRotate(f1.PrevDeformQuat, rN1);
		float3 prevN2 = ClothQuatRotate(f2.PrevDeformQuat, rN2);
		float3 prevSmooth = EvalPhongSurface(prev0, prev1, prev2, prevN0, prevN1, prevN2, w0, u, v);

		float3 simPos = pSmooth + ClothQuatRotate(qSmooth, restOffset);
		float3 prevPos = prevSmooth + ClothQuatRotate(qPrevSmooth, restOffset);

		// Smoothly rotate high-res bind-pose TBN by the interpolated vertex quaternion
		float3 simN = ClothSafeNormalize(ClothQuatRotate(qSmooth, nBind), cN0);
		float3 rawT = ClothQuatRotate(qSmooth, tBind);
		float3 simT = ClothSafeNormalize(rawT - simN * dot(rawT, simN), rawT);
		float3 simB = ClothSafeNormalize(cross(simN, simT) * handednessBind, ClothQuatRotate(qSmooth, bBind));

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
