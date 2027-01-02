#ifndef __CLOTH_VS_HLSLI__
#define __CLOTH_VS_HLSLI__

#include "ClothSimulation/ClothCommon.hlsli"

// Per-object vertex shader binding for GPU-simulated cloth/hair meshes on DCLF/ORG.
// World scene draws (DCLF_BINDLESS without LIGHTING_ORG) read slice metadata from the
// cloth-slices FrameRowSet (t24, indexed by DCLFShading[DCLFObjectIndex].ClothSlice) and
// deformed vertices from the shared ClothOutputVertices arena buffer (t16).
// Menu views (LIGHTING_ORG) and non-bindless builds safely no-op.
namespace ClothSim
{
	struct ClothSliceRow
	{
		row_major float3x4 RootToWorld;
		row_major float3x4 PrevRootToWorld;
		uint VertexOffset;
		uint VertexCount;
		float BlendScale;
		float InterpAlpha;
		float PrevInterpAlpha;
		uint Pad0;
		uint Pad1;
		uint Pad2;
	};

#if defined(DCLF_BINDLESS) && !defined(LIGHTING_ORG)
	StructuredBuffer<ClothOutputVertex> OutputVertices : register(t16);
	StructuredBuffer<ClothSliceRow> Slices : register(t24);

	ClothSliceRow GetSlice(uint a_objectIndex)
	{
		uint rowIndex = DCLFShading[a_objectIndex].ClothSlice;
		return Slices[rowIndex];
	}

	bool IsActive(ClothSliceRow a_slice)
	{
		return a_slice.BlendScale > 0.0001 && a_slice.VertexCount > 0u;
	}

	ClothOutputVertex FetchVertex(ClothSliceRow a_slice, uint a_vertexID)
	{
		uint safeCount = max(a_slice.VertexCount, 1u);
		uint clampedID = min(a_vertexID, safeCount - 1u);
		return OutputVertices[a_slice.VertexOffset + clampedID];
	}

	precise float3 TransformLocalToCameraWS(row_major float3x4 a_rootToWorld, float3 a_posLocal, float3 a_pivot)
	{
		float3x4 mat = a_rootToWorld;
		mat[0].w -= a_pivot.x;
		mat[1].w -= a_pivot.y;
		mat[2].w -= a_pivot.z;
		return mul(mat, float4(a_posLocal, 1.0));
	}

	precise float3 EvalWorldPos(ClothSliceRow a_slice, ClothOutputVertex a_vert, float3 a_pivot, float a_alpha)
	{
		precise float3 curPos = TransformLocalToCameraWS(a_slice.RootToWorld, a_vert.PosLocal.xyz, a_pivot);
		if (a_alpha >= 0.9999)
			return curPos;
		precise float3 prevPos = TransformLocalToCameraWS(a_slice.PrevRootToWorld, a_vert.PrevPosLocal.xyz, a_pivot);
		return prevPos + (curPos - prevPos) * a_alpha;
	}

	float3x3 GetRootRotationMatrix(ClothSliceRow a_slice)
	{
		return float3x3(a_slice.RootToWorld[0].xyz, a_slice.RootToWorld[1].xyz, a_slice.RootToWorld[2].xyz);
	}
#endif
}

#endif  // __CLOTH_VS_HLSLI__
