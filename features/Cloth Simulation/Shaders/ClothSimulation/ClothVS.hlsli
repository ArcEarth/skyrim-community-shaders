#ifndef __CLOTH_VS_HLSLI__
#define __CLOTH_VS_HLSLI__

#include "ClothSimulation/ClothCommon.hlsli"

// Per-draw vertex shader binding for GPU-simulated cloth/hair meshes.
// Bound on skinned Lighting and Utility draws; non-cloth draws bind an off CB with BlendScale = 0.
namespace ClothSim
{
	cbuffer ClothDrawCB : register(b8)
	{
		row_major float3x4 RootToWorld;
		row_major float3x4 PrevRootToWorld;
		uint VertexOffset;
		uint VertexCount;
		float BlendScale;
		float DebugMode;
	};

	StructuredBuffer<ClothOutputVertex> OutputVertices : register(t122);

	bool IsActive()
	{
		return BlendScale > 0.0001;
	}

	ClothOutputVertex FetchVertex(uint vertexID)
	{
		uint safeCount = max(VertexCount, 1u);
		uint clampedID = min(vertexID, safeCount - 1u);
		return OutputVertices[VertexOffset + clampedID];
	}

	precise float3 TransformLocalToCameraWS(row_major float3x4 rootToWorld, float3 posLocal, float3 pivot)
	{
		float3x4 mat = rootToWorld;
		mat[0].w -= pivot.x;
		mat[1].w -= pivot.y;
		mat[2].w -= pivot.z;
		return mul(mat, float4(posLocal, 1.0));
	}

	float3x3 GetRootRotationMatrix()
	{
		return float3x3(RootToWorld[0].xyz, RootToWorld[1].xyz, RootToWorld[2].xyz);
	}
}

#endif  // __CLOTH_VS_HLSLI__
