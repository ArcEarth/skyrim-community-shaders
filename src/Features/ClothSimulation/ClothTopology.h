#pragma once

#include "Buffer.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ClothSim
{
	struct ResolvedClothConfig;

	inline constexpr uint32_t kInvalidSimIndex = 0xFFFFFFFFu;

	/** @brief Mirrors ClothRestVertex in ClothCommon.hlsli (per active sim particle). */
	struct alignas(16) SimRestParticleGPU
	{
		float4 PosBind;        // xyz = bind-pose position, w = invMass (0 = pinned, >0 = free)
		float4 NormalBind;     // xyz = bind-pose normal, w = maxDistance (0 = pinned)
		float4 TetherData;     // x = tetherLength, y = backstopDepth, z = freeWeight, w = windScale
		float4 BoneWeights;    // 4 normalized bone weights
		uint32_t BoneIndices[4];
		uint32_t TetherAnchor;  // activeSimIndex of nearest pinned anchor (or kInvalidSimIndex)
		uint32_t Pad[3];
	};
	static_assert(sizeof(SimRestParticleGPU) == 96);

	/** @brief Mirrors ClothRenderVertex in ClothCommon.hlsli (per render vertex, for FinalizeCS). */
	struct alignas(16) RenderRestVertexGPU
	{
		float4 PosBind;        // xyz = bind-pose position, w = blendWeight (0 = rigid vanilla, 1 = cloth)
		float4 NormalBind;     // xyz = bind-pose normal, w = tangent.x
		float4 BitangentBind;  // xyz = bind-pose bitangent, w = tangent.y
		float4 TangentExtra;   // x = tangent.z, y = freeWeight, z = unused, w = unused
		float4 BoneWeights;    // 4 normalized bone weights
		uint32_t BoneIndices[4];
		uint32_t ActiveSimIdx;   // index into active sim particles, or kInvalidSimIndex if rigid
		uint32_t TriListOffset;  // offset into RenderVertAdjTris
		uint32_t TriListCount;   // number of incident cloth triangles
		uint32_t Pad0;
		float4 ProxyBary;        // x = baryU, y = baryV, z = signedNormalOffset, w = 1 if proxy-bound else 0
	};
	static_assert(sizeof(RenderRestVertexGPU) == 128);

	/** @brief Mirrors ClothEdgeConstraint in ClothCommon.hlsli (XPBD stretch, thickness, or bend edge). */
	struct alignas(16) EdgeConstraintGPU
	{
		uint32_t V0;
		uint32_t V1;
		float RestLength;
		float ComplianceScale;  // multiplier on base stretch/bend compliance (0.02 = stiff shell link)
	};
	static_assert(sizeof(EdgeConstraintGPU) == 16);

	/** @brief Mirrors ClothSimTriangle in ClothCommon.hlsli (indices into active sim particles). */
	struct alignas(16) SimTriangleGPU
	{
		uint32_t V0;
		uint32_t V1;
		uint32_t V2;
		uint32_t Pad0;
	};
	static_assert(sizeof(SimTriangleGPU) == 16);

	/** @brief Mirrors ClothSimParticleState in ClothCommon.hlsli (dynamic per-instance GPU state). */
	struct alignas(16) SimParticleStateGPU
	{
		float4 Pos;           // xyz = current actor-local pos, w = invMass
		float4 PrevSubPos;    // xyz = position at start of substep, w = unused
		float4 Vel;           // xyz = actor-local velocity, w = unused
		float4 LastFramePos;  // xyz = position at end of previous frame (for exact motion vectors), w = unused
		float4 TargetPos;     // xyz = current skinned actor-local target pos, w = maxDistance
		float4 PrevTargetPos; // xyz = previous frame skinned actor-local target pos, w = backstopDepth
		float4 TargetNormal;  // xyz = current skinned actor-local unit normal, w = tetherLength
	};
	static_assert(sizeof(SimParticleStateGPU) == 112);

	/** @brief Mirrors ClothOutputVertex in ClothCommon.hlsli (read by Lighting.hlsl and Utility.hlsl VS). */
	struct alignas(16) OutputVertexGPU
	{
		float4 PosLocal;
		float4 PrevPosLocal;
		float4 NormalLocal;
		float4 BitangentLocal;
		float4 TangentLocal;
	};
	static_assert(sizeof(OutputVertexGPU) == 80);

	/** @brief Contiguous slice of graph-colored constraints sharing no vertices (lock-free parallel dispatch). */
	struct ColorBatch
	{
		uint32_t offset = 0;
		uint32_t count = 0;
	};

	/** @brief Immutable cooked mesh topology, graph-colored constraints, and GPU buffers for a unique (VB, config) pair. */
	struct CookedTopology
	{
		uint32_t renderVertexCount = 0;
		uint32_t activeRenderVertexCount = 0;
		uint32_t weldedVertexCount = 0;
		uint32_t activeSimCount = 0;
		uint32_t freeSimCount = 0;
		uint32_t triangleCount = 0;
		uint32_t clothTriangleCount = 0;
		uint32_t boneCount = 0;
		bool usedDynamicMorphData = false;
		bool usedUvMask = false;
		bool usedProxyMesh = false;
		uint32_t originalSimCount = 0;

		uint32_t stretchConstraintCount = 0;
		uint32_t thicknessConstraintCount = 0;
		uint32_t bendConstraintCount = 0;

		std::vector<ColorBatch> stretchBatches;
		std::vector<ColorBatch> bendBatches;

		// Lightweight CPU-side topology metadata used ONLY when 3D debug wireframe/tether overlay is enabled
		std::vector<std::pair<uint32_t, uint32_t>> debugEdges;
		std::vector<std::pair<uint32_t, uint32_t>> debugTethers;
		std::vector<float> debugGeoDistNorm;
		std::vector<uint8_t> debugIsFree;

		std::unique_ptr<Buffer> simRestBuffer;
		std::unique_ptr<Buffer> renderRestBuffer;
		std::unique_ptr<Buffer> activeRenderIndexBuffer;
		std::unique_ptr<Buffer> stretchConstraintBuffer;
		std::unique_ptr<Buffer> stretchBatchBuffer;
		std::unique_ptr<Buffer> bendConstraintBuffer;
		std::unique_ptr<Buffer> bendBatchBuffer;
		std::unique_ptr<Buffer> clothTriangleBuffer;
		std::unique_ptr<Buffer> renderAdjTriBuffer;
	};

	/**
	 * @brief Extracts rest vertices (including BSDynamicTriShape morphs), UV mask channels, triangles,
	 * welded connected cloth regions, and graph-colored XPBD constraints.
	 */
	std::shared_ptr<CookedTopology> BuildTopologyFromGeometry(
		RE::BSGeometry* a_geometry,
		ID3D11DeviceContext* a_context,
		const ResolvedClothConfig& a_config);

	/** @brief Returns true if the skin instance contains bones eligible for cloth weight harvesting. */
	bool HasClothCandidateBones(
		const RE::NiSkinInstance* a_skinInstance,
		const std::vector<std::string>& a_extraPatterns = {});
}
