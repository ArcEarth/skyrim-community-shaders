#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace org
{
	class Buffer;
}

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
		uint32_t TetherAnchor;    // activeSimIndex of nearest pinned anchor (or kInvalidSimIndex)
		uint32_t RefNeighborIdx;  // longest tangential 1-ring proxy neighbor (smooth frame)
		uint32_t ProxyAdjOffset;  // CSR offset into proxyAdjTriBuffer
		uint32_t ProxyAdjCount;   // incident proxy triangle count
	};
	static_assert(sizeof(SimRestParticleGPU) == 96);

	/** @brief Mirrors ClothProxyVertexFrame in ClothCommon.hlsli (smooth per-proxy-vertex frame for upsampling). */
	struct alignas(16) ProxyVertexFrameGPU
	{
		float4 SmoothNormal;    // xyz = unit smooth deformed proxy vertex normal, w = 0
		float4 DeformQuat;      // xyzw = unit quaternion mapping bind-pose frame -> deformed frame
		float4 PrevDeformQuat;  // xyzw = unit quaternion for LastFramePos (exact motion vectors)
	};
	static_assert(sizeof(ProxyVertexFrameGPU) == 48);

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

	/** @brief Mirrors ClothSignedLayerConstraint in ClothCommon.hlsli (one-sided outer-vs-inner shell separation). */
	struct alignas(16) SignedLayerConstraintGPU
	{
		uint32_t OuterIdx = kInvalidSimIndex;
		uint32_t InnerTriV0 = kInvalidSimIndex;
		uint32_t InnerTriV1 = kInvalidSimIndex;
		uint32_t InnerTriV2 = kInvalidSimIndex;
		float BaryU = 0.0f;
		float BaryV = 0.0f;
		float MinSignedSep = 0.35f;
		float SignFlip = 1.0f;
	};
	static_assert(sizeof(SignedLayerConstraintGPU) == 32);

	/** @brief Auto-fitted 2-tier tapered petticoat / crinoline support profile relative to pelvis bind pose. */
	struct PetticoatProfile
	{
		bool valid = false;
		float zOffsetTop = -2.0f;
		float zOffsetMid = -22.0f;
		float zOffsetHem = -44.0f;
		float radiusTop = 10.0f;
		float radiusMid = 14.0f;
		float radiusHem = 18.0f;
	};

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

	/** @brief Reference back to an owning shape's local bone slot for merged multi-shape cloth palettes. */
	struct MergedBoneRef
	{
		uint16_t shapeIdx = 0;
		uint16_t localBoneIdx = 0;
	};

	/** @brief Contiguous vertex slice inside RenderRestVertices / OutputVertices for one merged shape. */
	struct ShapeRenderSlice
	{
		uint32_t vertexOffset = 0;
		uint32_t vertexCount = 0;
	};

	/** @brief Lightweight extremal free-cloth sample vertex for exact zero-false-negative CPU capsule culling. */
	struct CullSampleVertex
	{
		float3 posBind{ 0.0f, 0.0f, 0.0f };
		float4 boneWeights{ 0.0f, 0.0f, 0.0f, 0.0f };
		uint32_t boneIndices[4]{ 0u, 0u, 0u, 0u };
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
		std::vector<MergedBoneRef> mergedBones;
		std::vector<ShapeRenderSlice> shapeSlices;
		std::vector<CullSampleVertex> cullSamples;
		float maxFreeTetherReach = 0.0f;
		bool usedDynamicMorphData = false;
		bool usedUvMask = false;
		bool usedProxyMesh = false;
		uint32_t originalSimCount = 0;

		uint32_t stretchConstraintCount = 0;
		uint32_t thicknessConstraintCount = 0;
		uint32_t bendConstraintCount = 0;
		uint32_t shellCount = 1;
		uint32_t collapsedSlaveShellCount = 0;
		uint32_t signedLayerConstraintCount = 0;
		PetticoatProfile petticoat{};

		std::vector<ColorBatch> stretchBatches;
		std::vector<ColorBatch> bendBatches;

		// Lightweight CPU-side topology metadata used ONLY when 3D debug wireframe/tether overlay is enabled
		std::vector<std::pair<uint32_t, uint32_t>> debugEdges;
		std::vector<std::pair<uint32_t, uint32_t>> debugTethers;
		std::vector<float> debugGeoDistNorm;
		std::vector<uint8_t> debugIsFree;

		std::shared_ptr<org::Buffer> simRestBuffer;
		std::shared_ptr<org::Buffer> renderRestBuffer;
		std::shared_ptr<org::Buffer> activeRenderIndexBuffer;
		std::shared_ptr<org::Buffer> stretchConstraintBuffer;
		std::shared_ptr<org::Buffer> stretchBatchBuffer;
		std::shared_ptr<org::Buffer> bendConstraintBuffer;
		std::shared_ptr<org::Buffer> bendBatchBuffer;
		std::shared_ptr<org::Buffer> clothTriangleBuffer;
		std::shared_ptr<org::Buffer> renderAdjTriBuffer;
		std::shared_ptr<org::Buffer> proxyAdjTriBuffer;
		std::shared_ptr<org::Buffer> signedLayerConstraintBuffer;
		std::shared_ptr<org::Buffer> selfColDataBuffer;
		float selfColCellSize = 4.0f;
	};

	/**
	 * @brief Extracts rest vertices (including BSDynamicTriShape morphs), UV mask channels, triangles,
	 * welded connected cloth regions (including cross-shape boundary seam welding), and graph-colored XPBD constraints.
	 */
	std::shared_ptr<CookedTopology> BuildTopologyFromGeometries(
		const std::vector<RE::BSGeometry*>& a_geometries,
		const ResolvedClothConfig& a_config);

	/** @brief Single-shape convenience wrapper around BuildTopologyFromGeometries. */
	std::shared_ptr<CookedTopology> BuildTopologyFromGeometry(
		RE::BSGeometry* a_geometry,
		const ResolvedClothConfig& a_config);

	/** @brief Returns true if the skin instance contains bones eligible for cloth weight harvesting. */
	bool HasClothCandidateBones(
		const RE::NiSkinInstance* a_skinInstance,
		const std::vector<std::string>& a_extraPatterns = {});
}
