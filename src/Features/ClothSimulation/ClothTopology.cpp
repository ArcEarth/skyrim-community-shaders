#include "ClothTopology.h"

#include "ClothConfig.h"
#include "ClothSmpInterop.h"
#include "Globals.h"

#include <DirectXPackedVector.h>
#include <algorithm>
#include <bit>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <numeric>
#include <queue>
#include <string_view>
#include <unordered_map>

namespace ClothSim
{
	namespace
	{
		constexpr float kSeedClothWeightThreshold = 0.25f;
		constexpr float kDoubleShellMaxThickness = 4.0f;
		constexpr float kDoubleShellNormalDotMax = -0.35f;
		constexpr float kDoubleShellComplianceScale = 0.02f;
		constexpr float kBackstopGeodesicScale = 0.20f;

		bool ContainsCaseInsensitive(std::string_view a_haystack, std::string_view a_needle)
		{
			if (a_needle.empty() || a_haystack.size() < a_needle.size())
				return false;

			auto it = std::search(
				a_haystack.begin(), a_haystack.end(),
				a_needle.begin(), a_needle.end(),
				[](char a_lhs, char a_rhs) {
					return std::tolower(static_cast<unsigned char>(a_lhs)) == std::tolower(static_cast<unsigned char>(a_rhs));
				});
			return it != a_haystack.end();
		}

		bool IsExcludedBodyPhysicsBone(std::string_view a_name)
		{
			return ContainsCaseInsensitive(a_name, "breast") ||
			       ContainsCaseInsensitive(a_name, "butt") ||
			       ContainsCaseInsensitive(a_name, "belly") ||
			       ContainsCaseInsensitive(a_name, "vagina") ||
			       ContainsCaseInsensitive(a_name, "genital") ||
			       ContainsCaseInsensitive(a_name, "labia") ||
			       ContainsCaseInsensitive(a_name, "anus") ||
			       ContainsCaseInsensitive(a_name, "nipple");
		}

		bool IsClothPhysicsBoneName(std::string_view a_name, const std::vector<std::string>& a_extraPatterns)
		{
			if (IsExcludedBodyPhysicsBone(a_name))
				return false;

			if (ContainsCaseInsensitive(a_name, "skirt") ||
				ContainsCaseInsensitive(a_name, "cape") ||
				ContainsCaseInsensitive(a_name, "cloak") ||
				ContainsCaseInsensitive(a_name, "robe") ||
				ContainsCaseInsensitive(a_name, "cloth") ||
				ContainsCaseInsensitive(a_name, "tassel") ||
				ContainsCaseInsensitive(a_name, "ribbon") ||
				ContainsCaseInsensitive(a_name, "scarf")) {
				return true;
			}

			for (const auto& pat : a_extraPatterns) {
				if (!pat.empty() && ContainsCaseInsensitive(a_name, pat))
					return true;
			}
			return false;
		}

		RE::BSGraphics::TriShape* ResolveTriShapeData(RE::BSGeometry* a_geometry, RE::NiSkinPartition* a_skinPartition)
		{
			if (a_skinPartition && a_skinPartition->numPartitions > 0 && a_skinPartition->partitions.data()) {
				if (auto* buffData = a_skinPartition->partitions[0].buffData; buffData && buffData->vertexBuffer)
					return buffData;
			}
			if (auto* rendererData = a_geometry->GetGeometryRuntimeData().rendererData; rendererData && rendererData->vertexBuffer)
				return rendererData;
			return nullptr;
		}

		bool ReadD3D11BufferStaging(ID3D11DeviceContext* a_context, ID3D11Buffer* a_srcBuffer, std::vector<uint8_t>& a_outBytes)
		{
			if (!a_context || !a_srcBuffer || !globals::d3d::device)
				return false;

			D3D11_BUFFER_DESC srcDesc{};
			a_srcBuffer->GetDesc(&srcDesc);
			if (srcDesc.ByteWidth == 0)
				return false;

			D3D11_BUFFER_DESC stagingDesc{};
			stagingDesc.ByteWidth = srcDesc.ByteWidth;
			stagingDesc.Usage = D3D11_USAGE_STAGING;
			stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;

			winrt::com_ptr<ID3D11Buffer> staging;
			if (FAILED(globals::d3d::device->CreateBuffer(&stagingDesc, nullptr, staging.put())))
				return false;

			a_context->CopyResource(staging.get(), a_srcBuffer);

			D3D11_MAPPED_SUBRESOURCE mapped{};
			if (FAILED(a_context->Map(staging.get(), 0, D3D11_MAP_READ, 0, &mapped)))
				return false;

			a_outBytes.resize(srcDesc.ByteWidth);
			std::memcpy(a_outBytes.data(), mapped.pData, srcDesc.ByteWidth);
			a_context->Unmap(staging.get(), 0);
			return true;
		}

		struct WeldKey
		{
			int32_t x;
			int32_t y;
			int32_t z;
			bool operator==(const WeldKey&) const = default;
		};

		struct WeldKeyHash
		{
			size_t operator()(const WeldKey& a_key) const noexcept
			{
				uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a_key.x)) * 73856093ull;
				h ^= static_cast<uint64_t>(static_cast<uint32_t>(a_key.y)) * 19349663ull;
				h ^= static_cast<uint64_t>(static_cast<uint32_t>(a_key.z)) * 83492791ull;
				return static_cast<size_t>(h ^ (h >> 33));
			}
		};

		uint64_t MakeEdgeKey(uint32_t a_v0, uint32_t a_v1)
		{
			const uint32_t lo = std::min(a_v0, a_v1);
			const uint32_t hi = std::max(a_v0, a_v1);
			return (static_cast<uint64_t>(lo) << 32) | hi;
		}

		float3 SafeNormalize(float3 a_vec, float3 a_fallback)
		{
			const float lenSq = a_vec.x * a_vec.x + a_vec.y * a_vec.y + a_vec.z * a_vec.z;
			if (lenSq <= 1e-10f)
				return a_fallback;
			const float invLen = 1.0f / std::sqrt(lenSq);
			return { a_vec.x * invLen, a_vec.y * invLen, a_vec.z * invLen };
		}

		float Dot3(const float3& a, const float3& b)
		{
			return a.x * b.x + a.y * b.y + a.z * b.z;
		}

		float3 Cross3(const float3& a, const float3& b)
		{
			return {
				a.y * b.z - a.z * b.y,
				a.z * b.x - a.x * b.z,
				a.x * b.y - a.y * b.x
			};
		}

		float3 Sub3(const float3& a, const float3& b)
		{
			return { a.x - b.x, a.y - b.y, a.z - b.z };
		}

		float3 Add3(const float3& a, const float3& b)
		{
			return { a.x + b.x, a.y + b.y, a.z + b.z };
		}

		float3 Scale3(const float3& a, float s)
		{
			return { a.x * s, a.y * s, a.z * s };
		}

		float LenSq3(const float3& v)
		{
			return Dot3(v, v);
		}

		// Returns closest point on triangle (a,b,c) to point p along with barycentric coordinates (u,v) for (b,c).
		float ClosestPointOnTriangle(const float3& p, const float3& a, const float3& b, const float3& c, float& outU, float& outV, float3& outPt)
		{
			const float3 ab = Sub3(b, a);
			const float3 ac = Sub3(c, a);
			const float3 ap = Sub3(p, a);
			const float d1 = Dot3(ab, ap);
			const float d2 = Dot3(ac, ap);
			if (d1 <= 0.0f && d2 <= 0.0f) {
				outU = 0.0f; outV = 0.0f; outPt = a;
				return LenSq3(ap);
			}
			const float3 bp = Sub3(p, b);
			const float d3 = Dot3(ab, bp);
			const float d4 = Dot3(ac, bp);
			if (d3 >= 0.0f && d4 <= d3) {
				outU = 1.0f; outV = 0.0f; outPt = b;
				return LenSq3(bp);
			}
			const float vc = d1 * d4 - d3 * d2;
			if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
				outU = d1 / (d1 - d3); outV = 0.0f;
				outPt = Add3(a, Scale3(ab, outU));
				return LenSq3(Sub3(p, outPt));
			}
			const float3 cp = Sub3(p, c);
			const float d5 = Dot3(ab, cp);
			const float d6 = Dot3(ac, cp);
			if (d6 >= 0.0f && d5 <= d6) {
				outU = 0.0f; outV = 1.0f; outPt = c;
				return LenSq3(cp);
			}
			const float vb = d5 * d2 - d1 * d6;
			if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
				outU = 0.0f; outV = d2 / (d2 - d6);
				outPt = Add3(a, Scale3(ac, outV));
				return LenSq3(Sub3(p, outPt));
			}
			const float va = d3 * d6 - d5 * d4;
			if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
				const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
				outU = 1.0f - w; outV = w;
				outPt = Add3(b, Scale3(Sub3(c, b), w));
				return LenSq3(Sub3(p, outPt));
			}
			const float denom = 1.0f / std::max(va + vb + vc, 1e-12f);
			outU = vb * denom;
			outV = vc * denom;
			outPt = Add3(a, Add3(Scale3(ab, outU), Scale3(ac, outV)));
			return LenSq3(Sub3(p, outPt));
		}

		float Dist3(const float3& a_a, const float3& a_b)
		{
			const float dx = a_a.x - a_b.x;
			const float dy = a_a.y - a_b.y;
			const float dz = a_a.z - a_b.z;
			return std::sqrt(dx * dx + dy * dy + dz * dz);
		}

		float Smoothstep(float a_edge0, float a_edge1, float a_x)
		{
			const float t = std::clamp((a_x - a_edge0) / std::max(a_edge1 - a_edge0, 1e-5f), 0.0f, 1.0f);
			return t * t * (3.0f - 2.0f * t);
		}

		/** @brief Greedy graph coloring of edge constraints so each batch has disjoint vertices (lock-free GPU dispatch). */
		std::vector<EdgeConstraintGPU> ColorConstraints(
			const std::vector<EdgeConstraintGPU>& a_input,
			uint32_t a_vertexCount,
			std::vector<ColorBatch>& a_outBatches)
		{
			a_outBatches.clear();
			if (a_input.empty())
				return {};

			std::vector<uint64_t> usedMask(a_vertexCount, 0ull);
			std::vector<std::vector<EdgeConstraintGPU>> buckets;

			for (const auto& c : a_input) {
				if (c.V0 >= a_vertexCount || c.V1 >= a_vertexCount || c.V0 == c.V1)
					continue;

				const uint64_t combined = usedMask[c.V0] | usedMask[c.V1];
				uint32_t color = 0;
				if (~combined != 0ull) {
					color = static_cast<uint32_t>(std::countr_one(combined));
					usedMask[c.V0] |= (1ull << color);
					usedMask[c.V1] |= (1ull << color);
				} else {
					color = static_cast<uint32_t>(buckets.size());
				}

				if (color >= buckets.size())
					buckets.resize(color + 1);
				buckets[color].push_back(c);
			}

			std::vector<EdgeConstraintGPU> ordered;
			ordered.reserve(a_input.size());
			for (const auto& bucket : buckets) {
				if (bucket.empty())
					continue;
				ColorBatch batch{};
				batch.offset = static_cast<uint32_t>(ordered.size());
				batch.count = static_cast<uint32_t>(bucket.size());
				ordered.insert(ordered.end(), bucket.begin(), bucket.end());
				a_outBatches.push_back(batch);
			}
			return ordered;
		}

		template <typename T>
		std::unique_ptr<Buffer> CreateImmutableStructuredBuffer(const std::vector<T>& a_data, const char* a_name)
		{
			if (a_data.empty())
				return nullptr;
			D3D11_BUFFER_DESC desc = StructuredBufferDesc<T>(a_data.size(), false, false);
			D3D11_SUBRESOURCE_DATA init{};
			init.pSysMem = a_data.data();
			auto buf = std::make_unique<Buffer>(desc, &init, a_name);
			D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
			srvDesc.Format = DXGI_FORMAT_UNKNOWN;
			srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
			srvDesc.Buffer.FirstElement = 0;
			srvDesc.Buffer.NumElements = static_cast<UINT>(a_data.size());
			buf->CreateSRV(srvDesc);
			return buf;
		}
	}

	bool HasClothCandidateBones(const RE::NiSkinInstance* a_skinInstance, const std::vector<std::string>& a_extraPatterns)
	{
		if (!a_skinInstance || !a_skinInstance->skinData || !a_skinInstance->bones)
			return false;

		const uint32_t boneCount = a_skinInstance->skinData->GetBoneCount();
		for (uint32_t i = 0; i < boneCount; ++i) {
			const auto* bone = a_skinInstance->bones[i];
			if (bone && !bone->name.empty() && IsClothPhysicsBoneName(bone->name.c_str(), a_extraPatterns))
				return true;
		}
		return false;
	}

	std::shared_ptr<CookedTopology> BuildTopologyFromGeometry(
		RE::BSGeometry* a_geometry,
		ID3D11DeviceContext* a_context,
		const ResolvedClothConfig& a_config)
	{
		if (!a_geometry)
			return nullptr;

		auto* skinInstance = a_geometry->GetGeometryRuntimeData().skinInstance.get();
		if (!skinInstance || !skinInstance->skinData || !skinInstance->skinPartition || !skinInstance->bones)
			return nullptr;

		auto* skinData = skinInstance->skinData.get();
		auto* skinPartition = skinInstance->skinPartition.get();
		const uint32_t boneCount = skinData->GetBoneCount();
		if (boneCount == 0 || skinPartition->numPartitions == 0)
			return nullptr;

		auto* triShape = ResolveTriShapeData(a_geometry, skinPartition);
		if (!triShape || !triShape->vertexBuffer)
			return nullptr;

		auto vertexDesc = triShape->vertexDesc;
		const uint64_t rawDesc = std::bit_cast<uint64_t>(vertexDesc);
		uint32_t stride = static_cast<uint32_t>((rawDesc & 0xFu) * sizeof(uint32_t));
		if (stride == 0)
			stride = vertexDesc.GetSize();
		if (stride < 16)
			return nullptr;

		auto* d3dVertexBuffer = reinterpret_cast<ID3D11Buffer*>(triShape->vertexBuffer);
		D3D11_BUFFER_DESC vbDesc{};
		d3dVertexBuffer->GetDesc(&vbDesc);
		const uint32_t renderVertexCount = vbDesc.ByteWidth / stride;
		if (renderVertexCount == 0)
			return nullptr;

		const uint8_t* rawVertices = triShape->rawVertexData;
		std::vector<uint8_t> stagingVertices;
		if (!rawVertices) {
			if (!ReadD3D11BufferStaging(a_context, d3dVertexBuffer, stagingVertices) ||
				stagingVertices.size() < static_cast<size_t>(renderVertexCount) * stride) {
				logger::warn("[ClothSimulation] Failed to read vertex buffer for '{}'", a_geometry->name.c_str());
				return nullptr;
			}
			rawVertices = stagingVertices.data();
		}

		// Capture live BodySlide / RaceMenu morphed positions if this is a BSDynamicTriShape
		std::vector<float4> dynamicMorphPos;
		bool usedDynamicMorph = false;
		if (auto* dynShape = a_geometry->AsDynamicTriShape()) {
			auto& dynData = dynShape->GetDynamicTrishapeRuntimeData();
			RE::BSSpinLockGuard locker(dynData.lock);
			if (dynData.dynamicData && dynData.dataSize >= renderVertexCount * sizeof(float4)) {
				dynamicMorphPos.resize(renderVertexCount);
				std::memcpy(dynamicMorphPos.data(), dynData.dynamicData, static_cast<size_t>(renderVertexCount) * sizeof(float4));
				usedDynamicMorph = true;
			}
		}

		const bool hasUV = vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_UV);
		const bool hasNormal = vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_NORMAL);
		const bool hasTangent = vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_TANGENT);
		const bool hasSkinning = vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_SKINNED);
		const uint32_t uvOffset = vertexDesc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0);
		const uint32_t normalOffset = vertexDesc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_NORMAL);
		const uint32_t binormalOffset = vertexDesc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_BINORMAL);
		const uint32_t skinOffset = vertexDesc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_SKINNING);
		const bool halfPositions = (uvOffset == 8);

		if (!hasSkinning || skinOffset + 12 > stride)
			return nullptr;

		std::vector<bool> isClothBone(boneCount, false);
		std::vector<bool> isPinBone(boneCount, false);
		bool anyClothBone = false;
		bool anyPinBone = false;
		for (uint32_t b = 0; b < boneCount; ++b) {
			const auto* bone = skinInstance->bones[b];
			if (!bone || bone->name.empty())
				continue;
			const std::string_view cleanName = StripSmpAutoRenamePrefix(bone->name.c_str());
			if (a_config.pinMode == PinMode::SmpXml) {
				// Exact match against dynamic (mass > 0) cloth bones from the SMP XML so mass=0 roots stay pinned!
				if (SmpImporter::MatchesAnyExactBone(cleanName, a_config.smpDynamicBones)) {
					isClothBone[b] = true;
					anyClothBone = true;
				}
			} else {
				if (IsClothPhysicsBoneName(cleanName, a_config.extraClothBones)) {
					isClothBone[b] = true;
					anyClothBone = true;
				}
			}
			for (const auto& pat : a_config.pinBones) {
				if (!pat.empty() && ContainsCaseInsensitive(cleanName, pat)) {
					isPinBone[b] = true;
					anyPinBone = true;
					break;
				}
			}
		}

		const auto* uvMask = (a_config.maskTexture && a_config.maskTexture->IsValid()) ? a_config.maskTexture.get() : nullptr;
		const bool useMask = uvMask != nullptr && hasUV && uvOffset + 4 <= stride;

		if ((a_config.pinMode == PinMode::AutoBones || a_config.pinMode == PinMode::SmpXml) && !anyClothBone)
			return nullptr;
		if (a_config.pinMode == PinMode::Mask && !useMask)
			return nullptr;
		if (a_config.pinMode == PinMode::MaskAndBones && (!anyClothBone || !useMask))
			return nullptr;
		if (a_config.pinMode == PinMode::PinBones) {
			if (a_config.requireClothBones && !anyClothBone)
				return nullptr;
			if (!anyPinBone)
				logger::info("[ClothSimulation] '{}' has no bones matching pinBones list; falling back to top-Z pinning if needed", a_geometry->name.c_str());
		}

		// Detect whether rawVertexData stores partition-local bone indices (>80-bone split meshes)
		// or already-global NiSkinInstance bone indices (standard Skyrim SE bs_ver=100 unified VB).
		const bool usePartitionBoneRemap = (boneCount > 80);
		std::vector<uint32_t> vertexPartition(renderVertexCount, 0u);
		if (usePartitionBoneRemap && skinPartition->numPartitions > 1 && skinPartition->partitions.data()) {
			for (uint32_t pi = 0; pi < skinPartition->numPartitions; ++pi) {
				const auto& part = skinPartition->partitions[pi];
				if (part.vertexMap) {
					for (uint16_t vi = 0; vi < part.vertices; ++vi) {
						const uint16_t globalV = part.vertexMap[vi];
						if (globalV < renderVertexCount)
							vertexPartition[globalV] = pi;
					}
				}
			}
		}

		// 1. Decode all render vertices (plus UV mask samples) and weld coincident bind-pose positions
		std::vector<RenderRestVertexGPU> renderVerts(renderVertexCount);
		std::vector<uint32_t> renderToWelded(renderVertexCount, 0u);

		struct WeldedAccum
		{
			float3 pos{};
			float3 normalSum{};
			float maxFreeWeight = 0.0f;
			float maxClothBoneWeight = 0.0f;
			float maxPinBoneWeight = 0.0f;
			float backstopSum = 0.0f;
			float stiffnessSum = 0.0f;
			float windSum = 0.0f;
			uint32_t repRenderVert = 0;
			uint32_t count = 0;
		};
		std::vector<WeldedAccum> weldedVerts;
		std::unordered_map<WeldKey, uint32_t, WeldKeyHash> weldMap;
		weldMap.reserve(renderVertexCount);

		for (uint32_t vi = 0; vi < renderVertexCount; ++vi) {
			const uint8_t* vptr = rawVertices + static_cast<size_t>(vi) * stride;

			float pos[4]{};
			if (halfPositions) {
				const auto* h = reinterpret_cast<const uint16_t*>(vptr);
				for (int c = 0; c < 4; ++c)
					pos[c] = DirectX::PackedVector::XMConvertHalfToFloat(h[c]);
			} else {
				std::memcpy(pos, vptr, sizeof(pos));
			}

			if (usedDynamicMorph) {
				pos[0] = dynamicMorphPos[vi].x;
				pos[1] = dynamicMorphPos[vi].y;
				pos[2] = dynamicMorphPos[vi].z;
			}

			float2 uv{ 0.0f, 0.0f };
			if (hasUV && uvOffset + 4 <= stride) {
				const auto* huv = reinterpret_cast<const uint16_t*>(vptr + uvOffset);
				uv.x = DirectX::PackedVector::XMConvertHalfToFloat(huv[0]);
				uv.y = DirectX::PackedVector::XMConvertHalfToFloat(huv[1]);
			}

			float3 normalBind{ 0.0f, 0.0f, 1.0f };
			float3 bitangentBind{ 0.0f, 1.0f, 0.0f };
			float3 tangentBind{ 1.0f, 0.0f, 0.0f };
			if (hasNormal && normalOffset + 4 <= stride) {
				const uint8_t* n = vptr + normalOffset;
				normalBind = SafeNormalize({ n[0] / 127.5f - 1.0f, n[1] / 127.5f - 1.0f, n[2] / 127.5f - 1.0f }, { 0.0f, 0.0f, 1.0f });
				if (hasTangent && binormalOffset + 4 <= stride) {
					const uint8_t* b = vptr + binormalOffset;
					bitangentBind = SafeNormalize({ b[0] / 127.5f - 1.0f, b[1] / 127.5f - 1.0f, b[2] / 127.5f - 1.0f }, { 0.0f, 1.0f, 0.0f });
					tangentBind = SafeNormalize({ pos[3], n[3] / 127.5f - 1.0f, b[3] / 127.5f - 1.0f }, { 1.0f, 0.0f, 0.0f });
				}
			}

			const auto* hw = reinterpret_cast<const uint16_t*>(vptr + skinOffset);
			const uint8_t* bi = vptr + skinOffset + 8;

			float weights[4]{};
			uint32_t indices[4]{};
			float weightSum = 0.0f;
			const auto& part = skinPartition->partitions[vertexPartition[vi]];

			for (int k = 0; k < 4; ++k) {
				weights[k] = std::max(0.0f, DirectX::PackedVector::XMConvertHalfToFloat(hw[k]));
				uint32_t idx = bi[k];
				if (usePartitionBoneRemap && part.bones && idx < part.numBones)
					idx = part.bones[idx];
				indices[k] = std::min(idx, boneCount - 1u);
				weightSum += weights[k];
			}

			if (weightSum > 1e-6f) {
				const float invSum = 1.0f / weightSum;
				for (int k = 0; k < 4; ++k)
					weights[k] *= invSum;
			} else {
				weights[0] = 1.0f;
				weights[1] = weights[2] = weights[3] = 0.0f;
			}

			float boneClothWeight = 0.0f;
			float bonePinWeight = 0.0f;
			for (int k = 0; k < 4; ++k) {
				if (weights[k] > 0.0f) {
					if (isClothBone[indices[k]])
						boneClothWeight += weights[k];
					if (isPinBone[indices[k]])
						bonePinWeight += weights[k];
				}
			}
			boneClothWeight = std::clamp(boneClothWeight, 0.0f, 1.0f);
			bonePinWeight = std::clamp(bonePinWeight, 0.0f, 1.0f);

			float4 maskSample{ 1.0f, 1.0f, 0.5f, 1.0f };
			if (useMask)
				maskSample = uvMask->Sample(uv.x, uv.y);

			float freeWeight = boneClothWeight;
			switch (a_config.pinMode) {
			case PinMode::Mask:
				freeWeight = maskSample.x;
				break;
			case PinMode::MaskAndBones:
				freeWeight = boneClothWeight * maskSample.x;
				break;
			case PinMode::TopZ:
				freeWeight = 1.0f;
				break;
			case PinMode::PinBones: {
				const float pinThresh = std::clamp(a_config.pinBoneThreshold, 0.01f, 0.99f);
				const float unpinned = std::clamp(1.0f - bonePinWeight / pinThresh, 0.0f, 1.0f);
				freeWeight = useMask ? (unpinned * maskSample.x) : unpinned;
				break;
			}
			case PinMode::AutoBones:
			default:
				freeWeight = useMask ? (boneClothWeight * maskSample.x) : boneClothWeight;
				break;
			}
			freeWeight = std::clamp(freeWeight, 0.0f, 1.0f);

			RenderRestVertexGPU rv{};
			rv.PosBind = { pos[0], pos[1], pos[2], 0.0f };
			rv.NormalBind = { normalBind.x, normalBind.y, normalBind.z, tangentBind.x };
			rv.BitangentBind = { bitangentBind.x, bitangentBind.y, bitangentBind.z, tangentBind.y };
			rv.TangentExtra = { tangentBind.z, freeWeight, 0.0f, 0.0f };
			rv.BoneWeights = { weights[0], weights[1], weights[2], weights[3] };
			for (int k = 0; k < 4; ++k)
				rv.BoneIndices[k] = indices[k];
			rv.ActiveSimIdx = kInvalidSimIndex;
			renderVerts[vi] = rv;

			const WeldKey key{
				static_cast<int32_t>(std::lround(pos[0] * 100.0f)),
				static_cast<int32_t>(std::lround(pos[1] * 100.0f)),
				static_cast<int32_t>(std::lround(pos[2] * 100.0f))
			};
			auto [it, inserted] = weldMap.try_emplace(key, static_cast<uint32_t>(weldedVerts.size()));
			if (inserted) {
				WeldedAccum w{};
				w.pos = { pos[0], pos[1], pos[2] };
				w.normalSum = normalBind;
				w.maxFreeWeight = freeWeight;
				w.maxClothBoneWeight = boneClothWeight;
				w.maxPinBoneWeight = bonePinWeight;
				w.backstopSum = maskSample.y;
				w.stiffnessSum = maskSample.z;
				w.windSum = maskSample.w;
				w.repRenderVert = vi;
				w.count = 1;
				weldedVerts.push_back(w);
			} else {
				auto& w = weldedVerts[it->second];
				w.normalSum.x += normalBind.x;
				w.normalSum.y += normalBind.y;
				w.normalSum.z += normalBind.z;
				w.maxFreeWeight = std::max(w.maxFreeWeight, freeWeight);
				w.maxClothBoneWeight = std::max(w.maxClothBoneWeight, boneClothWeight);
				w.maxPinBoneWeight = std::max(w.maxPinBoneWeight, bonePinWeight);
				w.backstopSum += maskSample.y;
				w.stiffnessSum += maskSample.z;
				w.windSum += maskSample.w;
				++w.count;
			}
			renderToWelded[vi] = it->second;
		}

		const uint32_t weldedCount = static_cast<uint32_t>(weldedVerts.size());

		// 2. Extract triangles from all skin partitions (CPU rawIndexData, or D3D11 staging fallback)
		std::vector<uint32_t> renderTriangles;
		if (skinPartition->partitions.data()) {
			for (uint32_t pi = 0; pi < skinPartition->numPartitions; ++pi) {
				const auto& part = skinPartition->partitions[pi];
				if (part.triangles == 0 || !part.buffData)
					continue;
				const size_t idxCount = static_cast<size_t>(part.triangles) * 3;
				const uint16_t* idxPtr = part.buffData->rawIndexData;
				std::vector<uint8_t> stagingIdx;
				if (!idxPtr && part.buffData->indexBuffer) {
					if (ReadD3D11BufferStaging(a_context, reinterpret_cast<ID3D11Buffer*>(part.buffData->indexBuffer), stagingIdx) &&
						stagingIdx.size() >= idxCount * sizeof(uint16_t)) {
						idxPtr = reinterpret_cast<const uint16_t*>(stagingIdx.data());
					}
				}
				if (!idxPtr)
					continue;
				const size_t base = renderTriangles.size();
				renderTriangles.resize(base + idxCount);
				for (size_t i = 0; i < idxCount; ++i)
					renderTriangles[base + i] = std::min(static_cast<uint32_t>(idxPtr[i]), renderVertexCount - 1u);
			}
		}

		const uint32_t totalTriCount = static_cast<uint32_t>(renderTriangles.size() / 3);
		if (totalTriCount == 0) {
			logger::warn("[ClothSimulation] No triangles extracted for '{}'", a_geometry->name.c_str());
			return nullptr;
		}

		// 3. Build welded adjacency and filter out stray weight bleed via connected-component clustering
		std::vector<std::vector<uint32_t>> weldedAdj(weldedCount);
		auto addAdj = [&](uint32_t a, uint32_t b) {
			if (a != b) {
				weldedAdj[a].push_back(b);
				weldedAdj[b].push_back(a);
			}
		};
		for (uint32_t t = 0; t < totalTriCount; ++t) {
			const uint32_t w0 = renderToWelded[renderTriangles[t * 3 + 0]];
			const uint32_t w1 = renderToWelded[renderTriangles[t * 3 + 1]];
			const uint32_t w2 = renderToWelded[renderTriangles[t * 3 + 2]];
			addAdj(w0, w1);
			addAdj(w1, w2);
			addAdj(w2, w0);
		}
		for (auto& adj : weldedAdj) {
			std::sort(adj.begin(), adj.end());
			adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
		}

		const float freeThresh = std::clamp(a_config.freeWeightThreshold, 0.01f, 0.95f);
		const float pinThresh = std::clamp(a_config.pinBoneThreshold, 0.01f, 0.99f);
		const uint32_t minClusterSize = std::max(a_config.minClusterSize, 3u);

		std::vector<uint8_t> isFreeWelded(weldedCount, 0);
		std::vector<uint8_t> visited(weldedCount, 0);
		std::vector<uint32_t> bfsQueue;
		bfsQueue.reserve(weldedCount);

		if (a_config.pinMode == PinMode::PinBones) {
			// PinBones mode: vertices with pinBoneWeight >= pinThresh form a pin barrier.
			// When requireClothBones is true (multi-part armor NIFs like Nightingale), flood-fill starts only from
			// cloth-bone seed clusters so torso/legs remain completely untouched while the entire cape expands up to the pinBones seam!
			auto isUnpinnedCandidate = [&](uint32_t w) -> bool {
				if (weldedVerts[w].maxPinBoneWeight >= pinThresh)
					return false;
				return !useMask || weldedVerts[w].maxFreeWeight >= freeThresh;
			};

			if (a_config.requireClothBones) {
				for (uint32_t w = 0; w < weldedCount; ++w) {
					if (visited[w] || weldedVerts[w].maxClothBoneWeight < freeThresh || !isUnpinnedCandidate(w))
						continue;

					bfsQueue.clear();
					bfsQueue.push_back(w);
					visited[w] = 1;
					uint32_t strongSeeds = 0;

					for (size_t qi = 0; qi < bfsQueue.size(); ++qi) {
						const uint32_t cur = bfsQueue[qi];
						if (weldedVerts[cur].maxClothBoneWeight >= std::max(kSeedClothWeightThreshold, freeThresh))
							++strongSeeds;
						for (uint32_t nb : weldedAdj[cur]) {
							if (!visited[nb] && isUnpinnedCandidate(nb)) {
								visited[nb] = 1;
								bfsQueue.push_back(nb);
							}
						}
					}

					if (bfsQueue.size() >= minClusterSize && strongSeeds >= 4) {
						for (uint32_t v : bfsQueue)
							isFreeWelded[v] = 1;
					}
				}
			} else {
				// Standalone cape/cloak/skirt shape: every unpinned connected cluster >= minClusterSize is free cloth
				for (uint32_t w = 0; w < weldedCount; ++w) {
					if (visited[w] || !isUnpinnedCandidate(w))
						continue;

					bfsQueue.clear();
					bfsQueue.push_back(w);
					visited[w] = 1;

					for (size_t qi = 0; qi < bfsQueue.size(); ++qi) {
						const uint32_t cur = bfsQueue[qi];
						for (uint32_t nb : weldedAdj[cur]) {
							if (!visited[nb] && isUnpinnedCandidate(nb)) {
								visited[nb] = 1;
								bfsQueue.push_back(nb);
							}
						}
					}

					if (bfsQueue.size() >= minClusterSize) {
						for (uint32_t v : bfsQueue)
							isFreeWelded[v] = 1;
					}
				}
			}
		} else {
			for (uint32_t w = 0; w < weldedCount; ++w) {
				if (visited[w] || weldedVerts[w].maxFreeWeight < freeThresh)
					continue;

				bfsQueue.clear();
				bfsQueue.push_back(w);
				visited[w] = 1;
				uint32_t strongSeeds = 0;

				for (size_t qi = 0; qi < bfsQueue.size(); ++qi) {
					const uint32_t cur = bfsQueue[qi];
					if (weldedVerts[cur].maxFreeWeight >= std::max(kSeedClothWeightThreshold, freeThresh))
						++strongSeeds;
					for (uint32_t nb : weldedAdj[cur]) {
						if (!visited[nb] && weldedVerts[nb].maxFreeWeight >= freeThresh) {
							visited[nb] = 1;
							bfsQueue.push_back(nb);
						}
					}
				}

				const uint32_t requiredSeeds = (a_config.pinMode == PinMode::Mask || a_config.pinMode == PinMode::SmpXml) ? 4u : 8u;
				if (bfsQueue.size() >= minClusterSize && strongSeeds >= requiredSeeds) {
					for (uint32_t v : bfsQueue)
						isFreeWelded[v] = 1;
				}
			}
		}

		// 4. Identify pinned 1-ring boundary anchors around free cloth vertices + collect active sim subset
		std::vector<uint8_t> isActiveWelded(weldedCount, 0);
		std::vector<uint32_t> pinnedSeeds;
		if (a_config.pinMode != PinMode::TopZ) {
			for (uint32_t w = 0; w < weldedCount; ++w) {
				if (!isFreeWelded[w])
					continue;
				isActiveWelded[w] = 1;
				for (uint32_t nb : weldedAdj[w]) {
					if (!isFreeWelded[nb]) {
						if (!isActiveWelded[nb]) {
							isActiveWelded[nb] = 1;
							pinnedSeeds.push_back(nb);
						}
					}
				}
			}
		} else {
			for (uint32_t w = 0; w < weldedCount; ++w) {
				if (isFreeWelded[w])
					isActiveWelded[w] = 1;
			}
		}

		// Fallback (or explicit TopZ mode): pin top Z band of the free cloth region
		if (pinnedSeeds.empty()) {
			float maxZ = -FLT_MAX;
			for (uint32_t w = 0; w < weldedCount; ++w) {
				if (isFreeWelded[w])
					maxZ = std::max(maxZ, weldedVerts[w].pos.z);
			}
			for (uint32_t w = 0; w < weldedCount; ++w) {
				if (isFreeWelded[w] && weldedVerts[w].pos.z >= maxZ - 3.0f) {
					isFreeWelded[w] = 0;
					pinnedSeeds.push_back(w);
				}
			}
		}

		std::vector<uint32_t> weldedToActive(weldedCount, kInvalidSimIndex);
		std::vector<uint32_t> activeToWelded;
		activeToWelded.reserve(weldedCount);
		uint32_t freeSimCount = 0;
		for (uint32_t w = 0; w < weldedCount; ++w) {
			if (!isActiveWelded[w])
				continue;
			weldedToActive[w] = static_cast<uint32_t>(activeToWelded.size());
			activeToWelded.push_back(w);
			if (isFreeWelded[w])
				++freeSimCount;
		}

		const uint32_t originalSimCount = static_cast<uint32_t>(activeToWelded.size());
		if (freeSimCount == 0 || originalSimCount == 0)
			return nullptr;

		// 4b. Automatic cook-time edge-collapse proxy mesh for high-poly outfits (>896 active sim verts)
		// Keeps pinned seams rigid, prevents flipped/degenerate triangles, and targets the fast Fused LDS budget.
		constexpr uint32_t kProxyTriggerThreshold = 896u;
		bool useProxyMesh = false;
		uint32_t activeSimCount = originalSimCount;
		std::vector<SimRestParticleGPU> simParticles;
		std::vector<float> particleComplianceScale;
		std::vector<float> debugGeoDistNorm;
		std::vector<uint8_t> debugIsFree;
		std::vector<std::pair<uint32_t, uint32_t>> debugTethers;
		std::vector<SimTriangleGPU> clothTriangles;
		std::vector<std::vector<uint32_t>> renderVertIncidentTris(renderVertexCount);

		auto computeTethersAndParticles = [&](
			uint32_t a_vertCount,
			const std::vector<float3>& a_pos,
			const std::vector<float3>& a_norm,
			const std::vector<uint8_t>& a_isFree,
			const std::vector<float>& a_backstop,
			const std::vector<float>& a_stiff,
			const std::vector<float>& a_wind,
			const std::vector<float>& a_freeWt,
			const std::vector<float>& a_clothWt,
			const std::vector<float>& a_pinWt,
			const std::vector<float4>& a_boneWts,
			const std::vector<std::array<uint32_t, 4>>& a_boneIdx,
			const std::vector<std::vector<uint32_t>>& a_adj) -> bool {
			std::vector<float> geoDist(a_vertCount, FLT_MAX);
			std::vector<uint32_t> tetherAnchor(a_vertCount, kInvalidSimIndex);
			using PQNode = std::pair<float, uint32_t>;
			std::priority_queue<PQNode, std::vector<PQNode>, std::greater<PQNode>> pq;
			uint32_t seedCount = 0;
			for (uint32_t a = 0; a < a_vertCount; ++a) {
				if (!a_isFree[a]) {
					geoDist[a] = 0.0f;
					tetherAnchor[a] = a;
					pq.push({ 0.0f, a });
					++seedCount;
				}
			}
			if (seedCount == 0) {
				float maxZ = -FLT_MAX;
				for (uint32_t a = 0; a < a_vertCount; ++a)
					maxZ = std::max(maxZ, a_pos[a].z);
				for (uint32_t a = 0; a < a_vertCount; ++a) {
					if (a_pos[a].z >= maxZ - 3.0f) {
						geoDist[a] = 0.0f;
						tetherAnchor[a] = a;
						pq.push({ 0.0f, a });
					}
				}
			}
			while (!pq.empty()) {
				const auto [d, u] = pq.top();
				pq.pop();
				if (d > geoDist[u])
					continue;
				for (uint32_t v : a_adj[u]) {
					const float nd = d + Dist3(a_pos[u], a_pos[v]);
					if (nd < geoDist[v]) {
						geoDist[v] = nd;
						tetherAnchor[v] = tetherAnchor[u];
						pq.push({ nd, v });
					}
				}
			}
			float maxGeoDist = 1.0f;
			for (uint32_t a = 0; a < a_vertCount; ++a) {
				if (geoDist[a] == FLT_MAX) {
					geoDist[a] = 0.0f;
					tetherAnchor[a] = a;
				} else {
					maxGeoDist = std::max(maxGeoDist, geoDist[a]);
				}
			}

			simParticles.assign(a_vertCount, SimRestParticleGPU{});
			particleComplianceScale.assign(a_vertCount, 1.0f);
			debugGeoDistNorm.assign(a_vertCount, 0.0f);
			debugIsFree.assign(a_vertCount, 0);
			debugTethers.clear();
			freeSimCount = 0;

			for (uint32_t a = 0; a < a_vertCount; ++a) {
				const bool isFree = (a_isFree[a] != 0) && (geoDist[a] > 0.0f);
				const float gd = geoDist[a];
				const float maskBackstop = useMask ? a_backstop[a] : 1.0f;
				const float maskStiff = useMask ? a_stiff[a] : 0.5f;
				const float maskWind = useMask ? a_wind[a] : 1.0f;
				const float maskMaxDistMult = useMask ? std::clamp(a_freeWt[a], 0.1f, 1.0f) : 1.0f;
				const float pinFeather = (a_config.pinMode == PinMode::PinBones) ? (0.30f + 0.70f * std::clamp(1.0f - a_pinWt[a] / pinThresh, 0.0f, 1.0f)) :
				                         (a_config.pinMode == PinMode::SmpXml) ? (0.25f + 0.75f * std::clamp(a_clothWt[a], 0.0f, 1.0f)) :
				                                                                 1.0f;
				particleComplianceScale[a] = useMask ? std::clamp(std::pow(0.25f, (maskStiff - 0.5f) * 2.0f), 0.15f, 3.0f) : 1.0f;
				const float invMass = isFree ? ((0.15f + 0.85f * Smoothstep(0.0f, 5.0f, gd)) * pinFeather) : 0.0f;
				const float maxDist = isFree ? (gd * a_config.maxDistanceGeodesicScale * maskMaxDistMult * pinFeather) : 0.0f;
				const float tetherLen = isFree ? (gd * a_config.tetherGeodesicScale) : 0.0f;
				const float backstop = isFree ? (gd * kBackstopGeodesicScale * a_config.backstopDepthScale * maskBackstop) : 0.0f;
				const float3 avgNormal = SafeNormalize(a_norm[a], { 0.0f, -1.0f, 0.0f });

				SimRestParticleGPU sp{};
				sp.PosBind = { a_pos[a].x, a_pos[a].y, a_pos[a].z, invMass };
				sp.NormalBind = { avgNormal.x, avgNormal.y, avgNormal.z, maxDist };
				sp.TetherData = { tetherLen, backstop, isFree ? Smoothstep(0.0f, 3.0f, gd) : 0.0f, std::clamp(maskWind, 0.0f, 2.0f) };
				sp.BoneWeights = a_boneWts[a];
				for (int k = 0; k < 4; ++k)
					sp.BoneIndices[k] = a_boneIdx[a][k];
				sp.TetherAnchor = isFree ? tetherAnchor[a] : kInvalidSimIndex;
				simParticles[a] = sp;

				debugIsFree[a] = isFree ? 1u : 0u;
				debugGeoDistNorm[a] = isFree ? std::clamp(gd / maxGeoDist, 0.0f, 1.0f) : 0.0f;
				if (isFree) {
					++freeSimCount;
					if (tetherAnchor[a] < a_vertCount && tetherAnchor[a] != a)
						debugTethers.emplace_back(a, tetherAnchor[a]);
				}
			}
			return freeSimCount > 0;
		};

		// Attempt automatic proxy decimation when enabled and mesh exceeds LDS threshold
		if (a_config.enableProxyMesh && originalSimCount > kProxyTriggerThreshold) {
			struct PVert
			{
				float3 pos{};
				float3 norm{};
				float backstop = 1.0f;
				float stiff = 0.5f;
				float wind = 1.0f;
				float freeWt = 1.0f;
				float clothWt = 0.0f;
				float pinWt = 0.0f;
				float4 boneWeights{};
				std::array<uint32_t, 4> boneIdx{};
				bool pinned = false;
				bool boundary = false;
				bool alive = true;
				uint32_t version = 0;
				std::vector<uint32_t> tris;
			};
			struct PTri
			{
				uint32_t v[3]{};
				float3 normal{};
				bool alive = true;
			};

			std::vector<PVert> pVerts(originalSimCount);
			for (uint32_t a = 0; a < originalSimCount; ++a) {
				const uint32_t w = activeToWelded[a];
				const auto& wa = weldedVerts[w];
				const auto& rep = renderVerts[wa.repRenderVert];
				const float invCnt = wa.count > 0 ? (1.0f / static_cast<float>(wa.count)) : 1.0f;
				auto& pv = pVerts[a];
				pv.pos = wa.pos;
				pv.norm = SafeNormalize(wa.normalSum, { rep.NormalBind.x, rep.NormalBind.y, rep.NormalBind.z });
				pv.backstop = useMask ? (wa.backstopSum * invCnt) : 1.0f;
				pv.stiff = useMask ? (wa.stiffnessSum * invCnt) : 0.5f;
				pv.wind = useMask ? (wa.windSum * invCnt) : 1.0f;
				pv.freeWt = wa.maxFreeWeight;
				pv.clothWt = wa.maxClothBoneWeight;
				pv.pinWt = wa.maxPinBoneWeight;
				pv.boneWeights = rep.BoneWeights;
				for (int k = 0; k < 4; ++k)
					pv.boneIdx[k] = rep.BoneIndices[k];
				pv.pinned = (isFreeWelded[w] == 0);
			}

			std::vector<PTri> pTris;
			std::unordered_map<uint64_t, uint32_t> edgeTriCnt;
			pTris.reserve(totalTriCount);
			for (uint32_t t = 0; t < totalTriCount; ++t) {
				const uint32_t a0 = weldedToActive[renderToWelded[renderTriangles[t * 3 + 0]]];
				const uint32_t a1 = weldedToActive[renderToWelded[renderTriangles[t * 3 + 1]]];
				const uint32_t a2 = weldedToActive[renderToWelded[renderTriangles[t * 3 + 2]]];
				if (a0 == kInvalidSimIndex || a1 == kInvalidSimIndex || a2 == kInvalidSimIndex)
					continue;
				if (a0 == a1 || a1 == a2 || a2 == a0)
					continue;
				const float3 n = SafeNormalize(Cross3(Sub3(pVerts[a1].pos, pVerts[a0].pos), Sub3(pVerts[a2].pos, pVerts[a0].pos)), { 0.0f, 0.0f, 1.0f });
				const uint32_t tid = static_cast<uint32_t>(pTris.size());
				pTris.push_back({ { a0, a1, a2 }, n, true });
				pVerts[a0].tris.push_back(tid);
				pVerts[a1].tris.push_back(tid);
				pVerts[a2].tris.push_back(tid);
				++edgeTriCnt[MakeEdgeKey(a0, a1)];
				++edgeTriCnt[MakeEdgeKey(a1, a2)];
				++edgeTriCnt[MakeEdgeKey(a2, a0)];
			}
			for (const auto& [ek, cnt] : edgeTriCnt) {
				if (cnt == 1) {
					pVerts[static_cast<uint32_t>(ek >> 32)].boundary = true;
					pVerts[static_cast<uint32_t>(ek & 0xFFFFFFFFu)].boundary = true;
				}
			}

			struct CollapseCandidate
			{
				float cost = 0.0f;
				uint32_t src = 0;
				uint32_t dst = 0;
				uint32_t verSrc = 0;
				uint32_t verDst = 0;
				bool operator>(const CollapseCandidate& o) const { return cost > o.cost; }
			};
			std::priority_queue<CollapseCandidate, std::vector<CollapseCandidate>, std::greater<CollapseCandidate>> pq;

			auto evalEdge = [&](uint32_t u, uint32_t v, CollapseCandidate& out) -> bool {
				if (u == v || !pVerts[u].alive || !pVerts[v].alive)
					return false;
				if (pVerts[u].pinned && pVerts[v].pinned)
					return false;
				uint32_t src = u, dst = v;
				if (pVerts[u].pinned) {
					src = v; dst = u;
				} else if (pVerts[v].pinned) {
					src = u; dst = v;
				} else if (pVerts[u].boundary && !pVerts[v].boundary) {
					src = v; dst = u;
				} else if (!pVerts[u].boundary && pVerts[v].boundary) {
					src = u; dst = v;
				} else if (pVerts[u].tris.size() > pVerts[v].tris.size()) {
					src = v; dst = u;
				}
				const float lenSq = LenSq3(Sub3(pVerts[src].pos, pVerts[dst].pos));
				const float bndPen = (pVerts[src].boundary || pVerts[dst].boundary) ? 4.0f : 1.0f;
				const float normPen = 1.0f + 4.0f * (1.0f - std::max(0.0f, Dot3(pVerts[src].norm, pVerts[dst].norm)));
				const float seamPen = (pVerts[src].pinned || pVerts[dst].pinned) ? 2.5f : 1.0f;
				out = { lenSq * bndPen * normPen * seamPen, src, dst, pVerts[src].version, pVerts[dst].version };
				return true;
			};

			for (const auto& [ek, cnt] : edgeTriCnt) {
				CollapseCandidate c{};
				if (evalEdge(static_cast<uint32_t>(ek >> 32), static_cast<uint32_t>(ek & 0xFFFFFFFFu), c))
					pq.push(c);
			}

			const uint32_t targetVerts = std::clamp(a_config.proxyTargetParticles, 256u, 896u);
			uint32_t aliveVerts = originalSimCount;
			while (aliveVerts > targetVerts && !pq.empty()) {
				const auto cand = pq.top();
				pq.pop();
				auto& vSrc = pVerts[cand.src];
				auto& vDst = pVerts[cand.dst];
				if (!vSrc.alive || !vDst.alive || vSrc.pinned)
					continue;
				if (vSrc.version != cand.verSrc || vDst.version != cand.verDst)
					continue;

				const bool moveDst = (!vDst.pinned && !vDst.boundary && !vSrc.boundary);
				const float3 newPos = moveDst ? Scale3(Add3(vSrc.pos, vDst.pos), 0.5f) : vDst.pos;

				// Check shared tris, valence cap, and normal flip guard
				uint32_t sharedTris = 0;
				bool reject = false;
				if (vSrc.tris.size() + vDst.tris.size() > 20)
					continue;
				for (uint32_t tid : vSrc.tris) {
					const auto& tr = pTris[tid];
					if (!tr.alive)
						continue;
					const bool hasDst = (tr.v[0] == cand.dst || tr.v[1] == cand.dst || tr.v[2] == cand.dst);
					if (hasDst) {
						++sharedTris;
						continue;
					}
					uint32_t nv[3] = { tr.v[0], tr.v[1], tr.v[2] };
					for (int k = 0; k < 3; ++k)
						if (nv[k] == cand.src) nv[k] = cand.dst;
					const float3 q0 = (nv[0] == cand.dst) ? newPos : pVerts[nv[0]].pos;
					const float3 q1 = (nv[1] == cand.dst) ? newPos : pVerts[nv[1]].pos;
					const float3 q2 = (nv[2] == cand.dst) ? newPos : pVerts[nv[2]].pos;
					const float3 cr = Cross3(Sub3(q1, q0), Sub3(q2, q0));
					if (LenSq3(cr) < 1e-8f || Dot3(SafeNormalize(cr, tr.normal), tr.normal) < 0.35f) {
						reject = true;
						break;
					}
				}
				if (reject || sharedTris == 0 || sharedTris > 2)
					continue;
				if (moveDst) {
					for (uint32_t tid : vDst.tris) {
						const auto& tr = pTris[tid];
						if (!tr.alive)
							continue;
						if (tr.v[0] == cand.src || tr.v[1] == cand.src || tr.v[2] == cand.src)
							continue;
						const float3 q0 = (tr.v[0] == cand.dst) ? newPos : pVerts[tr.v[0]].pos;
						const float3 q1 = (tr.v[1] == cand.dst) ? newPos : pVerts[tr.v[1]].pos;
						const float3 q2 = (tr.v[2] == cand.dst) ? newPos : pVerts[tr.v[2]].pos;
						const float3 cr = Cross3(Sub3(q1, q0), Sub3(q2, q0));
						if (LenSq3(cr) < 1e-8f || Dot3(SafeNormalize(cr, tr.normal), tr.normal) < 0.35f) {
							reject = true;
							break;
						}
					}
					if (reject)
						continue;
				}

				// Commit collapse src -> dst
				if (moveDst) {
					vDst.pos = newPos;
					vDst.norm = SafeNormalize(Add3(vDst.norm, vSrc.norm), vDst.norm);
					vDst.backstop = 0.5f * (vDst.backstop + vSrc.backstop);
					vDst.stiff = 0.5f * (vDst.stiff + vSrc.stiff);
					vDst.wind = 0.5f * (vDst.wind + vSrc.wind);
					vDst.freeWt = std::max(vDst.freeWt, vSrc.freeWt);
					vDst.clothWt = std::max(vDst.clothWt, vSrc.clothWt);
					vDst.pinWt = std::max(vDst.pinWt, vSrc.pinWt);
				}
				vDst.boundary = vDst.boundary || vSrc.boundary;
				vSrc.alive = false;
				++vDst.version;
				--aliveVerts;

				for (uint32_t tid : vSrc.tris) {
					auto& tr = pTris[tid];
					if (!tr.alive)
						continue;
					bool hasDst = false;
					for (int k = 0; k < 3; ++k) {
						if (tr.v[k] == cand.src) tr.v[k] = cand.dst;
						if (tr.v[k] == cand.dst) hasDst = true;
					}
					if (tr.v[0] == tr.v[1] || tr.v[1] == tr.v[2] || tr.v[2] == tr.v[0]) {
						tr.alive = false;
					} else if (hasDst) {
						tr.normal = SafeNormalize(Cross3(Sub3(pVerts[tr.v[1]].pos, pVerts[tr.v[0]].pos), Sub3(pVerts[tr.v[2]].pos, pVerts[tr.v[0]].pos)), tr.normal);
						vDst.tris.push_back(tid);
					}
				}
				std::vector<uint32_t> aliveDstTris;
				aliveDstTris.reserve(vDst.tris.size());
				for (uint32_t tid : vDst.tris) {
					if (pTris[tid].alive && std::find(aliveDstTris.begin(), aliveDstTris.end(), tid) == aliveDstTris.end()) {
						pTris[tid].normal = SafeNormalize(Cross3(Sub3(pVerts[pTris[tid].v[1]].pos, pVerts[pTris[tid].v[0]].pos), Sub3(pVerts[pTris[tid].v[2]].pos, pVerts[pTris[tid].v[0]].pos)), pTris[tid].normal);
						aliveDstTris.push_back(tid);
					}
				}
				vDst.tris = std::move(aliveDstTris);

				// Refresh adjacent edge costs around dst
				std::vector<uint32_t> nbs;
				for (uint32_t tid : vDst.tris) {
					const auto& tr = pTris[tid];
					for (int k = 0; k < 3; ++k) {
						if (tr.v[k] != cand.dst && std::find(nbs.begin(), nbs.end(), tr.v[k]) == nbs.end())
							nbs.push_back(tr.v[k]);
					}
				}
				for (uint32_t nb : nbs) {
					CollapseCandidate nc{};
					if (evalEdge(cand.dst, nb, nc))
						pq.push(nc);
				}
			}

			// Compact surviving proxy vertices & triangles
			std::vector<uint32_t> oldToNew(originalSimCount, kInvalidSimIndex);
			std::vector<float3> prxPos, prxNorm;
			std::vector<uint8_t> prxFree;
			std::vector<float> prxBack, prxStiff, prxWind, prxFreeWt, prxClothWt, prxPinWt;
			std::vector<float4> prxBoneWts;
			std::vector<std::array<uint32_t, 4>> prxBoneIdx;
			std::vector<SimTriangleGPU> prxTris;

			for (const auto& tr : pTris) {
				if (!tr.alive)
					continue;
				uint32_t nv[3]{};
				for (int k = 0; k < 3; ++k) {
					const uint32_t ov = tr.v[k];
					if (oldToNew[ov] == kInvalidSimIndex) {
						const uint32_t idx = static_cast<uint32_t>(prxPos.size());
						oldToNew[ov] = idx;
						const auto& pv = pVerts[ov];
						prxPos.push_back(pv.pos);
						prxNorm.push_back(pv.norm);
						prxFree.push_back(pv.pinned ? 0u : 1u);
						prxBack.push_back(pv.backstop);
						prxStiff.push_back(pv.stiff);
						prxWind.push_back(pv.wind);
						prxFreeWt.push_back(pv.freeWt);
						prxClothWt.push_back(pv.clothWt);
						prxPinWt.push_back(pv.pinWt);
						prxBoneWts.push_back(pv.boneWeights);
						prxBoneIdx.push_back(pv.boneIdx);
					}
					nv[k] = oldToNew[ov];
				}
				if (nv[0] != nv[1] && nv[1] != nv[2] && nv[2] != nv[0])
					prxTris.push_back({ nv[0], nv[1], nv[2], 0u });
			}

			const uint32_t prxCount = static_cast<uint32_t>(prxPos.size());
			if (prxCount >= 16 && prxCount < originalSimCount && prxCount <= 1024u && !prxTris.empty()) {
				std::vector<std::vector<uint32_t>> prxAdj(prxCount);
				for (const auto& tr : prxTris) {
					prxAdj[tr.V0].push_back(tr.V1); prxAdj[tr.V0].push_back(tr.V2);
					prxAdj[tr.V1].push_back(tr.V0); prxAdj[tr.V1].push_back(tr.V2);
					prxAdj[tr.V2].push_back(tr.V0); prxAdj[tr.V2].push_back(tr.V1);
				}
				for (auto& adj : prxAdj) {
					std::sort(adj.begin(), adj.end());
					adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
				}
				if (computeTethersAndParticles(prxCount, prxPos, prxNorm, prxFree, prxBack, prxStiff, prxWind, prxFreeWt, prxClothWt, prxPinWt, prxBoneWts, prxBoneIdx, prxAdj)) {
					useProxyMesh = true;
					activeSimCount = prxCount;
					clothTriangles = std::move(prxTris);
				}
			}
		}

		// Standard 1:1 direct simulation path (when below threshold or proxy disabled/fallback)
		if (!useProxyMesh) {
			activeSimCount = originalSimCount;
			std::vector<float3> dirPos(activeSimCount), dirNorm(activeSimCount);
			std::vector<uint8_t> dirFree(activeSimCount, 0);
			std::vector<float> dirBack(activeSimCount, 1.0f), dirStiff(activeSimCount, 0.5f), dirWind(activeSimCount, 1.0f);
			std::vector<float> dirFreeWt(activeSimCount, 1.0f), dirClothWt(activeSimCount, 0.0f), dirPinWt(activeSimCount, 0.0f);
			std::vector<float4> dirBoneWts(activeSimCount);
			std::vector<std::array<uint32_t, 4>> dirBoneIdx(activeSimCount);
			std::vector<std::vector<uint32_t>> dirAdj(activeSimCount);

			for (uint32_t a = 0; a < activeSimCount; ++a) {
				const uint32_t w = activeToWelded[a];
				const auto& wa = weldedVerts[w];
				const auto& rep = renderVerts[wa.repRenderVert];
				const float invCnt = wa.count > 0 ? (1.0f / static_cast<float>(wa.count)) : 1.0f;
				dirPos[a] = wa.pos;
				dirNorm[a] = SafeNormalize(wa.normalSum, { rep.NormalBind.x, rep.NormalBind.y, rep.NormalBind.z });
				dirFree[a] = isFreeWelded[w];
				dirBack[a] = useMask ? (wa.backstopSum * invCnt) : 1.0f;
				dirStiff[a] = useMask ? (wa.stiffnessSum * invCnt) : 0.5f;
				dirWind[a] = useMask ? (wa.windSum * invCnt) : 1.0f;
				dirFreeWt[a] = wa.maxFreeWeight;
				dirClothWt[a] = wa.maxClothBoneWeight;
				dirPinWt[a] = wa.maxPinBoneWeight;
				dirBoneWts[a] = rep.BoneWeights;
				for (int k = 0; k < 4; ++k)
					dirBoneIdx[a][k] = rep.BoneIndices[k];
				for (uint32_t wv : weldedAdj[w]) {
					const uint32_t v = weldedToActive[wv];
					if (v != kInvalidSimIndex)
						dirAdj[a].push_back(v);
				}
			}
			if (!computeTethersAndParticles(activeSimCount, dirPos, dirNorm, dirFree, dirBack, dirStiff, dirWind, dirFreeWt, dirClothWt, dirPinWt, dirBoneWts, dirBoneIdx, dirAdj))
				return nullptr;

			clothTriangles.clear();
			for (uint32_t t = 0; t < totalTriCount; ++t) {
				const uint32_t r0 = renderTriangles[t * 3 + 0];
				const uint32_t r1 = renderTriangles[t * 3 + 1];
				const uint32_t r2 = renderTriangles[t * 3 + 2];
				const uint32_t a0 = weldedToActive[renderToWelded[r0]];
				const uint32_t a1 = weldedToActive[renderToWelded[r1]];
				const uint32_t a2 = weldedToActive[renderToWelded[r2]];
				if (a0 == kInvalidSimIndex || a1 == kInvalidSimIndex || a2 == kInvalidSimIndex)
					continue;
				if (a0 == a1 || a1 == a2 || a2 == a0)
					continue;
				const uint32_t clothTriIdx = static_cast<uint32_t>(clothTriangles.size());
				clothTriangles.push_back({ a0, a1, a2, 0u });
				renderVertIncidentTris[r0].push_back(clothTriIdx);
				renderVertIncidentTris[r1].push_back(clothTriIdx);
				renderVertIncidentTris[r2].push_back(clothTriIdx);
			}
		}

		// 7. Build structural stretch edges and dihedral cross-edge bends on active sim mesh (direct or proxy)
		struct EdgeInfo
		{
			uint32_t oppV0 = kInvalidSimIndex;
			uint32_t oppV1 = kInvalidSimIndex;
			uint32_t triCount = 0;
		};
		std::unordered_map<uint64_t, EdgeInfo> edgeMap;
		for (const auto& tr : clothTriangles) {
			auto registerEdge = [&](uint32_t e0, uint32_t e1, uint32_t opp) {
				auto& info = edgeMap[MakeEdgeKey(e0, e1)];
				if (info.triCount == 0)
					info.oppV0 = opp;
				else if (info.triCount == 1 && opp != info.oppV0)
					info.oppV1 = opp;
				++info.triCount;
			};
			registerEdge(tr.V0, tr.V1, tr.V2);
			registerEdge(tr.V1, tr.V2, tr.V0);
			registerEdge(tr.V2, tr.V0, tr.V1);
		}

		std::vector<EdgeConstraintGPU> rawStretch;
		std::vector<EdgeConstraintGPU> rawBend;
		std::vector<std::pair<uint32_t, uint32_t>> debugEdges;
		debugEdges.reserve(edgeMap.size());
		std::unordered_map<uint64_t, bool> bendDedup;

		for (const auto& [key, info] : edgeMap) {
			const uint32_t v0 = static_cast<uint32_t>(key >> 32);
			const uint32_t v1 = static_cast<uint32_t>(key & 0xFFFFFFFFu);
			debugEdges.emplace_back(v0, v1);

			const bool free0 = simParticles[v0].PosBind.w > 0.0f;
			const bool free1 = simParticles[v1].PosBind.w > 0.0f;
			if (free0 || free1) {
				const float3 p0{ simParticles[v0].PosBind.x, simParticles[v0].PosBind.y, simParticles[v0].PosBind.z };
				const float3 p1{ simParticles[v1].PosBind.x, simParticles[v1].PosBind.y, simParticles[v1].PosBind.z };
				const float restLen = Dist3(p0, p1);
				if (restLen > 1e-4f) {
					const float cScale = 0.5f * (particleComplianceScale[v0] + particleComplianceScale[v1]);
					rawStretch.push_back({ v0, v1, restLen, cScale });
				}
			}

			if (info.oppV0 != kInvalidSimIndex && info.oppV1 != kInvalidSimIndex) {
				const uint32_t b0 = info.oppV0;
				const uint32_t b1 = info.oppV1;
				if ((simParticles[b0].PosBind.w > 0.0f || simParticles[b1].PosBind.w > 0.0f) && b0 != b1) {
					const uint64_t bkey = MakeEdgeKey(b0, b1);
					if (!edgeMap.contains(bkey) && bendDedup.try_emplace(bkey, true).second) {
						const float3 p0{ simParticles[b0].PosBind.x, simParticles[b0].PosBind.y, simParticles[b0].PosBind.z };
						const float3 p1{ simParticles[b1].PosBind.x, simParticles[b1].PosBind.y, simParticles[b1].PosBind.z };
						const float restLen = Dist3(p0, p1);
						if (restLen > 1e-4f) {
							const float cScale = 0.5f * (particleComplianceScale[b0] + particleComplianceScale[b1]);
							rawBend.push_back({ b0, b1, restLen, cScale });
						}
					}
				}
			}
		}

		// 8. Cross-thickness constraints for double-sided closed capes (keeps front & back walls coupled without z-fighting)
		uint32_t thicknessLinks = 0;
		if (a_config.doubleShellCoupling) {
			for (uint32_t i = 0; i < activeSimCount; ++i) {
				if (simParticles[i].PosBind.w <= 0.0f)
					continue;
				const float3 pi{ simParticles[i].PosBind.x, simParticles[i].PosBind.y, simParticles[i].PosBind.z };
				const float3 ni{ simParticles[i].NormalBind.x, simParticles[i].NormalBind.y, simParticles[i].NormalBind.z };

				uint32_t bestPartner = kInvalidSimIndex;
				float bestDist = kDoubleShellMaxThickness;
				for (uint32_t j = i + 1; j < activeSimCount; ++j) {
					if (simParticles[j].PosBind.w <= 0.0f)
						continue;
					if (edgeMap.contains(MakeEdgeKey(i, j)))
						continue;
					const float3 pj{ simParticles[j].PosBind.x, simParticles[j].PosBind.y, simParticles[j].PosBind.z };
					const float d = Dist3(pi, pj);
					if (d >= bestDist || d < 1e-3f)
						continue;
					const float3 nj{ simParticles[j].NormalBind.x, simParticles[j].NormalBind.y, simParticles[j].NormalBind.z };
					const float ndot = ni.x * nj.x + ni.y * nj.y + ni.z * nj.z;
					if (ndot < kDoubleShellNormalDotMax) {
						bestDist = d;
						bestPartner = j;
					}
				}
				if (bestPartner != kInvalidSimIndex) {
					rawStretch.push_back({ i, bestPartner, bestDist, kDoubleShellComplianceScale });
					++thicknessLinks;
				}
			}
		}

		// 9. Populate render-to-sim links (proxy surface deformer or direct 1:1), compact active-render list & CSR adjacency
		std::vector<uint32_t> flatAdjTris;
		std::vector<uint32_t> activeRenderIndices;
		activeRenderIndices.reserve(renderVertexCount / 2u + 16u);
		if (useProxyMesh) {
			// Build spatial hash grid over proxy triangle AABBs for O(1) surface-deformer binding
			constexpr float kCellSize = 6.0f;
			constexpr float kCellPad = 3.0f;
			std::vector<float3> triNormals(clothTriangles.size());
			std::unordered_map<WeldKey, std::vector<uint32_t>, WeldKeyHash> triGrid;
			for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti) {
				const auto& tr = clothTriangles[ti];
				const float3 r0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
				const float3 r1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
				const float3 r2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
				triNormals[ti] = SafeNormalize(Cross3(Sub3(r1, r0), Sub3(r2, r0)), { 0.0f, -1.0f, 0.0f });

				const int32_t minX = static_cast<int32_t>(std::floor((std::min({ r0.x, r1.x, r2.x }) - kCellPad) / kCellSize));
				const int32_t maxX = static_cast<int32_t>(std::floor((std::max({ r0.x, r1.x, r2.x }) + kCellPad) / kCellSize));
				const int32_t minY = static_cast<int32_t>(std::floor((std::min({ r0.y, r1.y, r2.y }) - kCellPad) / kCellSize));
				const int32_t maxY = static_cast<int32_t>(std::floor((std::max({ r0.y, r1.y, r2.y }) + kCellPad) / kCellSize));
				const int32_t minZ = static_cast<int32_t>(std::floor((std::min({ r0.z, r1.z, r2.z }) - kCellPad) / kCellSize));
				const int32_t maxZ = static_cast<int32_t>(std::floor((std::max({ r0.z, r1.z, r2.z }) + kCellPad) / kCellSize));
				for (int32_t gx = minX; gx <= maxX; ++gx)
					for (int32_t gy = minY; gy <= maxY; ++gy)
						for (int32_t gz = minZ; gz <= maxZ; ++gz)
							triGrid[{ gx, gy, gz }].push_back(ti);
			}

			for (uint32_t vi = 0; vi < renderVertexCount; ++vi) {
				auto& rv = renderVerts[vi];
				const uint32_t w = renderToWelded[vi];
				if (isFreeWelded[w] == 0) {
					rv.ActiveSimIdx = kInvalidSimIndex;
					rv.PosBind.w = 0.0f;
					rv.ProxyBary = { 0.0f, 0.0f, 0.0f, 0.0f };
					rv.TriListOffset = 0;
					rv.TriListCount = 0;
					continue;
				}

				const float3 pBind{ rv.PosBind.x, rv.PosBind.y, rv.PosBind.z };
				const float3 nBind{ rv.NormalBind.x, rv.NormalBind.y, rv.NormalBind.z };

				uint32_t bestTri = kInvalidSimIndex;
				float bestScore = FLT_MAX;
				float bestU = 0.0f, bestV = 0.0f;

				auto testTri = [&](uint32_t ti) {
					const auto& tr = clothTriangles[ti];
					const float3 r0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
					const float3 r1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
					const float3 r2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
					float u = 0.0f, v = 0.0f;
					float3 cp{};
					const float d2 = ClosestPointOnTriangle(pBind, r0, r1, r2, u, v, cp);
					const float ndot = Dot3(triNormals[ti], nBind);
					const float score = d2 + (ndot < 0.1f ? 25.0f : 0.0f);
					if (score < bestScore) {
						bestScore = score;
						bestTri = ti;
						bestU = u;
						bestV = v;
					}
				};

				const WeldKey ck{
					static_cast<int32_t>(std::floor(pBind.x / kCellSize)),
					static_cast<int32_t>(std::floor(pBind.y / kCellSize)),
					static_cast<int32_t>(std::floor(pBind.z / kCellSize))
				};
				if (auto git = triGrid.find(ck); git != triGrid.end()) {
					for (uint32_t ti : git->second)
						testTri(ti);
				}
				if (bestTri == kInvalidSimIndex || bestScore > 25.0f) {
					for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti)
						testTri(ti);
				}

				if (bestTri != kInvalidSimIndex) {
					const auto& tr = clothTriangles[bestTri];
					const float3 r0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
					const float3 r1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
					const float3 r2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
					const float3 rN = triNormals[bestTri];
					const float w0 = 1.0f - bestU - bestV;
					const float3 basePt = Add3(Add3(Scale3(r0, w0), Scale3(r1, bestU)), Scale3(r2, bestV));
					const float h = std::clamp(Dot3(Sub3(pBind, basePt), rN), -6.0f, 6.0f);

					rv.ActiveSimIdx = bestTri;
					rv.PosBind.w = 1.0f;
					rv.ProxyBary = { std::clamp(bestU, -0.25f, 1.25f), std::clamp(bestV, -0.25f, 1.25f), h, 1.0f };
					rv.TriListOffset = 0;
					rv.TriListCount = 0;
					activeRenderIndices.push_back(vi);
				} else {
					rv.ActiveSimIdx = kInvalidSimIndex;
					rv.PosBind.w = 0.0f;
					rv.ProxyBary = { 0.0f, 0.0f, 0.0f, 0.0f };
				}
			}
			logger::info("[ClothSimulation] Proxy mesh cooked for '{}': {} -> {} sim particles ({} proxy tris, {} active render verts)",
				a_geometry->name.c_str(), originalSimCount, activeSimCount, clothTriangles.size(), activeRenderIndices.size());
		} else {
			for (uint32_t vi = 0; vi < renderVertexCount; ++vi) {
				const uint32_t aIdx = weldedToActive[renderToWelded[vi]];
				auto& rv = renderVerts[vi];
				rv.ActiveSimIdx = aIdx;
				rv.ProxyBary = { 0.0f, 0.0f, 0.0f, 0.0f };
				if (aIdx != kInvalidSimIndex && simParticles[aIdx].PosBind.w > 0.0f) {
					rv.PosBind.w = 1.0f;
					rv.TriListOffset = static_cast<uint32_t>(flatAdjTris.size());
					rv.TriListCount = static_cast<uint32_t>(renderVertIncidentTris[vi].size());
					flatAdjTris.insert(flatAdjTris.end(), renderVertIncidentTris[vi].begin(), renderVertIncidentTris[vi].end());
					activeRenderIndices.push_back(vi);
				} else {
					rv.PosBind.w = 0.0f;
					rv.TriListOffset = 0;
					rv.TriListCount = 0;
				}
			}
		}
		if (flatAdjTris.empty())
			flatAdjTris.push_back(0u);
		if (clothTriangles.empty())
			clothTriangles.push_back({ 0u, 0u, 0u, 0u });

		// 10. Graph-color stretch+thickness and bend constraints into lock-free parallel batches
		auto cooked = std::make_shared<CookedTopology>();
		cooked->renderVertexCount = renderVertexCount;
		cooked->activeRenderVertexCount = static_cast<uint32_t>(activeRenderIndices.size());
		cooked->weldedVertexCount = weldedCount;
		cooked->activeSimCount = activeSimCount;
		cooked->freeSimCount = freeSimCount;
		cooked->triangleCount = totalTriCount;
		cooked->clothTriangleCount = static_cast<uint32_t>(clothTriangles.size());
		cooked->boneCount = boneCount;
		cooked->usedDynamicMorphData = usedDynamicMorph;
		cooked->usedUvMask = useMask;
		cooked->usedProxyMesh = useProxyMesh;
		cooked->originalSimCount = originalSimCount;
		cooked->thicknessConstraintCount = thicknessLinks;
		cooked->debugEdges = std::move(debugEdges);
		cooked->debugTethers = std::move(debugTethers);
		cooked->debugGeoDistNorm = std::move(debugGeoDistNorm);
		cooked->debugIsFree = std::move(debugIsFree);

		auto coloredStretch = ColorConstraints(rawStretch, activeSimCount, cooked->stretchBatches);
		auto coloredBend = ColorConstraints(rawBend, activeSimCount, cooked->bendBatches);
		cooked->stretchConstraintCount = static_cast<uint32_t>(coloredStretch.size());
		cooked->bendConstraintCount = static_cast<uint32_t>(coloredBend.size());

		// Upload immutable GPU buffers
		cooked->simRestBuffer = CreateImmutableStructuredBuffer(simParticles, "ClothSimulation::SimRestParticles");
		cooked->renderRestBuffer = CreateImmutableStructuredBuffer(renderVerts, "ClothSimulation::RenderRestVertices");
		cooked->activeRenderIndexBuffer = CreateImmutableStructuredBuffer(activeRenderIndices, "ClothSimulation::ActiveRenderIndices");
		cooked->stretchConstraintBuffer = CreateImmutableStructuredBuffer(coloredStretch, "ClothSimulation::StretchConstraints");
		cooked->stretchBatchBuffer = CreateImmutableStructuredBuffer(cooked->stretchBatches, "ClothSimulation::StretchBatches");
		cooked->bendConstraintBuffer = CreateImmutableStructuredBuffer(coloredBend, "ClothSimulation::BendConstraints");
		cooked->bendBatchBuffer = CreateImmutableStructuredBuffer(cooked->bendBatches, "ClothSimulation::BendBatches");
		cooked->clothTriangleBuffer = CreateImmutableStructuredBuffer(clothTriangles, "ClothSimulation::ClothTriangles");
		cooked->renderAdjTriBuffer = CreateImmutableStructuredBuffer(flatAdjTris, "ClothSimulation::RenderAdjTris");

		logger::info("[ClothSimulation] Cooked '{}' [rule='{}', mat='{}', morph={}, mask={}]: {} render verts ({} active finalize) -> {} active sim ({} free, {} pinned), {} stretch ({} thickness, {} colors), {} bend ({} colors), {} cloth tris",
			a_geometry->name.c_str(), a_config.ruleName, a_config.material.name, usedDynamicMorph, useMask,
			renderVertexCount, cooked->activeRenderVertexCount, activeSimCount, freeSimCount, activeSimCount - freeSimCount,
			cooked->stretchConstraintCount, thicknessLinks, cooked->stretchBatches.size(),
			cooked->bendConstraintCount, cooked->bendBatches.size(), cooked->clothTriangleCount);

		return cooked;
	}
}
