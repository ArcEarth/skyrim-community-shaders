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
		return BuildTopologyFromGeometries({ a_geometry }, a_context, a_config);
	}

	std::shared_ptr<CookedTopology> BuildTopologyFromGeometries(
		const std::vector<RE::BSGeometry*>& a_geometries,
		ID3D11DeviceContext* a_context,
		const ResolvedClothConfig& a_config)
	{
		if (a_geometries.empty() || !a_geometries.front())
			return nullptr;

		// 1 & 2. Decode all shapes, deduplicate merged bone palette, weld coincident bind-pose positions, and extract triangles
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
			float selfColSum = 0.0f;
			uint32_t repRenderVert = 0;
			uint32_t count = 0;
			uint32_t firstShape = 0;
			bool multiShape = false;
		};
		struct MergedBoneKey
		{
			const RE::NiAVObject* ptr = nullptr;
			int32_t tx = 0;
			int32_t ty = 0;
			int32_t tz = 0;
			bool operator==(const MergedBoneKey&) const = default;
		};
		struct MergedBoneKeyHash
		{
			size_t operator()(const MergedBoneKey& k) const noexcept
			{
				uint64_t h = std::hash<const void*>{}(k.ptr);
				h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.tx)) * 73856093ull;
				h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.ty)) * 19349663ull;
				h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.tz)) * 83492791ull;
				return static_cast<size_t>(h ^ (h >> 33));
			}
		};

		std::vector<RenderRestVertexGPU> renderVerts;
		std::vector<uint32_t> renderToWelded;
		std::vector<uint32_t> renderTriangles;
		std::vector<WeldedAccum> weldedVerts;
		std::unordered_map<WeldKey, uint32_t, WeldKeyHash> weldMap;
		std::vector<MergedBoneRef> mergedBones;
		std::unordered_map<MergedBoneKey, uint32_t, MergedBoneKeyHash> mergedBoneMap;
		std::vector<bool> mergedIsClothBone;
		std::vector<bool> mergedIsPinBone;
		std::vector<ShapeRenderSlice> shapeSlices;
		shapeSlices.reserve(a_geometries.size());

		bool usedDynamicMorph = false;
		bool useMask = false;
		bool anyClothBone = false;
		bool anyPinBone = false;
		const auto* uvMask = (a_config.maskTexture && a_config.maskTexture->IsValid()) ? a_config.maskTexture.get() : nullptr;

		for (uint32_t shapeIdx = 0; shapeIdx < a_geometries.size(); ++shapeIdx) {
			RE::BSGeometry* a_geometry = a_geometries[shapeIdx];
			if (!a_geometry)
				continue;

			auto* skinInstance = a_geometry->GetGeometryRuntimeData().skinInstance.get();
			if (!skinInstance || !skinInstance->skinData || !skinInstance->skinPartition || !skinInstance->bones)
				return nullptr;

			auto* skinData = skinInstance->skinData.get();
			auto* skinPartition = skinInstance->skinPartition.get();
			const uint32_t localBoneCount = skinData->GetBoneCount();
			if (localBoneCount == 0 || skinPartition->numPartitions == 0)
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
			const uint32_t shapeVertCount = vbDesc.ByteWidth / stride;
			if (shapeVertCount == 0)
				return nullptr;

			const uint8_t* rawVertices = triShape->rawVertexData;
			std::vector<uint8_t> stagingVertices;
			if (!rawVertices) {
				if (!ReadD3D11BufferStaging(a_context, d3dVertexBuffer, stagingVertices) ||
					stagingVertices.size() < static_cast<size_t>(shapeVertCount) * stride) {
					logger::warn("[ClothSimulation] Failed to read vertex buffer for '{}'", a_geometry->name.c_str());
					return nullptr;
				}
				rawVertices = stagingVertices.data();
			}

			// Capture live BodySlide / RaceMenu morphed positions if this is a BSDynamicTriShape
			std::vector<float4> dynamicMorphPos;
			bool shapeUsedMorph = false;
			if (auto* dynShape = a_geometry->AsDynamicTriShape()) {
				auto& dynData = dynShape->GetDynamicTrishapeRuntimeData();
				RE::BSSpinLockGuard locker(dynData.lock);
				if (dynData.dynamicData && dynData.dataSize >= shapeVertCount * sizeof(float4)) {
					dynamicMorphPos.resize(shapeVertCount);
					std::memcpy(dynamicMorphPos.data(), dynData.dynamicData, static_cast<size_t>(shapeVertCount) * sizeof(float4));
					shapeUsedMorph = true;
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

			const bool shapeUseMask = uvMask != nullptr && hasUV && uvOffset + 4 <= stride;
			const bool shapeUseSelfColMask = a_config.selfCollisionMaskTexture != nullptr && a_config.selfCollisionMaskTexture->IsValid() && hasUV && uvOffset + 4 <= stride;
			useMask = useMask || shapeUseMask;

			// Map local bone slots into the deduplicated merged bone palette
			std::vector<uint32_t> localToMerged(localBoneCount, 0u);
			for (uint32_t b = 0; b < localBoneCount; ++b) {
				const RE::NiAVObject* bonePtr = skinInstance->bones[b];
				const RE::NiTransform& s2b = skinData->GetBoneDataSkinToBone(b);
				const MergedBoneKey bk{
					bonePtr,
					static_cast<int32_t>(std::lround(s2b.translate.x * 100.0f)),
					static_cast<int32_t>(std::lround(s2b.translate.y * 100.0f)),
					static_cast<int32_t>(std::lround(s2b.translate.z * 100.0f))
				};
				auto [it, inserted] = mergedBoneMap.try_emplace(bk, static_cast<uint32_t>(mergedBones.size()));
				if (inserted) {
					mergedBones.push_back({ static_cast<uint16_t>(shapeIdx), static_cast<uint16_t>(b) });
					bool isCloth = false;
					bool isPin = false;
					if (bonePtr && !bonePtr->name.empty()) {
						const std::string_view cleanName = StripSmpAutoRenamePrefix(bonePtr->name.c_str());
						if (a_config.pinMode == PinMode::SmpXml) {
							if (SmpImporter::MatchesAnyExactBone(cleanName, a_config.smpDynamicBones)) {
								isCloth = true;
								anyClothBone = true;
							}
						} else if (IsClothPhysicsBoneName(cleanName, a_config.extraClothBones)) {
							isCloth = true;
							anyClothBone = true;
						}
						for (const auto& pat : a_config.pinBones) {
							if (!pat.empty() && ContainsCaseInsensitive(cleanName, pat)) {
								isPin = true;
								anyPinBone = true;
								break;
							}
						}
					}
					mergedIsClothBone.push_back(isCloth);
					mergedIsPinBone.push_back(isPin);
				}
				localToMerged[b] = it->second;
			}

			// Detect whether rawVertexData stores partition-local bone indices (>80-bone split meshes)
			const bool usePartitionBoneRemap = (localBoneCount > 80);
			std::vector<uint32_t> vertexPartition(shapeVertCount, 0u);
			if (usePartitionBoneRemap && skinPartition->numPartitions > 1 && skinPartition->partitions.data()) {
				for (uint32_t pi = 0; pi < skinPartition->numPartitions; ++pi) {
					const auto& part = skinPartition->partitions[pi];
					if (part.vertexMap) {
						for (uint16_t vi = 0; vi < part.vertices; ++vi) {
							const uint16_t globalV = part.vertexMap[vi];
							if (globalV < shapeVertCount)
								vertexPartition[globalV] = pi;
						}
					}
				}
			}

			const uint32_t vertOffset = static_cast<uint32_t>(renderVerts.size());
			shapeSlices.push_back({ vertOffset, shapeVertCount });
			renderVerts.resize(static_cast<size_t>(vertOffset) + shapeVertCount);
			renderToWelded.resize(static_cast<size_t>(vertOffset) + shapeVertCount, 0u);
			weldMap.reserve(renderVerts.size());

			for (uint32_t vi = 0; vi < shapeVertCount; ++vi) {
				const uint32_t gvi = vertOffset + vi;
				const uint8_t* vptr = rawVertices + static_cast<size_t>(vi) * stride;

				float pos[4]{};
				if (halfPositions) {
					const auto* h = reinterpret_cast<const uint16_t*>(vptr);
					for (int c = 0; c < 4; ++c)
						pos[c] = DirectX::PackedVector::XMConvertHalfToFloat(h[c]);
				} else {
					std::memcpy(pos, vptr, sizeof(pos));
				}

				if (shapeUsedMorph) {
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
					idx = std::min(idx, localBoneCount - 1u);
					indices[k] = localToMerged[idx];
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
						if (mergedIsClothBone[indices[k]])
							boneClothWeight += weights[k];
						if (mergedIsPinBone[indices[k]])
							bonePinWeight += weights[k];
					}
				}
				boneClothWeight = std::clamp(boneClothWeight, 0.0f, 1.0f);
				bonePinWeight = std::clamp(bonePinWeight, 0.0f, 1.0f);

				float4 maskSample{ 1.0f, 1.0f, 0.5f, 1.0f };
				if (shapeUseMask)
					maskSample = uvMask->Sample(uv.x, uv.y);
				const float selfColSample = shapeUseSelfColMask ? std::clamp(a_config.selfCollisionMaskTexture->Sample(uv.x, uv.y).x, 0.0f, 1.0f) : 1.0f;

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
					freeWeight = shapeUseMask ? (unpinned * maskSample.x) : unpinned;
					break;
				}
				case PinMode::AutoBones:
				default:
					freeWeight = shapeUseMask ? (boneClothWeight * maskSample.x) : boneClothWeight;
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
				renderVerts[gvi] = rv;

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
					w.selfColSum = selfColSample;
					w.repRenderVert = gvi;
					w.count = 1;
					w.firstShape = shapeIdx;
					w.multiShape = false;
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
					w.selfColSum += selfColSample;
					if (w.firstShape != shapeIdx)
						w.multiShape = true;
					++w.count;
				}
				renderToWelded[gvi] = it->second;
			}

			// Extract triangles from all skin partitions for this shape
			if (skinPartition->partitions.data()) {
				uint32_t sharedIbTriOffset = 0;
				const uint16_t* firstRawIB = (skinPartition->numPartitions > 0 && skinPartition->partitions[0].buffData) ?
				                                 skinPartition->partitions[0].buffData->rawIndexData :
				                                 nullptr;
				const void* firstGpuIB = (skinPartition->numPartitions > 0 && skinPartition->partitions[0].buffData) ?
				                             skinPartition->partitions[0].buffData->indexBuffer :
				                             nullptr;

				auto appendTriList = [&](const uint16_t* a_indices, uint32_t a_triCount, const uint16_t* a_vertexMap, uint32_t a_partVertCount) {
					if (!a_indices || a_triCount == 0)
						return;
					const size_t base = renderTriangles.size();
					renderTriangles.reserve(base + static_cast<size_t>(a_triCount) * 3u);
					for (uint32_t t = 0; t < a_triCount; ++t) {
						uint32_t i0 = a_indices[t * 3 + 0];
						uint32_t i1 = a_indices[t * 3 + 1];
						uint32_t i2 = a_indices[t * 3 + 2];
						if (a_vertexMap) {
							if (i0 >= a_partVertCount || i1 >= a_partVertCount || i2 >= a_partVertCount)
								continue;
							i0 = a_vertexMap[i0];
							i1 = a_vertexMap[i1];
							i2 = a_vertexMap[i2];
						}
						if (i0 >= shapeVertCount || i1 >= shapeVertCount || i2 >= shapeVertCount)
							continue;
						renderTriangles.push_back(vertOffset + i0);
						renderTriangles.push_back(vertOffset + i1);
						renderTriangles.push_back(vertOffset + i2);
					}
				};

				for (uint32_t pi = 0; pi < skinPartition->numPartitions; ++pi) {
					const auto& part = skinPartition->partitions[pi];
					if (part.triangles == 0)
						continue;
					if (part.buffData && part.buffData->rawIndexData) {
						const uint16_t* rawIB = part.buffData->rawIndexData;
						const uint16_t* partIndices = (pi > 0 && rawIB == firstRawIB) ? (rawIB + static_cast<size_t>(sharedIbTriOffset) * 3u) : rawIB;
						appendTriList(partIndices, part.triangles, nullptr, 0u);
					} else if (part.triList) {
						appendTriList(part.triList, part.triangles, part.vertexMap, part.vertices);
					} else if (part.buffData && part.buffData->indexBuffer) {
						std::vector<uint8_t> stagingIdx;
						if (ReadD3D11BufferStaging(a_context, reinterpret_cast<ID3D11Buffer*>(part.buffData->indexBuffer), stagingIdx)) {
							const uint32_t totalStagingIdx = static_cast<uint32_t>(stagingIdx.size() / sizeof(uint16_t));
							const uint32_t startIdx = (pi > 0 && part.buffData->indexBuffer == firstGpuIB) ? (sharedIbTriOffset * 3u) : 0u;
							if (startIdx + part.triangles * 3u <= totalStagingIdx) {
								const auto* gpuPtr = reinterpret_cast<const uint16_t*>(stagingIdx.data()) + startIdx;
								appendTriList(gpuPtr, part.triangles, nullptr, 0u);
							}
						}
					}
					sharedIbTriOffset += part.triangles;
				}
			}
		}

		RE::BSGeometry* a_geometry = a_geometries.front();
		const uint32_t renderVertexCount = static_cast<uint32_t>(renderVerts.size());
		const uint32_t boneCount = static_cast<uint32_t>(mergedBones.size());
		if (renderVertexCount == 0 || boneCount == 0)
			return nullptr;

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

		const uint32_t totalTriCount = static_cast<uint32_t>(renderTriangles.size() / 3);
		if (totalTriCount == 0) {
			logger::warn("[ClothSimulation] No triangles extracted for '{}'", a_geometry->name.c_str());
			return nullptr;
		}

		// 2b. Cross-shape boundary seam welding (stitches split outfit panels like COCO Bride skirtout1..4 + sout1..2)
		uint32_t crossShapeWelds = 0;
		if (a_geometries.size() > 1 && !weldedVerts.empty()) {
			const uint32_t rawWeldedCount = static_cast<uint32_t>(weldedVerts.size());
			std::unordered_map<uint64_t, uint32_t> edgeCnt;
			edgeCnt.reserve(totalTriCount * 2u);
			for (uint32_t t = 0; t < totalTriCount; ++t) {
				const uint32_t w0 = renderToWelded[renderTriangles[t * 3 + 0]];
				const uint32_t w1 = renderToWelded[renderTriangles[t * 3 + 1]];
				const uint32_t w2 = renderToWelded[renderTriangles[t * 3 + 2]];
				if (w0 == w1 || w1 == w2 || w2 == w0)
					continue;
				++edgeCnt[MakeEdgeKey(w0, w1)];
				++edgeCnt[MakeEdgeKey(w1, w2)];
				++edgeCnt[MakeEdgeKey(w2, w0)];
			}
			std::vector<uint8_t> isBoundary(rawWeldedCount, 0u);
			for (const auto& [ek, cnt] : edgeCnt) {
				if (cnt == 1) {
					isBoundary[static_cast<uint32_t>(ek >> 32)] = 1u;
					isBoundary[static_cast<uint32_t>(ek & 0xFFFFFFFFu)] = 1u;
				}
			}

			// Union-Find over boundary vertices from distinct shapes within 0.20u and matching normal orientation
			std::vector<uint32_t> dsu(rawWeldedCount);
			std::iota(dsu.begin(), dsu.end(), 0u);
			auto findRoot = [&](uint32_t x) {
				while (dsu[x] != x) {
					dsu[x] = dsu[dsu[x]];
					x = dsu[x];
				}
				return x;
			};

			constexpr float kSeamCell = 0.5f;
			constexpr float kMaxSeamDistSq = 0.20f * 0.20f;
			std::unordered_map<WeldKey, std::vector<uint32_t>, WeldKeyHash> bGrid;
			for (uint32_t w = 0; w < rawWeldedCount; ++w) {
				if (!isBoundary[w])
					continue;
				const auto& p = weldedVerts[w].pos;
				const WeldKey ck{
					static_cast<int32_t>(std::floor(p.x / kSeamCell)),
					static_cast<int32_t>(std::floor(p.y / kSeamCell)),
					static_cast<int32_t>(std::floor(p.z / kSeamCell))
				};
				const float3 nA = SafeNormalize(weldedVerts[w].normalSum, { 0.0f, -1.0f, 0.0f });
				for (int32_t dx = -1; dx <= 1; ++dx)
					for (int32_t dy = -1; dy <= 1; ++dy)
						for (int32_t dz = -1; dz <= 1; ++dz) {
							auto git = bGrid.find({ ck.x + dx, ck.y + dy, ck.z + dz });
							if (git == bGrid.end())
								continue;
							for (uint32_t other : git->second) {
								if (!weldedVerts[w].multiShape && !weldedVerts[other].multiShape &&
									weldedVerts[w].firstShape == weldedVerts[other].firstShape) {
									continue;
								}
								if (LenSq3(Sub3(p, weldedVerts[other].pos)) > kMaxSeamDistSq)
									continue;
								const float3 nB = SafeNormalize(weldedVerts[other].normalSum, { 0.0f, -1.0f, 0.0f });
								if (Dot3(nA, nB) < 0.35f)
									continue;
								const uint32_t ra = findRoot(w);
								const uint32_t rb = findRoot(other);
								if (ra != rb) {
									const uint32_t dst = std::min(ra, rb);
									const uint32_t src = std::max(ra, rb);
									dsu[src] = dst;
									++crossShapeWelds;
								}
							}
						}
				bGrid[ck].push_back(w);
			}

			if (crossShapeWelds > 0) {
				std::vector<uint32_t> rootToNew(rawWeldedCount, kInvalidSimIndex);
				std::vector<WeldedAccum> mergedWelded;
				mergedWelded.reserve(rawWeldedCount - crossShapeWelds);
				for (uint32_t w = 0; w < rawWeldedCount; ++w) {
					const uint32_t r = findRoot(w);
					if (rootToNew[r] == kInvalidSimIndex) {
						rootToNew[r] = static_cast<uint32_t>(mergedWelded.size());
						mergedWelded.push_back(weldedVerts[w]);
					} else if (w != r || weldedVerts[w].repRenderVert != mergedWelded[rootToNew[r]].repRenderVert) {
						auto& dst = mergedWelded[rootToNew[r]];
						const auto& src = weldedVerts[w];
						dst.normalSum = Add3(dst.normalSum, src.normalSum);
						dst.maxFreeWeight = std::max(dst.maxFreeWeight, src.maxFreeWeight);
						dst.maxClothBoneWeight = std::max(dst.maxClothBoneWeight, src.maxClothBoneWeight);
						dst.maxPinBoneWeight = std::max(dst.maxPinBoneWeight, src.maxPinBoneWeight);
						dst.backstopSum += src.backstopSum;
						dst.stiffnessSum += src.stiffnessSum;
						dst.windSum += src.windSum;
						dst.selfColSum += src.selfColSum;
						dst.count += src.count;
					}
				}
				for (uint32_t vi = 0; vi < renderVertexCount; ++vi)
					renderToWelded[vi] = rootToNew[findRoot(renderToWelded[vi])];
				weldedVerts = std::move(mergedWelded);
			}
		}

		const uint32_t weldedCount = static_cast<uint32_t>(weldedVerts.size());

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

		// 4a. Triangle-based shell segmentation (splits across pinned seams & sharp normal-flip creases)
		std::vector<std::array<uint32_t, 3>> origActiveTris;
		std::vector<float3> origTriNormals;
		std::vector<float> origTriAreas;
		std::vector<std::vector<uint32_t>> renderVertOrigTris(renderVertexCount);
		origActiveTris.reserve(totalTriCount);
		origTriNormals.reserve(totalTriCount);
		origTriAreas.reserve(totalTriCount);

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
			const float3& p0 = weldedVerts[activeToWelded[a0]].pos;
			const float3& p1 = weldedVerts[activeToWelded[a1]].pos;
			const float3& p2 = weldedVerts[activeToWelded[a2]].pos;
			const float3 cr = Cross3(Sub3(p1, p0), Sub3(p2, p0));
			const float area2 = std::sqrt(LenSq3(cr));
			const uint32_t tid = static_cast<uint32_t>(origActiveTris.size());
			origActiveTris.push_back({ a0, a1, a2 });
			origTriNormals.push_back(SafeNormalize(cr, { 0.0f, -1.0f, 0.0f }));
			origTriAreas.push_back(0.5f * area2);
			renderVertOrigTris[r0].push_back(tid);
			renderVertOrigTris[r1].push_back(tid);
			renderVertOrigTris[r2].push_back(tid);
		}

		const uint32_t origActiveTriCount = static_cast<uint32_t>(origActiveTris.size());
		std::unordered_map<uint64_t, std::vector<uint32_t>> origEdgeTris;
		origEdgeTris.reserve(origActiveTriCount * 2u);
		for (uint32_t t = 0; t < origActiveTriCount; ++t) {
			const auto& tr = origActiveTris[t];
			origEdgeTris[MakeEdgeKey(tr[0], tr[1])].push_back(t);
			origEdgeTris[MakeEdgeKey(tr[1], tr[2])].push_back(t);
			origEdgeTris[MakeEdgeKey(tr[2], tr[0])].push_back(t);
		}

		std::vector<uint32_t> origTriShell(origActiveTriCount, kInvalidSimIndex);
		uint32_t numShells = 0;
		{
			std::vector<uint32_t> tq;
			tq.reserve(origActiveTriCount);
			for (uint32_t seed = 0; seed < origActiveTriCount; ++seed) {
				if (origTriShell[seed] != kInvalidSimIndex)
					continue;
				const uint32_t sid = numShells++;
				origTriShell[seed] = sid;
				tq.clear();
				tq.push_back(seed);
				for (size_t qi = 0; qi < tq.size(); ++qi) {
					const uint32_t cur = tq[qi];
					const auto& tr = origActiveTris[cur];
					const float3& curN = origTriNormals[cur];
					const uint32_t edges[3][2] = { { tr[0], tr[1] }, { tr[1], tr[2] }, { tr[2], tr[0] } };
					for (const auto& e : edges) {
						// Do not merge shells across purely pinned seam edges
						if (!isFreeWelded[activeToWelded[e[0]]] && !isFreeWelded[activeToWelded[e[1]]])
							continue;
						auto eit = origEdgeTris.find(MakeEdgeKey(e[0], e[1]));
						if (eit == origEdgeTris.end())
							continue;
						for (uint32_t nb : eit->second) {
							if (origTriShell[nb] != kInvalidSimIndex)
								continue;
							if (Dot3(curN, origTriNormals[nb]) >= -0.15f) {
								origTriShell[nb] = sid;
								tq.push_back(nb);
							}
						}
					}
				}
			}
		}

		// Assign each render vertex to the shell of its best-aligned incident triangle
		std::vector<uint32_t> renderVertShell(renderVertexCount, kInvalidSimIndex);
		for (uint32_t vi = 0; vi < renderVertexCount; ++vi) {
			const auto& inc = renderVertOrigTris[vi];
			if (inc.empty())
				continue;
			const float3 nBind{ renderVerts[vi].NormalBind.x, renderVerts[vi].NormalBind.y, renderVerts[vi].NormalBind.z };
			float bestDot = -FLT_MAX;
			uint32_t bestShell = origTriShell[inc.front()];
			for (uint32_t tid : inc) {
				const float d = Dot3(origTriNormals[tid], nBind);
				if (d > bestDot) {
					bestDot = d;
					bestShell = origTriShell[tid];
				}
			}
			renderVertShell[vi] = bestShell;
		}

		struct ShellStats
		{
			uint32_t triCount = 0;
			float totalArea = 0.0f;
			float zMin = FLT_MAX;
			float zMax = -FLT_MAX;
			float outwardScore = 0.0f;
			std::vector<uint32_t> freeVerts;
			std::vector<float> boneSig;
		};
		std::vector<ShellStats> shells(numShells);
		float meshCx = 0.0f, meshCy = 0.0f;
		{
			double sx = 0.0, sy = 0.0;
			uint32_t cnt = 0;
			for (uint32_t a = 0; a < originalSimCount; ++a) {
				const uint32_t w = activeToWelded[a];
				if (isFreeWelded[w]) {
					sx += weldedVerts[w].pos.x;
					sy += weldedVerts[w].pos.y;
					++cnt;
				}
			}
			if (cnt > 0) {
				meshCx = static_cast<float>(sx / cnt);
				meshCy = static_cast<float>(sy / cnt);
			}
		}

		if (numShells > 1) {
			std::vector<std::vector<uint32_t>> shellFreeSeen(numShells);
			for (uint32_t s = 0; s < numShells; ++s)
				shells[s].boneSig.assign(boneCount, 0.0f);

			for (uint32_t t = 0; t < origActiveTriCount; ++t) {
				const uint32_t sid = origTriShell[t];
				auto& sh = shells[sid];
				const auto& tr = origActiveTris[t];
				const float area = origTriAreas[t];
				sh.triCount++;
				sh.totalArea += area;
				const float3& p0 = weldedVerts[activeToWelded[tr[0]]].pos;
				const float3& p1 = weldedVerts[activeToWelded[tr[1]]].pos;
				const float3& p2 = weldedVerts[activeToWelded[tr[2]]].pos;
				const float3 c = Scale3(Add3(Add3(p0, p1), p2), 1.0f / 3.0f);
				sh.zMin = std::min({ sh.zMin, p0.z, p1.z, p2.z });
				sh.zMax = std::max({ sh.zMax, p0.z, p1.z, p2.z });
				const float3 rad = SafeNormalize({ c.x - meshCx, c.y - meshCy, 0.0f }, { 0.0f, -1.0f, 0.0f });
				sh.outwardScore += Dot3(origTriNormals[t], rad) * area;
				for (int k = 0; k < 3; ++k) {
					const uint32_t a = tr[k];
					if (isFreeWelded[activeToWelded[a]])
						shellFreeSeen[sid].push_back(a);
				}
			}

			for (uint32_t s = 0; s < numShells; ++s) {
				auto& sh = shells[s];
				if (sh.totalArea > 1e-6f)
					sh.outwardScore /= sh.totalArea;
				auto& fv = shellFreeSeen[s];
				std::sort(fv.begin(), fv.end());
				fv.erase(std::unique(fv.begin(), fv.end()), fv.end());
				sh.freeVerts = std::move(fv);
				for (uint32_t a : sh.freeVerts) {
					const auto& rep = renderVerts[weldedVerts[activeToWelded[a]].repRenderVert];
					for (int k = 0; k < 4; ++k) {
						const uint32_t bi = rep.BoneIndices[k];
						if (bi < boneCount)
							sh.boneSig[bi] += rep.BoneWeights.x * (k == 0) + rep.BoneWeights.y * (k == 1) + rep.BoneWeights.z * (k == 2) + rep.BoneWeights.w * (k == 3);
					}
				}
				float normSq = 0.0f;
				for (float v : sh.boneSig)
					normSq += v * v;
				if (normSq > 1e-8f) {
					const float invN = 1.0f / std::sqrt(normSq);
					for (float& v : sh.boneSig)
						v *= invN;
				}
			}
		} else if (numShells == 1) {
			shells[0].triCount = origActiveTriCount;
			for (float a : origTriAreas)
				shells[0].totalArea += a;
		}

		// 4a-2. Detect stacked/back-lining slave shells for AutoUnifiedProxy
		std::vector<uint32_t> driverOf(numShells);
		std::iota(driverOf.begin(), driverOf.end(), 0u);
		std::vector<uint8_t> shellIsBackLining(numShells, 0u);
		uint32_t collapsedSlaveCount = 0;

		auto buildShellSpatialGrid = [&](const std::vector<std::array<uint32_t, 3>>& a_tris, const auto& a_getPos, float a_cellSize, float a_cellPad) {
			std::unordered_map<WeldKey, std::vector<uint32_t>, WeldKeyHash> grid;
			for (uint32_t ti = 0; ti < a_tris.size(); ++ti) {
				const auto& tr = a_tris[ti];
				const float3 r0 = a_getPos(tr[0]);
				const float3 r1 = a_getPos(tr[1]);
				const float3 r2 = a_getPos(tr[2]);
				const int32_t minX = static_cast<int32_t>(std::floor((std::min({ r0.x, r1.x, r2.x }) - a_cellPad) / a_cellSize));
				const int32_t maxX = static_cast<int32_t>(std::floor((std::max({ r0.x, r1.x, r2.x }) + a_cellPad) / a_cellSize));
				const int32_t minY = static_cast<int32_t>(std::floor((std::min({ r0.y, r1.y, r2.y }) - a_cellPad) / a_cellSize));
				const int32_t maxY = static_cast<int32_t>(std::floor((std::max({ r0.y, r1.y, r2.y }) + a_cellPad) / a_cellSize));
				const int32_t minZ = static_cast<int32_t>(std::floor((std::min({ r0.z, r1.z, r2.z }) - a_cellPad) / a_cellSize));
				const int32_t maxZ = static_cast<int32_t>(std::floor((std::max({ r0.z, r1.z, r2.z }) + a_cellPad) / a_cellSize));
				for (int32_t gx = minX; gx <= maxX; ++gx)
					for (int32_t gy = minY; gy <= maxY; ++gy)
						for (int32_t gz = minZ; gz <= maxZ; ++gz)
							grid[{ gx, gy, gz }].push_back(ti);
			}
			return grid;
		};

		if (numShells > 1 && a_config.layerCouplingMode == LayerCouplingMode::AutoUnifiedProxy) {
			constexpr float kShellCellSize = 6.0f;
			constexpr float kShellCellPad = 3.0f;
			constexpr float kMaxLayerDist = 8.5f;
			constexpr float kMaxLayerDistSq = kMaxLayerDist * kMaxLayerDist;

			auto getOrigPos = [&](uint32_t a) -> float3 { return weldedVerts[activeToWelded[a]].pos; };
			auto origGrid = buildShellSpatialGrid(origActiveTris, getOrigPos, kShellCellSize, kShellCellPad);

			// Compute per-(shell, activeVert) normals so opposing linings never average to zero
			std::vector<std::unordered_map<uint32_t, float3>> shellVertNorms(numShells);
			for (uint32_t t = 0; t < origActiveTriCount; ++t) {
				const uint32_t sid = origTriShell[t];
				const auto& tr = origActiveTris[t];
				const float3 wn = Scale3(origTriNormals[t], origTriAreas[t]);
				for (int k = 0; k < 3; ++k) {
					auto& acc = shellVertNorms[sid][tr[k]];
					acc = Add3(acc, wn);
				}
			}

			struct CoverageStats
			{
				uint32_t hits = 0;
				float distSum = 0.0f;
				float ndotSum = 0.0f;
			};
			std::vector<std::vector<CoverageStats>> cov(numShells, std::vector<CoverageStats>(numShells));
			std::vector<uint32_t> sampleCounts(numShells, 0u);

			for (uint32_t s = 0; s < numShells; ++s) {
				const auto& fv = shells[s].freeVerts;
				if (fv.empty())
					continue;
				const size_t nFree = fv.size();
				const size_t sampleStride = std::max<size_t>(1, nFree / 256);
				uint32_t numSamples = 0;
				for (size_t si = 0; si < nFree; si += sampleStride) {
					const uint32_t a = fv[si];
					const float3 p = getOrigPos(a);
					float3 ns{ 0.0f, -1.0f, 0.0f };
					if (auto nit = shellVertNorms[s].find(a); nit != shellVertNorms[s].end())
						ns = SafeNormalize(nit->second, ns);
					++numSamples;

					// Best match per target shell T != s
					std::unordered_map<uint32_t, std::pair<float, float>> bestPerTarget;  // distSq, ndot
					auto testOrigTri = [&](uint32_t ti) {
						const uint32_t ts = origTriShell[ti];
						if (ts == s || ts >= numShells)
							return;
						const auto& tr = origActiveTris[ti];
						float u = 0.0f, v = 0.0f;
						float3 cp{};
						const float d2 = ClosestPointOnTriangle(p, getOrigPos(tr[0]), getOrigPos(tr[1]), getOrigPos(tr[2]), u, v, cp);
						if (d2 > kMaxLayerDistSq)
							return;
						auto it = bestPerTarget.find(ts);
						if (it == bestPerTarget.end() || d2 < it->second.first)
							bestPerTarget[ts] = { d2, Dot3(ns, origTriNormals[ti]) };
					};

					const int32_t cx = static_cast<int32_t>(std::floor(p.x / kShellCellSize));
					const int32_t cy = static_cast<int32_t>(std::floor(p.y / kShellCellSize));
					const int32_t cz = static_cast<int32_t>(std::floor(p.z / kShellCellSize));
					for (int32_t dx = -1; dx <= 1; ++dx)
						for (int32_t dy = -1; dy <= 1; ++dy)
							for (int32_t dz = -1; dz <= 1; ++dz) {
								if (auto git = origGrid.find({ cx + dx, cy + dy, cz + dz }); git != origGrid.end()) {
									for (uint32_t ti : git->second)
										testOrigTri(ti);
								}
							}

					for (const auto& [ts, info] : bestPerTarget) {
						auto& cs = cov[s][ts];
						cs.hits++;
						cs.distSum += std::sqrt(info.first);
						cs.ndotSum += info.second;
					}
				}
				sampleCounts[s] = numSamples;
			}

			auto boneCosSim = [&](uint32_t a, uint32_t b) -> float {
				const auto& va = shells[a].boneSig;
				const auto& vb = shells[b].boneSig;
				if (va.empty() || vb.empty())
					return 1.0f;
				float dot = 0.0f, na = 0.0f, nb = 0.0f;
				for (size_t i = 0; i < va.size(); ++i) {
					dot += va[i] * vb[i];
					na += va[i] * va[i];
					nb += vb[i] * vb[i];
				}
				if (na < 1e-6f || nb < 1e-6f)
					return 1.0f;
				return dot / std::sqrt(na * nb);
			};

			for (uint32_t s = 0; s < numShells; ++s) {
				if (sampleCounts[s] == 0)
					continue;
				const auto& ss = shells[s];
				uint32_t bestDriver = s;
				float bestOverlap = 0.0f;
				bool bestBackLining = false;

				for (uint32_t t = 0; t < numShells; ++t) {
					if (t == s || sampleCounts[t] == 0)
						continue;
					const auto& cs = cov[s][t];
					if (cs.hits == 0)
						continue;
					const auto& st = shells[t];
					const float overlapST = static_cast<float>(cs.hits) / static_cast<float>(sampleCounts[s]);
					const float overlapTS = static_cast<float>(cov[t][s].hits) / static_cast<float>(sampleCounts[t]);
					const float avgDist = cs.distSum / static_cast<float>(cs.hits);
					const float avgNdot = cs.ndotSum / static_cast<float>(cs.hits);
					const float bCos = boneCosSim(s, t);

					bool qualifies = false;
					bool backLining = false;

					// Case 1: Opposing-normal back-lining shell
					if (avgNdot < -0.25f && overlapST >= 0.40f && avgDist <= 5.0f) {
						const bool tOutranks = (st.outwardScore > ss.outwardScore + 0.05f) ||
						                       (std::abs(st.outwardScore - ss.outwardScore) <= 0.05f &&
						                           (st.totalArea > ss.totalArea || (st.totalArea == ss.totalArea && t < s)));
						if (tOutranks) {
							qualifies = true;
							backLining = true;
						}
					}
					// Case 2: Same-normal overlapping tier (outer ruffled tier over underskirt)
					else if (avgNdot > 0.25f && overlapST >= 0.50f && avgDist <= 8.5f && (bCos >= 0.40f || avgDist <= 3.5f)) {
						const bool tOutranks = (overlapST > overlapTS + 0.08f) ||
						                       (std::abs(overlapST - overlapTS) <= 0.08f &&
						                           (st.totalArea > ss.totalArea || (st.totalArea == ss.totalArea && t < s)));
						if (tOutranks) {
							qualifies = true;
							backLining = false;
						}
					}
					// Case 3: Small decorative trim / lace fragment sitting on a much larger sheet
					else if (ss.triCount < 120 && overlapST >= 0.55f && avgDist <= 6.0f && st.totalArea > ss.totalArea * 2.0f) {
						qualifies = true;
						backLining = (avgNdot < -0.25f);
					}

					if (qualifies && overlapST > bestOverlap) {
						bestOverlap = overlapST;
						bestDriver = t;
						bestBackLining = backLining;
					}
				}

				if (bestDriver != s) {
					driverOf[s] = bestDriver;
					shellIsBackLining[s] = bestBackLining ? 1u : 0u;
				}
			}

			// Compress transitive chains with cycle guard
			for (uint32_t s = 0; s < numShells; ++s) {
				uint32_t cur = driverOf[s];
				uint32_t steps = 0;
				while (cur != driverOf[cur] && steps < numShells) {
					cur = driverOf[cur];
					++steps;
				}
				if (cur != s && driverOf[cur] == cur) {
					driverOf[s] = cur;
				} else if (cur == s) {
					driverOf[s] = s;
					shellIsBackLining[s] = 0u;
				}
			}
			for (uint32_t s = 0; s < numShells; ++s) {
				if (driverOf[s] != s)
					++collapsedSlaveCount;
			}
		}

		// 4b. Automatic driver-only / cook-time edge-collapse proxy mesh
		// Keeps pinned seams rigid, prevents flipped/degenerate triangles, and targets the fast Fused LDS budget.
		constexpr uint32_t kProxyTriggerThreshold = 896u;
		bool useProxyMesh = false;
		uint32_t activeSimCount = originalSimCount;
		std::vector<SimRestParticleGPU> simParticles;
		std::vector<float> particleComplianceScale;
		std::vector<float> simRawSelfColWeight;
		std::vector<float> simSeamFactor;
		std::vector<float> simAdaptiveCap;
		std::vector<float> debugGeoDistNorm;
		std::vector<uint8_t> debugIsFree;
		std::vector<std::pair<uint32_t, uint32_t>> debugTethers;
		std::vector<SimTriangleGPU> clothTriangles;
		std::vector<uint32_t> proxyTriShell;
		std::vector<std::vector<uint32_t>> renderVertIncidentTris(renderVertexCount);

		const bool useSelfColMask = a_config.selfCollisionMaskTexture != nullptr && a_config.selfCollisionMaskTexture->IsValid();

		auto computeTethersAndParticles = [&](
			uint32_t a_vertCount,
			const std::vector<float3>& a_pos,
			const std::vector<float3>& a_norm,
			const std::vector<uint8_t>& a_isFree,
			const std::vector<float>& a_backstop,
			const std::vector<float>& a_stiff,
			const std::vector<float>& a_wind,
			const std::vector<float>& a_selfCol,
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
			simRawSelfColWeight.assign(a_vertCount, 1.0f);
			simSeamFactor.assign(a_vertCount, 0.0f);
			simAdaptiveCap.assign(a_vertCount, 1.5f);
			const float scSeamFade = std::max(a_config.selfCollisionSeamFade, 0.0f);
			std::vector<float> edgeLens;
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
				simRawSelfColWeight[a] = useSelfColMask ? std::clamp(a_selfCol[a], 0.0f, 1.0f) : 1.0f;
				simSeamFactor[a] = isFree ? ((scSeamFade > 0.01f) ? Smoothstep(0.0f, scSeamFade, gd) : 1.0f) : 0.0f;
				edgeLens.clear();
				for (uint32_t nb : a_adj[a])
					edgeLens.push_back(Dist3(a_pos[a], a_pos[nb]));
				float medEdge = 2.5f;
				if (!edgeLens.empty()) {
					const size_t mid = edgeLens.size() / 2;
					std::nth_element(edgeLens.begin(), edgeLens.begin() + static_cast<ptrdiff_t>(mid), edgeLens.end());
					medEdge = edgeLens[mid];
				}
				simAdaptiveCap[a] = std::clamp(0.55f * medEdge, 0.50f, 3.5f);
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

		// Attempt driver-only unified proxy and/or automatic edge-collapse proxy decimation
		const bool useDriverOnlySubset = (collapsedSlaveCount > 0);
		std::vector<uint32_t> subsetOrigTriIndices;
		subsetOrigTriIndices.reserve(origActiveTriCount);
		for (uint32_t t = 0; t < origActiveTriCount; ++t) {
			const uint32_t sid = origTriShell[t];
			if (!useDriverOnlySubset || driverOf[sid] == sid)
				subsetOrigTriIndices.push_back(t);
		}
		if (useDriverOnlySubset && subsetOrigTriIndices.empty()) {
			subsetOrigTriIndices.resize(origActiveTriCount);
			std::iota(subsetOrigTriIndices.begin(), subsetOrigTriIndices.end(), 0u);
			std::iota(driverOf.begin(), driverOf.end(), 0u);
			std::fill(shellIsBackLining.begin(), shellIsBackLining.end(), 0u);
			collapsedSlaveCount = 0;
		}

		// Remap active vertices appearing in subsetOrigTriIndices
		std::vector<uint32_t> origActiveToSubset(originalSimCount, kInvalidSimIndex);
		std::vector<uint32_t> subsetToOrigActive;
		if (collapsedSlaveCount > 0) {
			subsetToOrigActive.reserve(originalSimCount);
			for (uint32_t ot : subsetOrigTriIndices) {
				for (uint32_t a : origActiveTris[ot]) {
					if (origActiveToSubset[a] == kInvalidSimIndex) {
						origActiveToSubset[a] = static_cast<uint32_t>(subsetToOrigActive.size());
						subsetToOrigActive.push_back(a);
					}
				}
			}
		} else {
			subsetToOrigActive.resize(originalSimCount);
			std::iota(subsetToOrigActive.begin(), subsetToOrigActive.end(), 0u);
			std::iota(origActiveToSubset.begin(), origActiveToSubset.end(), 0u);
		}
		const uint32_t subsetVertCount = static_cast<uint32_t>(subsetToOrigActive.size());
		const bool shouldDecimate = a_config.enableProxyMesh && subsetVertCount > kProxyTriggerThreshold;

		if (shouldDecimate || collapsedSlaveCount > 0) {
			if (!shouldDecimate && collapsedSlaveCount > 0) {
				// Keep ALL driver vertices/tris directly (no decimation), enable smooth proxy finalize for slave layers
				std::vector<float3> prxPos(subsetVertCount), prxNorm(subsetVertCount);
				std::vector<uint8_t> prxFree(subsetVertCount, 0);
				std::vector<float> prxBack(subsetVertCount, 1.0f), prxStiff(subsetVertCount, 0.5f), prxWind(subsetVertCount, 1.0f), prxSelfCol(subsetVertCount, 1.0f);
				std::vector<float> prxFreeWt(subsetVertCount, 1.0f), prxClothWt(subsetVertCount, 0.0f), prxPinWt(subsetVertCount, 0.0f);
				std::vector<float4> prxBoneWts(subsetVertCount);
				std::vector<std::array<uint32_t, 4>> prxBoneIdx(subsetVertCount);
				std::vector<std::vector<uint32_t>> prxAdj(subsetVertCount);
				std::vector<SimTriangleGPU> prxTris;
				std::vector<uint32_t> prxShells;
				prxTris.reserve(subsetOrigTriIndices.size());
				prxShells.reserve(subsetOrigTriIndices.size());

				for (uint32_t sa = 0; sa < subsetVertCount; ++sa) {
					const uint32_t w = activeToWelded[subsetToOrigActive[sa]];
					const auto& wa = weldedVerts[w];
					const auto& rep = renderVerts[wa.repRenderVert];
					const float invCnt = wa.count > 0 ? (1.0f / static_cast<float>(wa.count)) : 1.0f;
					prxPos[sa] = wa.pos;
					prxNorm[sa] = SafeNormalize(wa.normalSum, { rep.NormalBind.x, rep.NormalBind.y, rep.NormalBind.z });
					prxFree[sa] = isFreeWelded[w];
					prxBack[sa] = useMask ? (wa.backstopSum * invCnt) : 1.0f;
					prxStiff[sa] = useMask ? (wa.stiffnessSum * invCnt) : 0.5f;
					prxWind[sa] = useMask ? (wa.windSum * invCnt) : 1.0f;
					prxSelfCol[sa] = useSelfColMask ? (wa.selfColSum * invCnt) : 1.0f;
					prxFreeWt[sa] = wa.maxFreeWeight;
					prxClothWt[sa] = wa.maxClothBoneWeight;
					prxPinWt[sa] = wa.maxPinBoneWeight;
					prxBoneWts[sa] = rep.BoneWeights;
					for (int k = 0; k < 4; ++k)
						prxBoneIdx[sa][k] = rep.BoneIndices[k];
				}
				for (uint32_t ot : subsetOrigTriIndices) {
					const auto& tr = origActiveTris[ot];
					const uint32_t s0 = origActiveToSubset[tr[0]];
					const uint32_t s1 = origActiveToSubset[tr[1]];
					const uint32_t s2 = origActiveToSubset[tr[2]];
					prxTris.push_back({ s0, s1, s2, 0u });
					prxShells.push_back(origTriShell[ot]);
					prxAdj[s0].push_back(s1); prxAdj[s0].push_back(s2);
					prxAdj[s1].push_back(s0); prxAdj[s1].push_back(s2);
					prxAdj[s2].push_back(s0); prxAdj[s2].push_back(s1);
				}
				for (auto& adj : prxAdj) {
					std::sort(adj.begin(), adj.end());
					adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
				}
				if (!prxTris.empty() && computeTethersAndParticles(subsetVertCount, prxPos, prxNorm, prxFree, prxBack, prxStiff, prxWind, prxSelfCol, prxFreeWt, prxClothWt, prxPinWt, prxBoneWts, prxBoneIdx, prxAdj)) {
					useProxyMesh = true;
					activeSimCount = subsetVertCount;
					clothTriangles = std::move(prxTris);
					proxyTriShell = std::move(prxShells);
				}
			}
		}

		if (!useProxyMesh && shouldDecimate) {
			struct PVert
			{
				float3 pos{};
				float3 norm{};
				float backstop = 1.0f;
				float stiff = 0.5f;
				float wind = 1.0f;
				float selfCol = 1.0f;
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
				uint32_t shellId = 0;
				bool alive = true;
			};

			std::vector<PVert> pVerts(subsetVertCount);
			for (uint32_t sa = 0; sa < subsetVertCount; ++sa) {
				const uint32_t w = activeToWelded[subsetToOrigActive[sa]];
				const auto& wa = weldedVerts[w];
				const auto& rep = renderVerts[wa.repRenderVert];
				const float invCnt = wa.count > 0 ? (1.0f / static_cast<float>(wa.count)) : 1.0f;
				auto& pv = pVerts[sa];
				pv.pos = wa.pos;
				pv.norm = SafeNormalize(wa.normalSum, { rep.NormalBind.x, rep.NormalBind.y, rep.NormalBind.z });
				pv.backstop = useMask ? (wa.backstopSum * invCnt) : 1.0f;
				pv.stiff = useMask ? (wa.stiffnessSum * invCnt) : 0.5f;
				pv.wind = useMask ? (wa.windSum * invCnt) : 1.0f;
				pv.selfCol = useSelfColMask ? (wa.selfColSum * invCnt) : 1.0f;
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
			pTris.reserve(subsetOrigTriIndices.size());
			for (uint32_t ot : subsetOrigTriIndices) {
				const auto& tr = origActiveTris[ot];
				const uint32_t a0 = origActiveToSubset[tr[0]];
				const uint32_t a1 = origActiveToSubset[tr[1]];
				const uint32_t a2 = origActiveToSubset[tr[2]];
				if (a0 == kInvalidSimIndex || a1 == kInvalidSimIndex || a2 == kInvalidSimIndex)
					continue;
				if (a0 == a1 || a1 == a2 || a2 == a0)
					continue;
				const float3 n = SafeNormalize(Cross3(Sub3(pVerts[a1].pos, pVerts[a0].pos), Sub3(pVerts[a2].pos, pVerts[a0].pos)), { 0.0f, 0.0f, 1.0f });
				const uint32_t tid = static_cast<uint32_t>(pTris.size());
				pTris.push_back({ { a0, a1, a2 }, n, origTriShell[ot], true });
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

			const uint32_t targetVerts = std::clamp(a_config.proxyTargetParticles, 256u, 960u);
			uint32_t aliveVerts = subsetVertCount;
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
					vDst.selfCol = 0.5f * (vDst.selfCol + vSrc.selfCol);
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
			std::vector<uint32_t> oldToNew(subsetVertCount, kInvalidSimIndex);
			std::vector<float3> prxPos, prxNorm;
			std::vector<uint8_t> prxFree;
			std::vector<float> prxBack, prxStiff, prxWind, prxSelfCol, prxFreeWt, prxClothWt, prxPinWt;
			std::vector<float4> prxBoneWts;
			std::vector<std::array<uint32_t, 4>> prxBoneIdx;
			std::vector<SimTriangleGPU> prxTris;
			std::vector<uint32_t> prxShells;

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
						prxSelfCol.push_back(pv.selfCol);
						prxFreeWt.push_back(pv.freeWt);
						prxClothWt.push_back(pv.clothWt);
						prxPinWt.push_back(pv.pinWt);
						prxBoneWts.push_back(pv.boneWeights);
						prxBoneIdx.push_back(pv.boneIdx);
					}
					nv[k] = oldToNew[ov];
				}
				if (nv[0] != nv[1] && nv[1] != nv[2] && nv[2] != nv[0]) {
					prxTris.push_back({ nv[0], nv[1], nv[2], 0u });
					prxShells.push_back(tr.shellId);
				}
			}

			const uint32_t prxCount = static_cast<uint32_t>(prxPos.size());
			if (prxCount >= 16 && prxCount < subsetVertCount && prxCount <= 1024u && !prxTris.empty()) {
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
				if (computeTethersAndParticles(prxCount, prxPos, prxNorm, prxFree, prxBack, prxStiff, prxWind, prxSelfCol, prxFreeWt, prxClothWt, prxPinWt, prxBoneWts, prxBoneIdx, prxAdj)) {
					useProxyMesh = true;
					activeSimCount = prxCount;
					clothTriangles = std::move(prxTris);
					proxyTriShell = std::move(prxShells);
				}
			}
		}

		// Standard 1:1 direct simulation path (when below threshold or proxy disabled/fallback)
		if (!useProxyMesh) {
			activeSimCount = originalSimCount;
			std::vector<float3> dirPos(activeSimCount), dirNorm(activeSimCount);
			std::vector<uint8_t> dirFree(activeSimCount, 0);
			std::vector<float> dirBack(activeSimCount, 1.0f), dirStiff(activeSimCount, 0.5f), dirWind(activeSimCount, 1.0f), dirSelfCol(activeSimCount, 1.0f);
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
				dirSelfCol[a] = useSelfColMask ? (wa.selfColSum * invCnt) : 1.0f;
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
			if (!computeTethersAndParticles(activeSimCount, dirPos, dirNorm, dirFree, dirBack, dirStiff, dirWind, dirSelfCol, dirFreeWt, dirClothWt, dirPinWt, dirBoneWts, dirBoneIdx, dirAdj))
				return nullptr;

			clothTriangles.clear();
			proxyTriShell.clear();
			clothTriangles.reserve(origActiveTriCount);
			proxyTriShell.reserve(origActiveTriCount);
			for (uint32_t t = 0; t < origActiveTriCount; ++t) {
				const auto& tr = origActiveTris[t];
				clothTriangles.push_back({ tr[0], tr[1], tr[2], 0u });
				proxyTriShell.push_back(origTriShell[t]);
			}
			// Rebuild renderVertIncidentTris matching clothTriangles indices (exact same order as origActiveTris)
			for (uint32_t vi = 0; vi < renderVertexCount; ++vi)
				renderVertIncidentTris[vi] = renderVertOrigTris[vi];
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

		// Resolution-independent bending normalization (reference edge length = 3.5u ~ 640-particle proxy)
		// Keeps presets equally soft on high-res direct meshes (Proxy OFF) and coarse low-poly capes.
		float medEdgeLen = 3.5f;
		float bendResScale = 1.0f;
		if (!rawStretch.empty()) {
			std::vector<float> edgeLens;
			edgeLens.reserve(rawStretch.size());
			for (const auto& sc : rawStretch)
				edgeLens.push_back(sc.RestLength);
			const size_t mid = edgeLens.size() / 2;
			std::nth_element(edgeLens.begin(), edgeLens.begin() + static_cast<ptrdiff_t>(mid), edgeLens.end());
			medEdgeLen = std::max(edgeLens[mid], 0.25f);
			const float ratio = 3.5f / medEdgeLen;
			bendResScale = std::clamp(ratio * ratio, 0.25f, 36.0f);
			for (auto& bc : rawBend)
				bc.ComplianceScale *= bendResScale;
		}

		// 8. Double-shell thickness links (Independent / 1-shell) OR one-sided signed layer separation (SignedSeparation)
		uint32_t thicknessLinks = 0;
		uint32_t signedLayerCount = 0;
		std::vector<SignedLayerConstraintGPU> signedLayerConstraints(activeSimCount);
		const bool skipLegacyThickness = (a_config.layerCouplingMode == LayerCouplingMode::AutoUnifiedProxy && collapsedSlaveCount > 0) ||
		                                 (a_config.layerCouplingMode == LayerCouplingMode::SignedSeparation && numShells > 1);

		if (a_config.layerCouplingMode == LayerCouplingMode::SignedSeparation && numShells > 1 && !clothTriangles.empty() && proxyTriShell.size() == clothTriangles.size()) {
			std::vector<uint32_t> simVertShell(activeSimCount, kInvalidSimIndex);
			std::vector<std::array<uint32_t, 3>> simTris(clothTriangles.size());
			std::vector<float3> simTriNormals(clothTriangles.size());
			for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti) {
				const auto& tr = clothTriangles[ti];
				simTris[ti] = { tr.V0, tr.V1, tr.V2 };
				const uint32_t sid = proxyTriShell[ti];
				if (simVertShell[tr.V0] == kInvalidSimIndex) simVertShell[tr.V0] = sid;
				if (simVertShell[tr.V1] == kInvalidSimIndex) simVertShell[tr.V1] = sid;
				if (simVertShell[tr.V2] == kInvalidSimIndex) simVertShell[tr.V2] = sid;
				const float3 p0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
				const float3 p1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
				const float3 p2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
				simTriNormals[ti] = SafeNormalize(Cross3(Sub3(p1, p0), Sub3(p2, p0)), { 0.0f, -1.0f, 0.0f });
			}
			auto getSimPos = [&](uint32_t a) -> float3 {
				return { simParticles[a].PosBind.x, simParticles[a].PosBind.y, simParticles[a].PosBind.z };
			};
			constexpr float kSepCellSize = 6.0f;
			constexpr float kSepCellPad = 3.0f;
			auto simGrid = buildShellSpatialGrid(simTris, getSimPos, kSepCellSize, kSepCellPad);

			struct SignedLayerCandidate
			{
				uint32_t i = kInvalidSimIndex;
				uint32_t si = kInvalidSimIndex;
				uint32_t bestTri = kInvalidSimIndex;
				uint32_t bestSj = kInvalidSimIndex;
				float bestU = 0.0f;
				float bestV = 0.0f;
				float bestSignedH = 0.0f;
			};
			std::vector<SignedLayerCandidate> candidates;
			candidates.reserve(activeSimCount);
			std::unordered_map<uint64_t, float> pairSignedSum;

			// Pass 1: find closest driver triangle per vertex and vote on a single shell-pair orientation
			for (uint32_t i = 0; i < activeSimCount; ++i) {
				if (simParticles[i].PosBind.w <= 0.0f)
					continue;
				// Skip seam-adjacent particles so rest pose stays relaxed near pinned seams
				if (simParticles[i].TetherData.x < 2.5f)
					continue;
				const uint32_t si = simVertShell[i];
				if (si >= numShells)
					continue;
				const float3 pi = getSimPos(i);
				const int32_t cx = static_cast<int32_t>(std::floor(pi.x / kSepCellSize));
				const int32_t cy = static_cast<int32_t>(std::floor(pi.y / kSepCellSize));
				const int32_t cz = static_cast<int32_t>(std::floor(pi.z / kSepCellSize));

				uint32_t bestTri = kInvalidSimIndex;
				uint32_t bestSj = kInvalidSimIndex;
				float bestD2 = 64.0f;  // max 8.0 units
				float bestU = 0.0f, bestV = 0.0f, bestSignedH = 0.0f;

				for (int32_t dx = -1; dx <= 1; ++dx)
					for (int32_t dy = -1; dy <= 1; ++dy)
						for (int32_t dz = -1; dz <= 1; ++dz) {
							auto git = simGrid.find({ cx + dx, cy + dy, cz + dz });
							if (git == simGrid.end())
								continue;
							for (uint32_t ti : git->second) {
								const uint32_t sj = proxyTriShell[ti];
								if (sj == si || sj >= numShells)
									continue;
								// Strict acyclic total order: smaller shell ALWAYS projects onto larger shell (zero mutual pushing!)
								const bool sjIsDriver = (shells[sj].totalArea > shells[si].totalArea) ||
								                        (shells[sj].totalArea == shells[si].totalArea && sj < si);
								if (!sjIsDriver)
									continue;
								const auto& tr = clothTriangles[ti];
								float u = 0.0f, v = 0.0f;
								float3 cp{};
								const float d2 = ClosestPointOnTriangle(pi, getSimPos(tr.V0), getSimPos(tr.V1), getSimPos(tr.V2), u, v, cp);
								if (d2 < bestD2) {
									bestD2 = d2;
									bestTri = ti;
									bestSj = sj;
									bestU = u;
									bestV = v;
									bestSignedH = Dot3(Sub3(pi, cp), simTriNormals[ti]);
								}
							}
						}

				if (bestTri != kInvalidSimIndex) {
					const uint64_t pairKey = (static_cast<uint64_t>(si) << 32) | static_cast<uint64_t>(bestSj);
					pairSignedSum[pairKey] += bestSignedH;
					candidates.push_back({ i, si, bestTri, bestSj, bestU, bestV, bestSignedH });
				}
			}

			// Pass 2: assign shell-pair consistent SignFlip (never flip per vertex from proxy decimation error)
			for (const auto& c : candidates) {
				const uint64_t pairKey = (static_cast<uint64_t>(c.si) << 32) | static_cast<uint64_t>(c.bestSj);
				const float pairSign = (pairSignedSum[pairKey] >= 0.0f) ? 1.0f : -1.0f;
				const float alignedH = c.bestSignedH * pairSign;
				if (alignedH < -0.75f)
					continue;
				const auto& tr = clothTriangles[c.bestTri];
				SignedLayerConstraintGPU lc{};
				lc.OuterIdx = c.i;
				lc.InnerTriV0 = tr.V0;
				lc.InnerTriV1 = tr.V1;
				lc.InnerTriV2 = tr.V2;
				lc.BaryU = std::clamp(c.bestU, 0.0f, 1.0f);
				lc.BaryV = std::clamp(c.bestV, 0.0f, 1.0f);
				lc.SignFlip = pairSign;
				lc.MinSignedSep = std::clamp(std::max(alignedH, 0.08f) * 0.60f, 0.05f, 2.0f);
				signedLayerConstraints[c.i] = lc;
				++signedLayerCount;
			}
		} else if (a_config.doubleShellCoupling && !skipLegacyThickness) {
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
		if (signedLayerConstraints.empty())
			signedLayerConstraints.push_back(SignedLayerConstraintGPU{});

		// 9. Populate render-to-sim links (smooth Phong+Quaternion proxy deformer or direct 1:1), compact active-render list & CSR adjacency
		std::vector<uint32_t> flatAdjTris;
		std::vector<uint32_t> flatProxyAdjTris;
		std::vector<uint32_t> activeRenderIndices;
		activeRenderIndices.reserve(renderVertexCount / 2u + 16u);
		if (useProxyMesh) {
			// Build CSR proxy vertex -> incident proxy triangles & recompute smooth area-weighted rest normals
			std::vector<std::vector<uint32_t>> proxyVertTris(activeSimCount);
			std::vector<std::vector<uint32_t>> proxyVertNbs(activeSimCount);
			std::vector<float3> triNormals(clothTriangles.size());
			std::vector<float3> smoothProxyNormals(activeSimCount, { 0.0f, 0.0f, 0.0f });

			for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti) {
				const auto& tr = clothTriangles[ti];
				const float3 r0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
				const float3 r1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
				const float3 r2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
				const float3 faceAreaN = Cross3(Sub3(r1, r0), Sub3(r2, r0));
				triNormals[ti] = SafeNormalize(faceAreaN, { 0.0f, -1.0f, 0.0f });

				proxyVertTris[tr.V0].push_back(ti);
				proxyVertTris[tr.V1].push_back(ti);
				proxyVertTris[tr.V2].push_back(ti);

				proxyVertNbs[tr.V0].push_back(tr.V1); proxyVertNbs[tr.V0].push_back(tr.V2);
				proxyVertNbs[tr.V1].push_back(tr.V0); proxyVertNbs[tr.V1].push_back(tr.V2);
				proxyVertNbs[tr.V2].push_back(tr.V0); proxyVertNbs[tr.V2].push_back(tr.V1);

				smoothProxyNormals[tr.V0] = Add3(smoothProxyNormals[tr.V0], faceAreaN);
				smoothProxyNormals[tr.V1] = Add3(smoothProxyNormals[tr.V1], faceAreaN);
				smoothProxyNormals[tr.V2] = Add3(smoothProxyNormals[tr.V2], faceAreaN);
			}

			for (uint32_t a = 0; a < activeSimCount; ++a) {
				auto& sp = simParticles[a];
				const float3 origN{ sp.NormalBind.x, sp.NormalBind.y, sp.NormalBind.z };
				float3 sN = SafeNormalize(smoothProxyNormals[a], origN);
				if (Dot3(sN, origN) < 0.0f)
					sN = Scale3(sN, -1.0f);
				sp.NormalBind.x = sN.x;
				sp.NormalBind.y = sN.y;
				sp.NormalBind.z = sN.z;

				sp.ProxyAdjOffset = static_cast<uint32_t>(flatProxyAdjTris.size());
				sp.ProxyAdjCount = static_cast<uint32_t>(proxyVertTris[a].size());
				flatProxyAdjTris.insert(flatProxyAdjTris.end(), proxyVertTris[a].begin(), proxyVertTris[a].end());

				// Choose longest tangential 1-ring neighbor for numerically rock-solid frame construction in ClothProxyNormalsCS
				const float3 pA{ sp.PosBind.x, sp.PosBind.y, sp.PosBind.z };
				uint32_t bestNb = kInvalidSimIndex;
				float bestTanLenSq = 1e-6f;
				for (uint32_t nb : proxyVertNbs[a]) {
					if (nb == a)
						continue;
					const float3 pB{ simParticles[nb].PosBind.x, simParticles[nb].PosBind.y, simParticles[nb].PosBind.z };
					const float3 edge = Sub3(pB, pA);
					const float3 tanProj = Sub3(edge, Scale3(sN, Dot3(edge, sN)));
					const float lenSq = LenSq3(tanProj);
					if (lenSq > bestTanLenSq) {
						bestTanLenSq = lenSq;
						bestNb = nb;
					}
				}
				sp.RefNeighborIdx = bestNb;
			}

			// Build spatial hash grid over proxy triangle AABBs for O(1) surface-deformer binding
			constexpr float kCellSize = 6.0f;
			constexpr float kCellPad = 3.0f;
			std::unordered_map<WeldKey, std::vector<uint32_t>, WeldKeyHash> triGrid;
			for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti) {
				const auto& tr = clothTriangles[ti];
				const float3 r0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
				const float3 r1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
				const float3 r2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };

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

			// Cache binding per (weldedVertex, targetShell, hemisphere/backlining) using full 32-bit shell IDs (zero 10-bit aliasing)
			struct CachedBind
			{
				uint32_t tri = kInvalidSimIndex;
				float u = 0.0f;
				float v = 0.0f;
			};
			struct SeamBindKey
			{
				uint32_t welded = 0;
				uint32_t targetShell = kInvalidSimIndex;
				uint8_t mode = 0;
				bool operator==(const SeamBindKey&) const = default;
			};
			struct SeamBindKeyHash
			{
				size_t operator()(const SeamBindKey& k) const noexcept
				{
					uint64_t h = static_cast<uint64_t>(k.welded) * 73856093ull;
					h ^= static_cast<uint64_t>(k.targetShell) * 19349663ull;
					h ^= static_cast<uint64_t>(k.mode) * 83492791ull;
					return static_cast<size_t>(h ^ (h >> 33));
				}
			};
			std::unordered_map<SeamBindKey, CachedBind, SeamBindKeyHash> seamBindCache;
			seamBindCache.reserve(weldedCount);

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

				const uint32_t origShell = renderVertShell[vi];
				const uint32_t targetShell = (origShell < numShells) ? driverOf[origShell] : kInvalidSimIndex;
				const bool isBackLiningSlave = (origShell < numShells && origShell != targetShell && shellIsBackLining[origShell] != 0u);

				const float3 pBind{ rv.PosBind.x, rv.PosBind.y, rv.PosBind.z };
				const float3 nBind{ rv.NormalBind.x, rv.NormalBind.y, rv.NormalBind.z };
				const float3 wAvgN = SafeNormalize(weldedVerts[w].normalSum, nBind);
				const uint8_t hemiBit = (Dot3(nBind, wAvgN) >= 0.0f) ? 1u : 0u;
				const SeamBindKey cacheKey{ w, targetShell, static_cast<uint8_t>(isBackLiningSlave ? 2u : hemiBit) };

				CachedBind cb{};
				if (auto cit = seamBindCache.find(cacheKey); cit != seamBindCache.end()) {
					cb = cit->second;
				} else {
					const float3 bindN = (isBackLiningSlave || hemiBit != 0ull) ? nBind : Scale3(wAvgN, -1.0f);
					uint32_t bestTri = kInvalidSimIndex;
					float bestScore = FLT_MAX;
					float bestU = 0.0f, bestV = 0.0f;

					auto testTri = [&](uint32_t ti, bool a_enforceShell) {
						if (a_enforceShell && targetShell != kInvalidSimIndex && proxyTriShell.size() == clothTriangles.size() && proxyTriShell[ti] != targetShell)
							return;
						const auto& tr = clothTriangles[ti];
						const float3 r0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
						const float3 r1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
						const float3 r2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
						float u = 0.0f, v = 0.0f;
						float3 cp{};
						const float d2 = ClosestPointOnTriangle(pBind, r0, r1, r2, u, v, cp);
						const float ndot = Dot3(triNormals[ti], bindN);
						const float normPen = isBackLiningSlave ? (ndot > -0.1f ? 25.0f : 0.0f) : (ndot < 0.1f ? 25.0f : 0.0f);
						const float score = d2 + normPen;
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
							testTri(ti, true);
					}
					if (bestTri == kInvalidSimIndex || bestScore > 25.0f) {
						for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti)
							testTri(ti, true);
					}
					if (bestTri == kInvalidSimIndex) {
						for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti)
							testTri(ti, false);
					}
					cb = { bestTri, std::clamp(bestU, 0.0f, 1.0f), std::clamp(bestV, 0.0f, 1.0f) };
					seamBindCache.emplace(cacheKey, cb);
				}

				if (cb.tri != kInvalidSimIndex) {
					rv.ActiveSimIdx = cb.tri;
					rv.PosBind.w = 1.0f;
					// Exact 3D residual from smooth rest Phong surface is computed in ClothFinalizeCS
					rv.ProxyBary = { cb.u, cb.v, 0.0f, 1.0f };
					rv.TriListOffset = 0;
					rv.TriListCount = 0;
					activeRenderIndices.push_back(vi);
				} else {
					rv.ActiveSimIdx = kInvalidSimIndex;
					rv.PosBind.w = 0.0f;
					rv.ProxyBary = { 0.0f, 0.0f, 0.0f, 0.0f };
				}
			}
			logger::info("[ClothSimulation] Smooth proxy mesh cooked for '{}': {} -> {} sim particles ({} proxy tris, {} active render verts)",
				a_geometry->name.c_str(), originalSimCount, activeSimCount, clothTriangles.size(), activeRenderIndices.size());
		} else {
			for (uint32_t a = 0; a < activeSimCount; ++a) {
				simParticles[a].RefNeighborIdx = kInvalidSimIndex;
				simParticles[a].ProxyAdjOffset = 0;
				simParticles[a].ProxyAdjCount = 0;
			}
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
		if (flatProxyAdjTris.empty())
			flatProxyAdjTris.push_back(0u);
		if (clothTriangles.empty())
			clothTriangles.push_back({ 0u, 0u, 0u, 0u });

		// 10. Auto-fit 2-tier soft petticoat / crinoline support profile from bind-pose skirt radial envelope
		PetticoatProfile petti{};
		{
			float zMin = FLT_MAX, zMax = -FLT_MAX;
			uint32_t freeCnt = 0;
			for (uint32_t a = 0; a < activeSimCount; ++a) {
				if (simParticles[a].PosBind.w <= 0.0f)
					continue;
				zMin = std::min(zMin, simParticles[a].PosBind.z);
				zMax = std::max(zMax, simParticles[a].PosBind.z);
				++freeCnt;
			}
			const float zSpan = zMax - zMin;
			if (freeCnt >= 12u && zSpan >= 12.0f) {
				float cx = meshCx, cy = meshCy, pelvisBindZ = zMax;
				bool foundPelvis = false;
				for (uint32_t b = 0; b < boneCount; ++b) {
					const auto& br = mergedBones[b];
					auto* g = a_geometries[br.shapeIdx];
					auto* sk = g ? g->GetGeometryRuntimeData().skinInstance.get() : nullptr;
					if (!sk || !sk->bones || !sk->skinData)
						continue;
					if (auto* bn = sk->bones[br.localBoneIdx]; bn && !bn->name.empty() && ContainsCaseInsensitive(bn->name.c_str(), "pelvis")) {
						const RE::NiTransform invBone = sk->skinData->GetBoneDataSkinToBone(br.localBoneIdx).Invert();
						cx = invBone.translate.x;
						cy = invBone.translate.y;
						pelvisBindZ = invBone.translate.z;
						foundPelvis = true;
						break;
					}
				}
				if (!foundPelvis) {
					double sx = 0.0, sy = 0.0;
					uint32_t topCnt = 0;
					for (uint32_t a = 0; a < activeSimCount; ++a) {
						if (simParticles[a].PosBind.w > 0.0f && simParticles[a].PosBind.z >= zMax - 0.25f * zSpan) {
							sx += simParticles[a].PosBind.x;
							sy += simParticles[a].PosBind.y;
							++topCnt;
						}
					}
					if (topCnt > 0) {
						cx = static_cast<float>(sx / topCnt);
						cy = static_cast<float>(sy / topCnt);
					}
				}

				std::vector<float> rAll, rTop, rMid, rHem;
				for (uint32_t a = 0; a < activeSimCount; ++a) {
					if (simParticles[a].PosBind.w <= 0.0f)
						continue;
					const float pz = simParticles[a].PosBind.z;
					const float r = std::hypot(simParticles[a].PosBind.x - cx, simParticles[a].PosBind.y - cy);
					rAll.push_back(r);
					if (pz >= zMax - 0.25f * zSpan)
						rTop.push_back(r);
					if (pz >= zMin + 0.35f * zSpan && pz <= zMin + 0.65f * zSpan)
						rMid.push_back(r);
					if (pz <= zMin + 0.25f * zSpan)
						rHem.push_back(r);
				}

				auto percentile = [](std::vector<float>& vals, float q, float fallback) -> float {
					if (vals.empty())
						return fallback;
					const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(std::floor(q * static_cast<float>(vals.size()))));
					std::nth_element(vals.begin(), vals.begin() + static_cast<ptrdiff_t>(idx), vals.end());
					return vals[idx];
				};
				const float fallbackR = percentile(rAll, 0.50f, 12.0f);
				petti.valid = true;
				petti.zOffsetTop = (zMax - 0.08f * zSpan) - pelvisBindZ;
				petti.zOffsetMid = (zMin + 0.50f * zSpan) - pelvisBindZ;
				petti.zOffsetHem = (zMin + 0.08f * zSpan) - pelvisBindZ;
				petti.radiusTop = std::clamp(percentile(rTop, 0.30f, fallbackR) * 0.88f, 5.5f, 38.0f);
				petti.radiusMid = std::clamp(percentile(rMid, 0.30f, fallbackR) * 0.88f, 6.0f, 48.0f);
				petti.radiusHem = std::clamp(percentile(rHem, 0.30f, fallbackR) * 0.88f, 6.5f, 56.0f);
			}
		}

		// 11. Graph-color stretch+thickness and bend constraints into lock-free parallel batches
		auto cooked = std::make_shared<CookedTopology>();
		cooked->renderVertexCount = renderVertexCount;
		cooked->activeRenderVertexCount = static_cast<uint32_t>(activeRenderIndices.size());
		cooked->weldedVertexCount = weldedCount;
		cooked->activeSimCount = activeSimCount;
		cooked->freeSimCount = freeSimCount;
		cooked->triangleCount = totalTriCount;
		cooked->clothTriangleCount = static_cast<uint32_t>(clothTriangles.size());
		cooked->boneCount = boneCount;
		cooked->mergedBones = std::move(mergedBones);
		cooked->shapeSlices = std::move(shapeSlices);
		cooked->usedDynamicMorphData = usedDynamicMorph;
		cooked->usedUvMask = useMask;
		cooked->usedProxyMesh = useProxyMesh;
		cooked->originalSimCount = originalSimCount;
		cooked->thicknessConstraintCount = thicknessLinks;
		cooked->shellCount = numShells;
		cooked->collapsedSlaveShellCount = collapsedSlaveCount;
		cooked->signedLayerConstraintCount = signedLayerCount;
		cooked->petticoat = petti;
		cooked->debugEdges = std::move(debugEdges);
		cooked->debugTethers = std::move(debugTethers);
		cooked->debugGeoDistNorm = std::move(debugGeoDistNorm);
		cooked->debugIsFree = std::move(debugIsFree);

		// 11b. Collect up to 14 deduplicated extremal free sim particles + maxFreeTetherReach for CPU capsule culling
		{
			static constexpr float3 kExtremalDirs[14] = {
				{ 1.0f, 0.0f, 0.0f }, { -1.0f, 0.0f, 0.0f },
				{ 0.0f, 1.0f, 0.0f }, { 0.0f, -1.0f, 0.0f },
				{ 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, -1.0f },
				{ 1.0f, 1.0f, 1.0f }, { 1.0f, 1.0f, -1.0f },
				{ 1.0f, -1.0f, 1.0f }, { 1.0f, -1.0f, -1.0f },
				{ -1.0f, 1.0f, 1.0f }, { -1.0f, 1.0f, -1.0f },
				{ -1.0f, -1.0f, 1.0f }, { -1.0f, -1.0f, -1.0f }
			};
			uint32_t bestIdx[14];
			float bestDot[14];
			for (int d = 0; d < 14; ++d) {
				bestIdx[d] = kInvalidSimIndex;
				bestDot[d] = -FLT_MAX;
			}
			float maxReach = 0.0f;
			for (uint32_t i = 0; i < activeSimCount; ++i) {
				const auto& sp = simParticles[i];
				if (sp.PosBind.w <= 0.0f)
					continue;
				if (std::isfinite(sp.TetherData.x))
					maxReach = std::max(maxReach, sp.TetherData.x);
				for (int d = 0; d < 14; ++d) {
					const float dot = sp.PosBind.x * kExtremalDirs[d].x +
					                  sp.PosBind.y * kExtremalDirs[d].y +
					                  sp.PosBind.z * kExtremalDirs[d].z;
					if (dot > bestDot[d]) {
						bestDot[d] = dot;
						bestIdx[d] = i;
					}
				}
			}
			cooked->maxFreeTetherReach = std::clamp(maxReach, 4.0f, 65.0f);
			cooked->cullSamples.reserve(14);
			for (int d = 0; d < 14; ++d) {
				const uint32_t idx = bestIdx[d];
				if (idx == kInvalidSimIndex)
					continue;
				bool dup = false;
				for (int prev = 0; prev < d; ++prev) {
					if (bestIdx[prev] == idx) {
						dup = true;
						break;
					}
				}
				if (dup)
					continue;
				const auto& sp = simParticles[idx];
				CullSampleVertex cv{};
				cv.posBind = { sp.PosBind.x, sp.PosBind.y, sp.PosBind.z };
				cv.boneWeights = sp.BoneWeights;
				cv.boneIndices[0] = sp.BoneIndices[0];
				cv.boneIndices[1] = sp.BoneIndices[1];
				cv.boneIndices[2] = sp.BoneIndices[2];
				cv.boneIndices[3] = sp.BoneIndices[3];
				cooked->cullSamples.push_back(cv);
			}
		}

		auto coloredStretch = ColorConstraints(rawStretch, activeSimCount, cooked->stretchBatches);
		auto coloredBend = ColorConstraints(rawBend, activeSimCount, cooked->bendBatches);
		cooked->stretchConstraintCount = static_cast<uint32_t>(coloredStretch.size());
		cooked->bendConstraintCount = static_cast<uint32_t>(coloredBend.size());

		// 10b. Self-collision metadata (per-particle weight/cap/shell + spatial hash cell size)
		std::vector<uint32_t> simShellId(activeSimCount, 0u);
		std::vector<uint8_t> simShellSet(activeSimCount, 0u);
		std::vector<float> triCentRadii;
		triCentRadii.reserve(clothTriangles.size());
		for (size_t ti = 0; ti < clothTriangles.size(); ++ti) {
			const auto& tr = clothTriangles[ti];
			if (tr.V0 >= activeSimCount || tr.V1 >= activeSimCount || tr.V2 >= activeSimCount)
				continue;
			const uint32_t sh = (ti < proxyTriShell.size()) ? proxyTriShell[ti] : 0u;
			if (!simShellSet[tr.V0]) { simShellId[tr.V0] = sh; simShellSet[tr.V0] = 1u; }
			if (!simShellSet[tr.V1]) { simShellId[tr.V1] = sh; simShellSet[tr.V1] = 1u; }
			if (!simShellSet[tr.V2]) { simShellId[tr.V2] = sh; simShellSet[tr.V2] = 1u; }
			const float3 p0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
			const float3 p1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
			const float3 p2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
			const float3 cent = Scale3(Add3(Add3(p0, p1), p2), 1.0f / 3.0f);
			const float centR = std::max({ Dist3(cent, p0), Dist3(cent, p1), Dist3(cent, p2) });
			if (std::isfinite(centR))
				triCentRadii.push_back(std::min(centR, 12.0f));
		}
		float p90CentR = 2.5f;
		if (!triCentRadii.empty()) {
			const size_t idx90 = std::min(triCentRadii.size() - 1, static_cast<size_t>(std::floor(0.90f * static_cast<float>(triCentRadii.size()))));
			std::nth_element(triCentRadii.begin(), triCentRadii.begin() + static_cast<ptrdiff_t>(idx90), triCentRadii.end());
			p90CentR = triCentRadii[idx90];
		}
		cooked->selfColCellSize = std::clamp(p90CentR + 1.0f, 2.5f, 5.5f);
		std::vector<float4> selfColData(activeSimCount, float4{ 0.0f, 1.5f, 0.0f, 0.0f });
		for (uint32_t a = 0; a < activeSimCount; ++a) {
			const bool isFree = simParticles[a].PosBind.w > 0.0f;
			const float rawSc = (a < simRawSelfColWeight.size()) ? simRawSelfColWeight[a] : 1.0f;
			const float seamF = (a < simSeamFactor.size()) ? simSeamFactor[a] : (isFree ? 1.0f : 0.0f);
			const float scW = isFree ? (rawSc * seamF) : (useSelfColMask ? rawSc : 0.0f);
			const float radCap = (a < simAdaptiveCap.size()) ? simAdaptiveCap[a] : 1.5f;
			selfColData[a] = { scW, radCap, static_cast<float>(simShellId[a]), seamF };
		}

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
		cooked->signedLayerConstraintBuffer = CreateImmutableStructuredBuffer(signedLayerConstraints, "ClothSimulation::SignedLayerConstraints");
		cooked->selfColDataBuffer = CreateImmutableStructuredBuffer(selfColData, "ClothSimulation::SelfColData");
		if (useProxyMesh) {
			cooked->proxyAdjTriBuffer = CreateImmutableStructuredBuffer(flatProxyAdjTris, "ClothSimulation::ProxyAdjTris");
		}

		logger::info("[ClothSimulation] Cooked '{}' (parts={}, seamWelds={}) [rule='{}', mat='{}', morph={}, mask={}, shells={}/{} collapsed, signedSep={}, petti={:.1f}/{:.1f}/{:.1f}, medEdge={:.2f}u, bendRes={:.2f}x]: {} render verts ({} active finalize) -> {} active sim ({} free, {} pinned), {} stretch ({} thickness, {} colors), {} bend ({} colors), {} cloth tris",
			a_geometry->name.c_str(), a_geometries.size(), crossShapeWelds, a_config.ruleName, a_config.material.name, usedDynamicMorph, useMask,
			numShells, collapsedSlaveCount, signedLayerCount,
			petti.valid ? petti.radiusTop : 0.0f, petti.valid ? petti.radiusMid : 0.0f, petti.valid ? petti.radiusHem : 0.0f,
			medEdgeLen, bendResScale,
			renderVertexCount, cooked->activeRenderVertexCount, activeSimCount, freeSimCount, activeSimCount - freeSimCount,
			cooked->stretchConstraintCount, thicknessLinks, cooked->stretchBatches.size(),
			cooked->bendConstraintCount, cooked->bendBatches.size(), cooked->clothTriangleCount);

		return cooked;
	}
}
