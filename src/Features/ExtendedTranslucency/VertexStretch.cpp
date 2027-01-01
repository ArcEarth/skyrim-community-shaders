#include "VertexStretch.h"

#include "RenderGraph/BufferRefs.h"
#include "RenderGraph/RenderGraphRuntime.h"

#include <OpenRenderGraph/Host/GraphHostClass.h>
#include <Resources/Buffers/Buffer.h>

#include <DirectXPackedVector.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <source_location>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ETVertexStretch
{
	namespace
	{
		// Mirrors ExtendedTranslucency::VertexStretchData in ExtendedTranslucency.hlsli (64 bytes per vertex)
		struct alignas(16) VertexStretchData
		{
			float RestPos[3];
			std::uint32_t PackedBones;
			float BoneWeights[4];
			float StaticLambda[2];
			float InvRestArc[2];
			std::uint32_t Neighbors[4];  // (uPlus, uMinus, vPlus, vMinus)
		};
		static_assert(sizeof(VertexStretchData) == 64);

		struct MeshStretchEntry
		{
			std::uint32_t vertexCount = 0;
			std::uint32_t triangleCount = 0;
			std::uint64_t vertexHash = 0;
			float explicitScale = 0.0f;
			float lu0 = 0.0f;
			float lv0 = 0.0f;
			std::uint32_t refSlot = 0;
			std::shared_ptr<org::Buffer> buffer;
		};

		std::mutex g_cacheMutex;
		std::unordered_map<const void*, MeshStretchEntry> g_cache;
		std::atomic<std::uint64_t> g_generation{ 1 };
		constexpr std::size_t kMaxCacheEntries = 512;

		RE::NiPoint3 ReadVertexPosition(const std::uint8_t* a_vertex, bool a_fullPrecision)
		{
			RE::NiPoint3 pos{};
			if (a_fullPrecision) {
				std::memcpy(&pos.x, a_vertex, 3 * sizeof(float));
			} else {
				using DirectX::PackedVector::XMConvertHalfToFloat;
				std::uint16_t halves[3];
				std::memcpy(halves, a_vertex, sizeof(halves));
				pos.x = XMConvertHalfToFloat(halves[0]);
				pos.y = XMConvertHalfToFloat(halves[1]);
				pos.z = XMConvertHalfToFloat(halves[2]);
			}
			return pos;
		}

		std::pair<float, float> ReadVertexUV(const std::uint8_t* a_vertex, std::uint32_t a_uvOffset)
		{
			using DirectX::PackedVector::XMConvertHalfToFloat;
			std::uint16_t halves[2];
			std::memcpy(halves, a_vertex + a_uvOffset, sizeof(halves));
			return { XMConvertHalfToFloat(halves[0]), XMConvertHalfToFloat(halves[1]) };
		}

		// Preserve full uint8 bone indices (0..255): DCLFPalettes holds the full unified bone palette
		// and clamps via BoneIndicesWithin in the shader.
		void ReadVertexSkinning(const std::uint8_t* a_vertex, std::uint32_t a_skinOffset, std::uint32_t& a_outPackedBones, float (&a_outWeights)[4])
		{
			using DirectX::PackedVector::XMConvertHalfToFloat;
			std::uint16_t weightHalves[4];
			std::uint8_t boneBytes[4];
			std::memcpy(weightHalves, a_vertex + a_skinOffset, sizeof(weightHalves));
			std::memcpy(boneBytes, a_vertex + a_skinOffset + sizeof(weightHalves), sizeof(boneBytes));

			std::uint32_t packed = 0;
			for (int k = 0; k < 4; ++k) {
				const float w = XMConvertHalfToFloat(weightHalves[k]);
				a_outWeights[k] = std::isfinite(w) ? w : 0.0f;
				packed |= (std::uint32_t(boneBytes[k]) << (k * 8));
			}
			a_outPackedBones = packed;
		}

		float WeightedPercentile(std::vector<std::pair<float, float>>& a_samples, float a_fraction)
		{
			if (a_samples.empty())
				return 0.0f;
			std::sort(a_samples.begin(), a_samples.end(), [](const auto& a_lhs, const auto& a_rhs) {
				return a_lhs.first < a_rhs.first;
			});

			double totalWeight = 0.0;
			for (const auto& [val, weight] : a_samples)
				totalWeight += static_cast<double>(weight);
			if (totalWeight <= 0.0)
				return 0.0f;

			const double target = totalWeight * static_cast<double>(a_fraction);
			double acc = 0.0;
			for (const auto& [val, weight] : a_samples) {
				acc += static_cast<double>(weight);
				if (acc >= target)
					return val;
			}
			return a_samples.back().first;
		}

		void RetireBuffer(std::shared_ptr<org::Buffer> a_buffer)
		{
			if (a_buffer)
				RenderGraphRuntime::Get().ReleaseAfterGpu(std::move(a_buffer));
		}
	}

	Result GetOrBuild(RE::BSGeometry* a_geometry)
	{
		if (!a_geometry)
			return {};

		static const RE::BSFixedString kUVScaleName("ExtendedTranslucencyUVScale");
		float explicitScale = 0.0f;
		if (const auto* extra = a_geometry->GetExtraData(kUVScaleName)) {
			static const REL::Relocation<const RE::NiRTTI*> niFloatExtraDataRTTI{ RE::NiFloatExtraData::Ni_RTTI };
			if (extra->GetRTTI() == niFloatExtraDataRTTI.get()) {
				const float val = static_cast<const RE::NiFloatExtraData*>(extra)->value;
				if (std::isfinite(val) && val > 1e-4f)
					explicitScale = val;
			}
		}

		// BSDynamicTriShape updates vertex positions on CPU (morphs/dynamic meshes); let those fall back to PS ddx/ddy
		if (a_geometry->AsDynamicTriShape() != nullptr)
			return { 0u, explicitScale, explicitScale };

		auto* triShape = a_geometry->AsTriShape();
		if (!triShape)
			return { 0u, explicitScale, explicitScale };

		const auto& geomData = a_geometry->GetGeometryRuntimeData();
		RE::BSGraphics::TriShape* meshData = geomData.rendererData;
		std::uint32_t vertexCount = triShape->GetTrishapeRuntimeData().vertexCount;
		std::uint32_t totalTriangles = triShape->GetTrishapeRuntimeData().triangleCount;
		bool useSkinPartitions = false;
		RE::NiSkinPartition* skinPart = nullptr;

		if ((!meshData || !meshData->rawVertexData || !meshData->rawIndexData || totalTriangles == 0) &&
			geomData.skinInstance && geomData.skinInstance->skinPartition) {
			skinPart = geomData.skinInstance->skinPartition.get();
			if (skinPart->numPartitions > 0) {
				std::uint32_t skinTriangles = 0;
				for (std::uint32_t p = 0; p < skinPart->numPartitions; ++p) {
					const auto& part = skinPart->partitions[p];
					skinTriangles += part.triangles;
					if (!meshData && part.buffData && part.buffData->rawVertexData)
						meshData = part.buffData;
				}
				if (meshData && meshData->rawVertexData && skinTriangles > 0 && skinPart->vertexCount > 0) {
					vertexCount = skinPart->vertexCount;
					totalTriangles = skinTriangles;
					useSkinPartitions = true;
				}
			}
		}

		if (!meshData || !meshData->rawVertexData || !meshData->vertexBuffer || vertexCount < 3 || totalTriangles == 0)
			return { 0u, explicitScale, explicitScale };

		using Vertex = RE::BSGraphics::Vertex;
		const auto& desc = meshData->vertexDesc;
		const std::uint32_t stride = static_cast<std::uint32_t>(std::bit_cast<std::uint64_t>(desc) & 0xFu) * sizeof(std::uint32_t);
		if (!desc.HasFlag(Vertex::VF_VERTEX) || !desc.HasFlag(Vertex::VF_UV) || stride < 12)
			return { 0u, explicitScale, explicitScale };

		const std::uint32_t uvOffset = desc.GetAttributeOffset(Vertex::VA_TEXCOORD0);
		const bool fullPrecision = uvOffset ? (uvOffset >= 16) : (desc.HasFlag(Vertex::VF_FULLPREC) || stride >= 16);
		const std::uint32_t posSize = fullPrecision ? 12u : 6u;
		if (uvOffset < posSize || uvOffset + sizeof(std::uint32_t) > stride)
			return { 0u, explicitScale, explicitScale };

		const bool hasSkinning = desc.HasFlag(Vertex::VF_SKINNED);
		const std::uint32_t skinOffset = hasSkinning ? desc.GetAttributeOffset(Vertex::VA_SKINNING) : 0u;
		const bool validSkinning = hasSkinning && (skinOffset + 12u <= stride);

		std::uint64_t vertexHash = 0;
		const std::size_t hashBytes = std::min<std::size_t>(stride, sizeof(vertexHash));
		std::memcpy(&vertexHash, meshData->rawVertexData, hashBytes);

		const void* cacheKey = meshData->vertexBuffer;
		{
			std::scoped_lock lock(g_cacheMutex);
			if (const auto it = g_cache.find(cacheKey); it != g_cache.end()) {
				const auto& entry = it->second;
				if (entry.vertexCount == vertexCount && entry.triangleCount == totalTriangles &&
					entry.vertexHash == vertexHash && entry.explicitScale == explicitScale) {
					return { entry.refSlot, entry.lu0, entry.lv0 };
				}
			}
		}

		const std::uint8_t* rawVerts = meshData->rawVertexData;
		std::vector<RE::NiPoint3> positions(vertexCount);
		std::vector<std::pair<float, float>> uvs(vertexCount);
		std::vector<VertexStretchData> gpuVerts(vertexCount);

		for (std::uint32_t v = 0; v < vertexCount; ++v) {
			const std::uint8_t* vp = rawVerts + static_cast<std::size_t>(v) * stride;
			positions[v] = ReadVertexPosition(vp, fullPrecision);
			uvs[v] = ReadVertexUV(vp, uvOffset);

			auto& dst = gpuVerts[v];
			dst.RestPos[0] = positions[v].x;
			dst.RestPos[1] = positions[v].y;
			dst.RestPos[2] = positions[v].z;
			dst.PackedBones = 0;
			dst.BoneWeights[0] = 0.0f;
			dst.BoneWeights[1] = 0.0f;
			dst.BoneWeights[2] = 0.0f;
			dst.BoneWeights[3] = 0.0f;
			dst.StaticLambda[0] = 1.0f;
			dst.StaticLambda[1] = 1.0f;
			dst.InvRestArc[0] = 0.0f;
			dst.InvRestArc[1] = 0.0f;
			dst.Neighbors[0] = v;
			dst.Neighbors[1] = v;
			dst.Neighbors[2] = v;
			dst.Neighbors[3] = v;

			if (validSkinning)
				ReadVertexSkinning(vp, skinOffset, dst.PackedBones, dst.BoneWeights);
		}

		static constexpr std::uint32_t kUnassignedPart = UINT32_MAX;
		static constexpr std::uint32_t kSharedPart = UINT32_MAX - 1u;
		std::vector<float> sumU(vertexCount, 0.0f);
		std::vector<float> sumV(vertexCount, 0.0f);
		std::vector<float> sumW(vertexCount, 0.0f);
		std::vector<std::vector<std::uint32_t>> adj(vertexCount);
		std::vector<std::uint32_t> vertexPart(vertexCount, kUnassignedPart);

		auto tagPartition = [&](std::uint32_t a_v, std::uint32_t a_partId) {
			if (vertexPart[a_v] == kUnassignedPart)
				vertexPart[a_v] = a_partId;
			else if (vertexPart[a_v] != a_partId)
				vertexPart[a_v] = kSharedPart;
		};

		auto processTriangleList = [&](const std::uint16_t* a_indices, std::uint32_t a_triCount, const std::uint16_t* a_vertexMap, std::uint32_t a_partVertCount, std::uint32_t a_partId) {
			if (!a_indices || a_triCount == 0)
				return;
			for (std::uint32_t t = 0; t < a_triCount; ++t) {
				std::uint32_t i0 = a_indices[t * 3 + 0];
				std::uint32_t i1 = a_indices[t * 3 + 1];
				std::uint32_t i2 = a_indices[t * 3 + 2];
				if (a_vertexMap) {
					if (i0 >= a_partVertCount || i1 >= a_partVertCount || i2 >= a_partVertCount)
						continue;
					i0 = a_vertexMap[i0];
					i1 = a_vertexMap[i1];
					i2 = a_vertexMap[i2];
				}
				if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount)
					continue;

				tagPartition(i0, a_partId);
				tagPartition(i1, a_partId);
				tagPartition(i2, a_partId);

				adj[i0].push_back(i1);
				adj[i0].push_back(i2);
				adj[i1].push_back(i0);
				adj[i1].push_back(i2);
				adj[i2].push_back(i0);
				adj[i2].push_back(i1);

				const auto [u0, w0] = uvs[i0];
				const auto [u1, w1] = uvs[i1];
				const auto [u2, w2] = uvs[i2];
				const float du1 = u1 - u0;
				const float dv1 = w1 - w0;
				const float du2 = u2 - u0;
				const float dv2 = w2 - w0;
				const float det = du1 * dv2 - dv1 * du2;
				if (!std::isfinite(det) || std::abs(det) < 1e-8f)
					continue;

				const RE::NiPoint3 dp1 = positions[i1] - positions[i0];
				const RE::NiPoint3 dp2 = positions[i2] - positions[i0];
				const float invDet = 1.0f / det;
				const RE::NiPoint3 ju = (dp1 * dv2 - dp2 * dv1) * invDet;
				const RE::NiPoint3 jv = (dp2 * du1 - dp1 * du2) * invDet;
				const float lenU = ju.Length();
				const float lenV = jv.Length();
				const float uvArea = 0.5f * std::abs(det);

				if (std::isfinite(lenU) && std::isfinite(lenV) && lenU > 1e-4f && lenV > 1e-4f && uvArea > 0.0f) {
					sumU[i0] += lenU * uvArea;
					sumV[i0] += lenV * uvArea;
					sumW[i0] += uvArea;
					sumU[i1] += lenU * uvArea;
					sumV[i1] += lenV * uvArea;
					sumW[i1] += uvArea;
					sumU[i2] += lenU * uvArea;
					sumV[i2] += lenV * uvArea;
					sumW[i2] += uvArea;
				}
			}
		};

		if (useSkinPartitions) {
			std::uint32_t sharedIbTriOffset = 0;
			const std::uint16_t* firstRawIB = (skinPart->partitions[0].buffData) ? skinPart->partitions[0].buffData->rawIndexData : nullptr;
			for (std::uint32_t p = 0; p < skinPart->numPartitions; ++p) {
				const auto& part = skinPart->partitions[p];
				if (part.buffData && part.buffData->rawIndexData) {
					const std::uint16_t* rawIB = part.buffData->rawIndexData;
					const std::uint16_t* partIndices = (p > 0 && rawIB == firstRawIB) ? (rawIB + static_cast<std::size_t>(sharedIbTriOffset) * 3u) : rawIB;
					processTriangleList(partIndices, part.triangles, nullptr, 0u, p);
				} else if (part.triList) {
					processTriangleList(part.triList, part.triangles, part.vertexMap, part.vertices, p);
				}
				sharedIbTriOffset += part.triangles;
			}
		} else {
			processTriangleList(meshData->rawIndexData, totalTriangles, nullptr, 0u, 0u);
		}

		std::vector<float> curU(vertexCount, 0.0f);
		std::vector<float> curV(vertexCount, 0.0f);
		for (std::uint32_t v = 0; v < vertexCount; ++v) {
			auto& nb = adj[v];
			std::sort(nb.begin(), nb.end());
			nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
			if (sumW[v] > 0.0f) {
				curU[v] = sumU[v] / sumW[v];
				curV[v] = sumV[v] / sumW[v];
			}
		}

		std::vector<float> nextU(vertexCount);
		std::vector<float> nextV(vertexCount);
		for (int iter = 0; iter < 3; ++iter) {
			for (std::uint32_t v = 0; v < vertexCount; ++v) {
				if (curU[v] <= 0.0f) {
					nextU[v] = 0.0f;
					nextV[v] = 0.0f;
					continue;
				}
				float nbSumU = 0.0f;
				float nbSumV = 0.0f;
				std::uint32_t nbCount = 0;
				for (std::uint32_t u : adj[v]) {
					if (curU[u] > 0.0f) {
						nbSumU += curU[u];
						nbSumV += curV[u];
						++nbCount;
					}
				}
				if (nbCount > 0) {
					const float invN = 1.0f / static_cast<float>(nbCount);
					nextU[v] = 0.5f * curU[v] + 0.5f * (nbSumU * invN);
					nextV[v] = 0.5f * curV[v] + 0.5f * (nbSumV * invN);
				} else {
					nextU[v] = curU[v];
					nextV[v] = curV[v];
				}
			}
			curU.swap(nextU);
			curV.swap(nextV);
		}

		float lu0 = explicitScale;
		float lv0 = explicitScale;
		if (explicitScale <= 1e-4f) {
			std::vector<std::pair<float, float>> samplesU;
			std::vector<std::pair<float, float>> samplesV;
			samplesU.reserve(vertexCount);
			samplesV.reserve(vertexCount);
			for (std::uint32_t v = 0; v < vertexCount; ++v) {
				if (sumW[v] > 0.0f && curU[v] > 1e-4f && curV[v] > 1e-4f) {
					samplesU.emplace_back(curU[v], sumW[v]);
					samplesV.emplace_back(curV[v], sumW[v]);
				}
			}
			lu0 = WeightedPercentile(samplesU, 0.25f);
			lv0 = WeightedPercentile(samplesV, 0.25f);
		}

		std::vector<std::uint32_t> visitStamp(vertexCount, 0u);
		std::uint32_t stamp = 0u;
		std::vector<std::pair<std::uint32_t, bool>> candidates;
		candidates.reserve(48);

		for (std::uint32_t v = 0; v < vertexCount; ++v) {
			auto& dst = gpuVerts[v];
			if (lu0 > 1e-4f && lv0 > 1e-4f && curU[v] > 1e-4f && curV[v] > 1e-4f) {
				dst.StaticLambda[0] = std::clamp(curU[v] / lu0, 0.5f, 3.5f);
				dst.StaticLambda[1] = std::clamp(curV[v] / lv0, 0.5f, 3.5f);
			}

			const std::uint32_t myPart = vertexPart[v];
			if (!validSkinning || adj[v].empty() || myPart == kUnassignedPart || myPart == kSharedPart)
				continue;

			++stamp;
			visitStamp[v] = stamp;
			candidates.clear();
			for (std::uint32_t n1 : adj[v]) {
				if (visitStamp[n1] != stamp && vertexPart[n1] == myPart) {
					visitStamp[n1] = stamp;
					candidates.emplace_back(n1, false);
				}
			}
			const std::size_t ring1Count = candidates.size();
			for (std::size_t idx = 0; idx < ring1Count; ++idx) {
				const std::uint32_t n1 = candidates[idx].first;
				for (std::uint32_t n2 : adj[n1]) {
					if (visitStamp[n2] != stamp && vertexPart[n2] == myPart) {
						visitStamp[n2] = stamp;
						candidates.emplace_back(n2, true);
					}
				}
			}

			const auto [uvX, uvY] = uvs[v];
			std::uint32_t bestUP = v, bestUM = v, bestVP = v, bestVM = v;
			float scoreUP = 0.0f, scoreUM = 0.0f, scoreVP = 0.0f, scoreVM = 0.0f;

			for (const auto& [nb, isRing2] : candidates) {
				const float du = uvs[nb].first - uvX;
				const float dv = uvs[nb].second - uvY;
				const float dUV = std::hypot(du, dv);
				if (dUV < 1e-6f)
					continue;
				const float ringBias = isRing2 ? 2.0f : 1.0f;
				const float cu = du / dUV;
				const float cv = dv / dUV;

				if (cu > 0.55f) {
					const float s = cu * cu * ringBias;
					if (s > scoreUP) {
						scoreUP = s;
						bestUP = nb;
					}
				} else if (cu < -0.55f) {
					const float s = cu * cu * ringBias;
					if (s > scoreUM) {
						scoreUM = s;
						bestUM = nb;
					}
				}

				if (cv > 0.55f) {
					const float s = cv * cv * ringBias;
					if (s > scoreVP) {
						scoreVP = s;
						bestVP = nb;
					}
				} else if (cv < -0.55f) {
					const float s = cv * cv * ringBias;
					if (s > scoreVM) {
						scoreVM = s;
						bestVM = nb;
					}
				}
			}

			const float restArcU = (positions[bestUP] - positions[v]).Length() + (positions[v] - positions[bestUM]).Length();
			const float restArcV = (positions[bestVP] - positions[v]).Length() + (positions[v] - positions[bestVM]).Length();
			dst.Neighbors[0] = bestUP;
			dst.Neighbors[1] = bestUM;
			dst.Neighbors[2] = bestVP;
			dst.Neighbors[3] = bestVM;
			dst.InvRestArc[0] = (std::isfinite(restArcU) && restArcU > 1e-4f) ? (1.0f / restArcU) : 0.0f;
			dst.InvRestArc[1] = (std::isfinite(restArcV) && restArcV > 1e-4f) ? (1.0f / restArcV) : 0.0f;
		}

		std::shared_ptr<org::Buffer> buffer;
		std::uint32_t refSlot = 0u;
		if (auto* host = RenderGraphRuntime::Get().Host()) {
			const std::uint64_t bytes = std::uint64_t(gpuVerts.size()) * sizeof(VertexStretchData);
			buffer = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::HostVisibleCoherent, bytes, false);
			if (buffer) {
				buffer->SetName("ExtendedTranslucency::VertexStretchBuffer");
				auto resource = buffer->GetAPIResource();
				void* mapped = nullptr;
				resource.Map(&mapped);
				if (mapped) {
					std::memcpy(mapped, gpuVerts.data(), static_cast<std::size_t>(bytes));
					resource.Unmap(0, bytes);
					refSlot = RenderGraph::MakeBufferRef(host->Device(), resource.GetHandle(), 0, std::source_location::current()).viewSlot;
				} else {
					RetireBuffer(std::move(buffer));
				}
			}
		}

		if (refSlot == 0u)
			RetireBuffer(std::move(buffer));

		std::shared_ptr<org::Buffer> replaced;
		{
			std::scoped_lock lock(g_cacheMutex);
			if (const auto it = g_cache.find(cacheKey); it != g_cache.end())
				replaced = std::move(it->second.buffer);
			g_cache[cacheKey] = MeshStretchEntry{
				.vertexCount = vertexCount,
				.triangleCount = totalTriangles,
				.vertexHash = vertexHash,
				.explicitScale = explicitScale,
				.lu0 = lu0,
				.lv0 = lv0,
				.refSlot = refSlot,
				.buffer = std::move(buffer),
			};
		}
		RetireBuffer(std::move(replaced));
		return { refSlot, lu0, lv0 };
	}

	std::uint64_t Generation() noexcept
	{
		return g_generation.load(std::memory_order_acquire);
	}

	void Trim()
	{
		std::vector<std::shared_ptr<org::Buffer>> evicted;
		{
			std::scoped_lock lock(g_cacheMutex);
			if (g_cache.size() <= kMaxCacheEntries)
				return;
			evicted.reserve(g_cache.size());
			for (auto& [key, entry] : g_cache)
				if (entry.buffer)
					evicted.push_back(std::move(entry.buffer));
			g_cache.clear();
			g_generation.fetch_add(1, std::memory_order_release);
		}
		for (auto& buf : evicted)
			RetireBuffer(std::move(buf));
	}

	void Clear()
	{
		std::vector<std::shared_ptr<org::Buffer>> evicted;
		{
			std::scoped_lock lock(g_cacheMutex);
			evicted.reserve(g_cache.size());
			for (auto& [key, entry] : g_cache)
				if (entry.buffer)
					evicted.push_back(std::move(entry.buffer));
			g_cache.clear();
			g_generation.fetch_add(1, std::memory_order_release);
		}
		for (auto& buf : evicted)
			RetireBuffer(std::move(buf));
	}
}
