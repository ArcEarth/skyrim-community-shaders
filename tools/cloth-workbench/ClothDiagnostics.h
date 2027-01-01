#pragma once

#include "ClothCookerOffline.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <map>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ClothDiag
{
	using float2 = Nif::float2;
	using float3 = Nif::float3;
	using float4 = Nif::float4;

	inline constexpr float kDiagPi = 3.14159265358979323846f;
	inline constexpr float kRadToDeg = 180.0f / kDiagPi;

	// =========================================================================
	// NaN-Safe Math & Classification Helpers
	// =========================================================================
	inline bool IsFinite3(const float3& v)
	{
		return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
	}

	inline float SafeFloat(float v, float fallback = 0.0f)
	{
		return std::isfinite(v) ? v : fallback;
	}

	inline float WrapAngleRad(float rad)
	{
		if (!std::isfinite(rad)) return 0.0f;
		while (rad > kDiagPi) rad -= 2.0f * kDiagPi;
		while (rad < -kDiagPi) rad += 2.0f * kDiagPi;
		return rad;
	}

	inline std::string ColliderGroupToString(ClothOffline::ColliderGroup g)
	{
		switch (g) {
		case ClothOffline::ColliderGroup::Torso: return "Torso";
		case ClothOffline::ColliderGroup::Leg:   return "Leg";
		case ClothOffline::ColliderGroup::Arm:   return "Arm";
		case ClothOffline::ColliderGroup::Head:  return "Head";
		case ClothOffline::ColliderGroup::Gear:  return "Gear";
		default:                                 return "Other";
		}
	}

	inline std::string ClassifyClothZone(
		const float3& p,
		const float3& pelvisCenter,
		float freeZMin,
		float freeZMax)
	{
		const float dx = p.x - pelvisCenter.x;
		const float dy = p.y - pelvisCenter.y;
		const char* dir = "Front";
		if (std::abs(dy) >= std::abs(dx)) {
			dir = (dy >= 0.0f) ? "Front" : "Back";
		} else {
			dir = (dx >= 0.0f) ? "Right" : "Left";
		}

		const float span = std::max(freeZMax - freeZMin, 1e-4f);
		const float zNorm = std::clamp((p.z - freeZMin) / span, 0.0f, 1.0f);
		const char* tier = "Hem";
		if (zNorm >= 0.75f) tier = "Waist";
		else if (zNorm >= 0.50f) tier = "Hip";
		else if (zNorm >= 0.25f) tier = "Mid";

		return std::string(dir) + "-" + tier;
	}

	inline float ComputePercentile(std::vector<float>& values, float q)
	{
		if (values.empty()) return 0.0f;
		const size_t idx = std::min(values.size() - 1, static_cast<size_t>(std::floor(std::clamp(q, 0.0f, 1.0f) * static_cast<float>(values.size()))));
		std::nth_element(values.begin(), values.begin() + static_cast<ptrdiff_t>(idx), values.end());
		return SafeFloat(values[idx], 0.0f);
	}

	inline float ComputeMedian(std::vector<float>& values)
	{
		return ComputePercentile(values, 0.5f);
	}

	inline float CapsulePenetrationDepth(const float3& p, const ClothOffline::TaperedCapsuleGPU& cap)
	{
		if (!IsFinite3(p)) return 0.0f;
		const float3 p0{ cap.P0Radius0.x, cap.P0Radius0.y, cap.P0Radius0.z };
		const float3 p1{ cap.P1Radius1.x, cap.P1Radius1.y, cap.P1Radius1.z };
		const float r0 = cap.P0Radius0.w;
		const float r1 = cap.P1Radius1.w;
		const float3 seg = ClothOffline::detail::Sub3(p1, p0);
		const float len2 = ClothOffline::detail::LenSq3(seg);
		const float t = (len2 > 1e-6f)
			? std::clamp(ClothOffline::detail::Dot3(ClothOffline::detail::Sub3(p, p0), seg) / len2, 0.0f, 1.0f)
			: 0.0f;
		const float3 cl = ClothOffline::detail::Add3(p0, ClothOffline::detail::Scale3(seg, t));
		const float rad = r0 + (r1 - r0) * t;
		const float d = ClothOffline::detail::Dist3(p, cl);
		return (d < rad) ? (rad - d) : 0.0f;
	}

	inline float ComputeSignedDihedralRad(
		const float3& p0, const float3& p1,
		const float3& pA, const float3& pB,
		float flipB)
	{
		const float3 eVec = ClothOffline::detail::Sub3(p1, p0);
		const float eLenSq = ClothOffline::detail::LenSq3(eVec);
		if (eLenSq < 1e-8f) return 0.0f;
		const float3 e = ClothOffline::detail::Scale3(eVec, 1.0f / std::sqrt(eLenSq));
		const float3 cA = ClothOffline::detail::Cross3(eVec, ClothOffline::detail::Sub3(pA, p0));
		const float3 cB = ClothOffline::detail::Cross3(ClothOffline::detail::Sub3(pB, p0), eVec);
		if (ClothOffline::detail::LenSq3(cA) < 1e-8f || ClothOffline::detail::LenSq3(cB) < 1e-8f)
			return 0.0f;
		const float3 nA = ClothOffline::detail::SafeNormalize(cA, { 0.0f, 0.0f, 1.0f });
		float3 nB = ClothOffline::detail::SafeNormalize(cB, { 0.0f, 0.0f, 1.0f });
		nB = ClothOffline::detail::Scale3(nB, flipB);
		const float sinVal = ClothOffline::detail::Dot3(ClothOffline::detail::Cross3(nA, nB), e);
		const float cosVal = std::clamp(ClothOffline::detail::Dot3(nA, nB), -1.0f, 1.0f);
		return SafeFloat(std::atan2(sinVal, cosVal), 0.0f);
	}

	// =========================================================================
	// Required Diagnostic Structs
	// =========================================================================
	struct BodyCapsuleHit
	{
		std::string label;
		std::string group;
		uint32_t verts = 0;
		float maxDepth = 0.0f;
		float meanDepth = 0.0f;
	};

	struct ShellPairClip
	{
		uint32_t outerShell = 0;
		uint32_t innerShell = 0;
		uint32_t verts = 0;
		float pct = 0.0f;
	};

	struct DiagSuggestion
	{
		std::string severity; // "critical", "warn", "info"
		std::string code;
		std::string zone;
		float value = 0.0f;
		std::string action;
	};

	struct OuterInnerPair
	{
		uint32_t outerShell = 0;
		uint32_t innerShell = 0;
	};

	// =========================================================================
	// JitterHistoryTracker (last 30 frames)
	// =========================================================================
	struct JitterSummary
	{
		float jitterSignFlipHz = 0.0f;
		uint32_t jitterVerts = 0;
		float accelRms = 0.0f;
		uint32_t speedClampVerts = 0;
		std::vector<float> perSimJitterNorm;
	};

	struct JitterHistoryTracker
	{
		uint32_t simCount = 0;
		float dt = 1.0f / 60.0f;
		std::vector<uint8_t> isFree;
		std::vector<uint8_t> sampleStage; // 0: none, 1: has pos[t-1], 2: has pos[t-2],pos[t-1],vel[t-1]
		std::vector<float3> posPrev2;
		std::vector<float3> posPrev1;
		std::vector<float3> velPrev1;
		std::vector<uint32_t> signFlips;
		std::vector<uint32_t> velPairCounts;
		std::vector<uint8_t> speedClamped;
		double accelSqSum = 0.0;
		uint64_t accelCount = 0;

		void Reset(const std::vector<ClothOffline::SimRestParticleGPU>& simParticles, float frameDt = 1.0f / 60.0f)
		{
			simCount = static_cast<uint32_t>(simParticles.size());
			dt = std::max(frameDt, 1e-4f);
			isFree.resize(simCount);
			for (uint32_t a = 0; a < simCount; ++a)
				isFree[a] = (simParticles[a].PosBind.w > 0.0f) ? 1u : 0u;
			sampleStage.assign(simCount, 0u);
			posPrev2.assign(simCount, float3{});
			posPrev1.assign(simCount, float3{});
			velPrev1.assign(simCount, float3{});
			signFlips.assign(simCount, 0u);
			velPairCounts.assign(simCount, 0u);
			speedClamped.assign(simCount, 0u);
			accelSqSum = 0.0;
			accelCount = 0;
		}

		void PushFrame(const std::vector<ClothOffline::SimParticleStateGPU>& particles)
		{
			const uint32_t n = std::min(simCount, static_cast<uint32_t>(particles.size()));
			const float invDt = 1.0f / dt;
			const float speedThresh = 0.90f * ClothOffline::kMaxClothSpeedUnits;
			for (uint32_t a = 0; a < n; ++a) {
				if (!isFree[a] || particles[a].Pos.w <= 0.0f) continue;
				const float3 curP{ particles[a].Pos.x, particles[a].Pos.y, particles[a].Pos.z };
				if (!IsFinite3(curP)) continue;

				const float3 gpuVel{ particles[a].Vel.x, particles[a].Vel.y, particles[a].Vel.z };
				const float gpuSpeed = IsFinite3(gpuVel) ? std::sqrt(ClothOffline::detail::LenSq3(gpuVel)) : 0.0f;
				if (gpuSpeed >= speedThresh)
					speedClamped[a] = 1u;

				if (sampleStage[a] == 0u) {
					posPrev1[a] = curP;
					sampleStage[a] = 1u;
				} else if (sampleStage[a] == 1u) {
					const float3 vel = ClothOffline::detail::Scale3(ClothOffline::detail::Sub3(curP, posPrev1[a]), invDt);
					const float spd = std::sqrt(ClothOffline::detail::LenSq3(vel));
					if (spd >= speedThresh) speedClamped[a] = 1u;
					posPrev2[a] = posPrev1[a];
					posPrev1[a] = curP;
					velPrev1[a] = vel;
					sampleStage[a] = 2u;
				} else {
					const float3 vel = ClothOffline::detail::Scale3(ClothOffline::detail::Sub3(curP, posPrev1[a]), invDt);
					const float curSpd = std::sqrt(ClothOffline::detail::LenSq3(vel));
					const float prevSpd = std::sqrt(ClothOffline::detail::LenSq3(velPrev1[a]));
					if (curSpd >= speedThresh) speedClamped[a] = 1u;

					++velPairCounts[a];
					if (curSpd > 1.5f && prevSpd > 1.5f && ClothOffline::detail::Dot3(vel, velPrev1[a]) < 0.0f)
						++signFlips[a];

					const float3 acc{
						curP.x - 2.0f * posPrev1[a].x + posPrev2[a].x,
						curP.y - 2.0f * posPrev1[a].y + posPrev2[a].y,
						curP.z - 2.0f * posPrev1[a].z + posPrev2[a].z
					};
					accelSqSum += static_cast<double>(ClothOffline::detail::LenSq3(acc));
					++accelCount;

					posPrev2[a] = posPrev1[a];
					posPrev1[a] = curP;
					velPrev1[a] = vel;
				}
			}
		}

		JitterSummary Finalize() const
		{
			JitterSummary out{};
			out.perSimJitterNorm.assign(simCount, 0.0f);
			double hzSum = 0.0;
			uint32_t freeCount = 0;

			for (uint32_t a = 0; a < simCount; ++a) {
				if (!isFree[a]) continue;
				++freeCount;
				if (speedClamped[a]) ++out.speedClampVerts;

				const uint32_t pairs = velPairCounts[a];
				if (pairs == 0) continue;
				const float durSec = static_cast<float>(pairs) * dt;
				const float hz = static_cast<float>(signFlips[a]) / std::max(durSec, dt);
				hzSum += static_cast<double>(hz);
				out.perSimJitterNorm[a] = std::clamp(hz / 30.0f, 0.0f, 1.0f);

				const uint32_t flipThresh = (pairs >= 20u) ? 6u : std::max(2u, (pairs * 6u + 15u) / 30u);
				if (signFlips[a] >= flipThresh)
					++out.jitterVerts;
			}

			out.jitterSignFlipHz = freeCount > 0 ? SafeFloat(static_cast<float>(hzSum / static_cast<double>(freeCount))) : 0.0f;
			out.accelRms = accelCount > 0 ? SafeFloat(static_cast<float>(std::sqrt(accelSqSum / static_cast<double>(accelCount)))) : 0.0f;
			return out;
		}
	};

	// =========================================================================
	// PrecomputedMeshDiag (computed ONCE per cooked shape)
	// =========================================================================
	struct SimDihedralEdge
	{
		uint32_t v0 = 0;
		uint32_t v1 = 0;
		uint32_t oppA = 0;
		uint32_t oppB = 0;
		float restDihedralRad = 0.0f;
		float flipB = 1.0f;
	};

	struct RenderDihedralEdge
	{
		uint32_t triA = 0;
		uint32_t triB = 0;
		uint32_t r0 = 0;
		uint32_t r1 = 0;
		uint32_t oppA = 0;
		uint32_t oppB = 0;
		float restDihedralRad = 0.0f;
		float flipB = 1.0f;
	};

	struct PinSeamEdge
	{
		uint32_t rPin = 0;
		uint32_t rFree = 0;
		float restLen = 0.0f;
	};

	struct ProxyFidelityAudit
	{
		float maxBindDist = 0.0f;
		float meanBindDist = 0.0f;
		float slaveMaxOffset = 0.0f;
		float worstNormalAlign = 1.0f;
	};

	struct PrecomputedMeshDiag
	{
		std::vector<SimDihedralEdge> simDihedralEdges;
		std::vector<RenderDihedralEdge> renderFreeDihedralEdges;
		std::vector<PinSeamEdge> pinSeamEdges;
		std::vector<RenderDihedralEdge> seamFacePairs;
		std::vector<std::vector<uint32_t>> render1Ring;
		std::vector<float> restRenderTriAreas;
		std::vector<uint8_t> renderTriHasFreeVert;
		std::vector<float> bindVertRoughness;
		float bindNormalRoughness = 0.0f;

		float freeZMin = 0.0f;
		float freeZMax = 1.0f;
		std::vector<uint8_t> renderVertZThird; // 0=Hem, 1=Mid, 2=Top, 255=pinned
		float bindMedianRadTop = 10.0f;
		float bindMedianRadMid = 12.0f;
		float bindMedianRadHem = 15.0f;

		ProxyFidelityAudit proxyFidelity{};
	};

	inline PrecomputedMeshDiag BuildPrecomputedMeshDiag(
		const ClothOffline::CookedOfflineResult& cooked,
		const float3& pelvisBindPos)
	{
		PrecomputedMeshDiag pre{};
		const uint32_t rVertCount = cooked.renderVertexCount;
		const uint32_t rTriCount = static_cast<uint32_t>(cooked.renderTriangles.size() / 3u);
		const uint32_t sVertCount = cooked.activeSimCount;
		const uint32_t sTriCount = static_cast<uint32_t>(cooked.clothTriangles.size());

		// 1. Interior sim/proxy dihedral edges
		{
			struct HalfPair { uint32_t v0 = 0, v1 = 0, opp = 0; bool valid = false; };
			struct EdgeAccum { HalfPair a{}, b{}; uint32_t count = 0; };
			std::unordered_map<uint64_t, EdgeAccum> edgeMap;
			edgeMap.reserve(sTriCount * 2u);

			auto addHalf = [&](uint32_t u, uint32_t v, uint32_t opp) {
				if (u == v || u >= sVertCount || v >= sVertCount || opp >= sVertCount) return;
				auto& ea = edgeMap[ClothOffline::detail::MakeEdgeKey(u, v)];
				if (ea.count == 0) ea.a = { u, v, opp, true };
				else if (ea.count == 1) ea.b = { u, v, opp, true };
				++ea.count;
			};

			for (const auto& tr : cooked.clothTriangles) {
				addHalf(tr.V0, tr.V1, tr.V2);
				addHalf(tr.V1, tr.V2, tr.V0);
				addHalf(tr.V2, tr.V0, tr.V1);
			}

			for (const auto& [k, ea] : edgeMap) {
				if (ea.count != 2 || !ea.a.valid || !ea.b.valid) continue;
				const uint32_t v0 = ea.a.v0, v1 = ea.a.v1;
				const uint32_t oppA = ea.a.opp, oppB = ea.b.opp;
				if (oppA == oppB) continue;
				const bool anyFree = (cooked.simParticles[v0].PosBind.w > 0.0f) ||
				                     (cooked.simParticles[v1].PosBind.w > 0.0f) ||
				                     (cooked.simParticles[oppA].PosBind.w > 0.0f) ||
				                     (cooked.simParticles[oppB].PosBind.w > 0.0f);
				if (!anyFree) continue;
				const float flipB = (ea.b.v0 == v1 && ea.b.v1 == v0) ? 1.0f : -1.0f;
				const float3 p0{ cooked.simParticles[v0].PosBind.x, cooked.simParticles[v0].PosBind.y, cooked.simParticles[v0].PosBind.z };
				const float3 p1{ cooked.simParticles[v1].PosBind.x, cooked.simParticles[v1].PosBind.y, cooked.simParticles[v1].PosBind.z };
				const float3 pA{ cooked.simParticles[oppA].PosBind.x, cooked.simParticles[oppA].PosBind.y, cooked.simParticles[oppA].PosBind.z };
				const float3 pB{ cooked.simParticles[oppB].PosBind.x, cooked.simParticles[oppB].PosBind.y, cooked.simParticles[oppB].PosBind.z };
				if (ClothOffline::detail::Dist3(p0, p1) < 0.05f) continue;
				const float3 cA = ClothOffline::detail::Cross3(ClothOffline::detail::Sub3(p1, p0), ClothOffline::detail::Sub3(pA, p0));
				const float3 cB = ClothOffline::detail::Cross3(ClothOffline::detail::Sub3(pB, p0), ClothOffline::detail::Sub3(p1, p0));
				if (ClothOffline::detail::LenSq3(cA) < 1e-4f || ClothOffline::detail::LenSq3(cB) < 1e-4f) continue;
				const float restRad = ComputeSignedDihedralRad(p0, p1, pA, pB, flipB);
				pre.simDihedralEdges.push_back({ v0, v1, oppA, oppB, restRad, flipB });
			}
		}

		// 2. Render welded map + rest areas + 1-ring + render dihedral + pin-seam edges
		std::vector<uint32_t> vToW(rVertCount, 0u);
		{
			std::unordered_map<ClothOffline::detail::WeldKey, uint32_t, ClothOffline::detail::WeldKeyHash> wmap;
			wmap.reserve(rVertCount);
			uint32_t wCnt = 0;
			for (uint32_t vi = 0; vi < rVertCount; ++vi) {
				const auto& p = cooked.renderVerts[vi].PosBind;
				const ClothOffline::detail::WeldKey k{
					static_cast<int32_t>(std::lround(p.x * 100.0f)),
					static_cast<int32_t>(std::lround(p.y * 100.0f)),
					static_cast<int32_t>(std::lround(p.z * 100.0f))
				};
				auto [it, ins] = wmap.try_emplace(k, wCnt);
				if (ins) ++wCnt;
				vToW[vi] = it->second;
			}
		}

		pre.render1Ring.resize(rVertCount);
		pre.restRenderTriAreas.assign(rTriCount, 0.0f);
		pre.renderTriHasFreeVert.assign(rTriCount, 0u);

		std::vector<float3> bindGeoNorm(rVertCount, { 0.0f, 0.0f, 0.0f });
		struct RHalf { uint32_t tri = 0, w0 = 0, w1 = 0, r0 = 0, r1 = 0, opp = 0; };
		struct REdgeAccum { RHalf a{}, b{}; uint32_t count = 0; };
		std::unordered_map<uint64_t, REdgeAccum> rEdgeMap;
		rEdgeMap.reserve(rTriCount * 2u);
		std::unordered_set<uint64_t> seamEdgeSeen;

		auto getRPos = [&](uint32_t vi) -> float3 {
			return { cooked.renderVerts[vi].PosBind.x, cooked.renderVerts[vi].PosBind.y, cooked.renderVerts[vi].PosBind.z };
		};
		auto isRFree = [&](uint32_t vi) -> bool {
			return cooked.renderVerts[vi].PosBind.w > 0.0f;
		};

		for (uint32_t t = 0; t < rTriCount; ++t) {
			const uint32_t i0 = cooked.renderTriangles[t * 3 + 0];
			const uint32_t i1 = cooked.renderTriangles[t * 3 + 1];
			const uint32_t i2 = cooked.renderTriangles[t * 3 + 2];
			if (i0 >= rVertCount || i1 >= rVertCount || i2 >= rVertCount) continue;

			const float3 p0 = getRPos(i0), p1 = getRPos(i1), p2 = getRPos(i2);
			const float3 cr = ClothOffline::detail::Cross3(ClothOffline::detail::Sub3(p1, p0), ClothOffline::detail::Sub3(p2, p0));
			const float area = 0.5f * std::sqrt(ClothOffline::detail::LenSq3(cr));
			pre.restRenderTriAreas[t] = area;
			const bool f0 = isRFree(i0), f1 = isRFree(i1), f2 = isRFree(i2);
			if (f0 || f1 || f2)
				pre.renderTriHasFreeVert[t] = 1u;

			bindGeoNorm[i0] = ClothOffline::detail::Add3(bindGeoNorm[i0], cr);
			bindGeoNorm[i1] = ClothOffline::detail::Add3(bindGeoNorm[i1], cr);
			bindGeoNorm[i2] = ClothOffline::detail::Add3(bindGeoNorm[i2], cr);

			pre.render1Ring[i0].push_back(i1); pre.render1Ring[i0].push_back(i2);
			pre.render1Ring[i1].push_back(i0); pre.render1Ring[i1].push_back(i2);
			pre.render1Ring[i2].push_back(i0); pre.render1Ring[i2].push_back(i1);

			auto checkSeam = [&](uint32_t a, uint32_t b) {
				const bool fa = isRFree(a), fb = isRFree(b);
				if (fa == fb) return;
				const uint32_t rPin = fa ? b : a;
				const uint32_t rFree = fa ? a : b;
				const uint64_t sk = (static_cast<uint64_t>(rPin) << 32) | rFree;
				if (seamEdgeSeen.insert(sk).second) {
					const float rl = ClothOffline::detail::Dist3(getRPos(rPin), getRPos(rFree));
					if (rl >= 0.15f)
						pre.pinSeamEdges.push_back({ rPin, rFree, rl });
				}
			};
			checkSeam(i0, i1); checkSeam(i1, i2); checkSeam(i2, i0);

			auto addRHalf = [&](uint32_t u, uint32_t v, uint32_t opp) {
				const uint32_t wu = vToW[u], wv = vToW[v];
				if (wu == wv) return;
				auto& ea = rEdgeMap[ClothOffline::detail::MakeEdgeKey(wu, wv)];
				if (ea.count == 0) ea.a = { t, wu, wv, u, v, opp };
				else if (ea.count == 1) ea.b = { t, wu, wv, u, v, opp };
				++ea.count;
			};
			addRHalf(i0, i1, i2);
			addRHalf(i1, i2, i0);
			addRHalf(i2, i0, i1);
		}

		for (auto& ring : pre.render1Ring) {
			std::sort(ring.begin(), ring.end());
			ring.erase(std::unique(ring.begin(), ring.end()), ring.end());
		}

		for (const auto& [k, ea] : rEdgeMap) {
			if (ea.count != 2) continue;
			const uint32_t r0 = ea.a.r0, r1 = ea.a.r1;
			const uint32_t oppA = ea.a.opp, oppB = ea.b.opp;
			if (vToW[oppA] == vToW[oppB]) continue;
			if (pre.restRenderTriAreas[ea.a.tri] < 1e-3f || pre.restRenderTriAreas[ea.b.tri] < 1e-3f) continue;
			const float3 p0 = getRPos(r0), p1 = getRPos(r1);
			if (ClothOffline::detail::Dist3(p0, p1) < 0.08f) continue;
			const bool f0 = isRFree(r0), f1 = isRFree(r1), fA = isRFree(oppA), fB = isRFree(oppB);
			const bool anyFree = f0 || f1 || fA || fB;
			const bool anyPin = (!f0) || (!f1) || (!fA) || (!fB);
			if (!anyFree) continue;

			const float flipB = (ea.b.w0 == ea.a.w1 && ea.b.w1 == ea.a.w0) ? 1.0f : -1.0f;
			const float restRad = ComputeSignedDihedralRad(p0, p1, getRPos(oppA), getRPos(oppB), flipB);
			RenderDihedralEdge rde{ ea.a.tri, ea.b.tri, r0, r1, oppA, oppB, restRad, flipB };
			if (f0 || f1)
				pre.renderFreeDihedralEdges.push_back(rde);
			if (anyPin && anyFree)
				pre.seamFacePairs.push_back(rde);
		}

		// 3. Bind-pose normal roughness baseline
		for (uint32_t vi = 0; vi < rVertCount; ++vi) {
			const float3 fb{ cooked.renderVerts[vi].NormalBind.x, cooked.renderVerts[vi].NormalBind.y, cooked.renderVerts[vi].NormalBind.z };
			bindGeoNorm[vi] = ClothOffline::detail::SafeNormalize(bindGeoNorm[vi], fb);
		}
		pre.bindVertRoughness.assign(rVertCount, 0.0f);
		double roughSum = 0.0;
		uint32_t roughCnt = 0;
		for (uint32_t vi = 0; vi < rVertCount; ++vi) {
			if (!isRFree(vi) || pre.render1Ring[vi].empty()) continue;
			float3 sumN{ 0.0f, 0.0f, 0.0f };
			for (uint32_t nb : pre.render1Ring[vi])
				sumN = ClothOffline::detail::Add3(sumN, bindGeoNorm[nb]);
			const float3 avgN = ClothOffline::detail::SafeNormalize(sumN, bindGeoNorm[vi]);
			const float r = std::max(0.0f, 1.0f - ClothOffline::detail::Dot3(bindGeoNorm[vi], avgN));
			pre.bindVertRoughness[vi] = r;
			roughSum += static_cast<double>(r);
			++roughCnt;
		}
		pre.bindNormalRoughness = roughCnt > 0 ? SafeFloat(static_cast<float>(roughSum / static_cast<double>(roughCnt)), 0.01f) : 0.01f;

		// 4. Bind-pose Z-thirds & median radial distance from pelvis
		float fzMin = FLT_MAX, fzMax = -FLT_MAX;
		for (uint32_t vi = 0; vi < rVertCount; ++vi) {
			if (!isRFree(vi)) continue;
			const float pz = cooked.renderVerts[vi].PosBind.z;
			fzMin = std::min(fzMin, pz);
			fzMax = std::max(fzMax, pz);
		}
		if (fzMin < fzMax) {
			pre.freeZMin = fzMin;
			pre.freeZMax = fzMax;
		}
		const float zSpan = std::max(pre.freeZMax - pre.freeZMin, 1e-4f);
		pre.renderVertZThird.assign(rVertCount, 255u);
		std::vector<float> radTop, radMid, radHem, radAll;
		for (uint32_t vi = 0; vi < rVertCount; ++vi) {
			if (!isRFree(vi)) continue;
			const auto& p = cooked.renderVerts[vi].PosBind;
			const float zn = std::clamp((p.z - pre.freeZMin) / zSpan, 0.0f, 1.0f);
			const float r = std::hypot(p.x - pelvisBindPos.x, p.y - pelvisBindPos.y);
			radAll.push_back(r);
			if (zn >= 2.0f / 3.0f) { pre.renderVertZThird[vi] = 2u; radTop.push_back(r); }
			else if (zn >= 1.0f / 3.0f) { pre.renderVertZThird[vi] = 1u; radMid.push_back(r); }
			else { pre.renderVertZThird[vi] = 0u; radHem.push_back(r); }
		}
		const float fallbackR = radAll.empty() ? 12.0f : ComputeMedian(radAll);
		pre.bindMedianRadTop = radTop.empty() ? fallbackR : ComputeMedian(radTop);
		pre.bindMedianRadMid = radMid.empty() ? fallbackR : ComputeMedian(radMid);
		pre.bindMedianRadHem = radHem.empty() ? fallbackR : ComputeMedian(radHem);

		// 5. Proxy fidelity audit
		if (cooked.usedProxyMesh && !cooked.clothTriangles.empty()) {
			// Recompute welded normal sum per welded group to detect same-side vs double-sided backfaces
			std::unordered_map<uint32_t, float3> weldedNormSum;
			for (uint32_t vi = 0; vi < rVertCount; ++vi) {
				const auto& n = cooked.renderVerts[vi].NormalBind;
				auto& acc = weldedNormSum[vToW[vi]];
				acc = ClothOffline::detail::Add3(acc, { n.x, n.y, n.z });
			}

			double distSum = 0.0;
			uint32_t boundCount = 0;
			float minAlign = 1.0f;
			bool hasAlign = false;

			for (uint32_t vi = 0; vi < rVertCount; ++vi) {
				const auto& rv = cooked.renderVerts[vi];
				if (rv.PosBind.w <= 0.0f || rv.ProxyBary.w <= 0.5f) continue;
				if (rv.ActiveSimIdx >= sTriCount) continue;
				const auto& tr = cooked.clothTriangles[rv.ActiveSimIdx];
				if (tr.V0 >= sVertCount || tr.V1 >= sVertCount || tr.V2 >= sVertCount) continue;

				const float3 pBind{ rv.PosBind.x, rv.PosBind.y, rv.PosBind.z };
				const float3 r0{ cooked.simParticles[tr.V0].PosBind.x, cooked.simParticles[tr.V0].PosBind.y, cooked.simParticles[tr.V0].PosBind.z };
				const float3 r1{ cooked.simParticles[tr.V1].PosBind.x, cooked.simParticles[tr.V1].PosBind.y, cooked.simParticles[tr.V1].PosBind.z };
				const float3 r2{ cooked.simParticles[tr.V2].PosBind.x, cooked.simParticles[tr.V2].PosBind.y, cooked.simParticles[tr.V2].PosBind.z };

				float u = 0.0f, v = 0.0f;
				float3 cp{};
				const float d2 = ClothOffline::detail::ClosestPointOnTriangle(pBind, r0, r1, r2, u, v, cp);
				const float dist = std::sqrt(std::max(0.0f, d2));

				pre.proxyFidelity.maxBindDist = std::max(pre.proxyFidelity.maxBindDist, dist);
				distSum += static_cast<double>(dist);
				++boundCount;

				const uint32_t origShell = (vi < cooked.renderVertShell.size()) ? cooked.renderVertShell[vi] : 0u;
				const bool isSlave = (origShell < cooked.driverOfShell.size()) && (cooked.driverOfShell[origShell] != origShell);
				const bool isBackLining = (origShell < cooked.shellIsBackLining.size()) && (cooked.shellIsBackLining[origShell] != 0u);
				if (isSlave)
					pre.proxyFidelity.slaveMaxOffset = std::max(pre.proxyFidelity.slaveMaxOffset, dist);

				const float3 nBind = ClothOffline::detail::SafeNormalize({ rv.NormalBind.x, rv.NormalBind.y, rv.NormalBind.z }, { 0.0f, -1.0f, 0.0f });
				const float3 wAvg = ClothOffline::detail::SafeNormalize(weldedNormSum[vToW[vi]], nBind);
				const bool sameHemi = (ClothOffline::detail::Dot3(nBind, wAvg) >= 0.0f);
				if (!isBackLining && sameHemi) {
					const float3 proxyTriN = ClothOffline::detail::SafeNormalize(
						ClothOffline::detail::Cross3(ClothOffline::detail::Sub3(r1, r0), ClothOffline::detail::Sub3(r2, r0)),
						nBind);
					const float align = ClothOffline::detail::Dot3(nBind, proxyTriN);
					minAlign = std::min(minAlign, align);
					hasAlign = true;
				}
			}

			pre.proxyFidelity.meanBindDist = boundCount > 0 ? SafeFloat(static_cast<float>(distSum / static_cast<double>(boundCount))) : 0.0f;
			pre.proxyFidelity.worstNormalAlign = hasAlign ? SafeFloat(minAlign, 1.0f) : 1.0f;
		}

		return pre;
	}

	// =========================================================================
	// ScenarioDiagResult & Per-Scenario Deep Diagnostics
	// =========================================================================
	struct ScenarioDiagResult
	{
		std::vector<BodyCapsuleHit> bodyPenetrationByCapsule;
		std::vector<ShellPairClip> layerClipByShellPair;
		std::map<std::string, uint32_t> layerClipByZone;

		JitterSummary jitter{};

		float maxDistClampPct = 0.0f;
		float tetherClampPct = 0.0f;
		uint32_t speedClampVerts = 0;
		uint32_t constraintFightVerts = 0;

		float buckledEdgePct = 0.0f;
		float minEdgeRatio = 1.0f;
		float simMeanDihedralDeltaDeg = 0.0f;
		float simP95DihedralDeltaDeg = 0.0f;
		float simSharpCreasePct = 0.0f;
		float renderMeanDihedralDeltaDeg = 0.0f;
		float renderP95DihedralDeltaDeg = 0.0f;
		float renderSharpCreasePct = 0.0f;
		float collapsedTriPct = 0.0f;
		float minTriAreaRatio = 1.0f;
		float flippedNormalPct = 0.0f;
		float normalRoughnessRatio = 1.0f;
		float crumpleScore = 0.0f;
		std::string crumpleSource = "clean";
		std::vector<float> vertCrumple;

		float silhouetteRatioTop = 1.0f;
		float silhouetteRatioMid = 1.0f;
		float silhouetteRatioHem = 1.0f;

		float seamMaxAngleJumpDeg = 0.0f;
		float seamMeanAngleJumpDeg = 0.0f;
		float seamMaxStretchRatio = 1.0f;

		std::vector<DiagSuggestion> suggestions;

		// Summary counts used for suggestion logic
		uint32_t bodyPenVerts = 0;
		float maxBodyPenDepth = 0.0f;
		uint32_t layerClipVerts = 0;
		float layerClipPct = 0.0f;
	};

	inline std::vector<float> ComputeFrameVertCrumple(
		const ClothOffline::CookedOfflineResult& cooked,
		const PrecomputedMeshDiag& pre,
		const std::vector<float3>& renderPos,
		const std::vector<float3>& renderTargetPos,
		const std::vector<uint8_t>& renderIsFree,
		const std::vector<ClothOffline::SimParticleStateGPU>* optSimParticles = nullptr)
	{
		const uint32_t rVertCount = cooked.renderVertexCount;
		const uint32_t rTriCount = static_cast<uint32_t>(cooked.renderTriangles.size() / 3u);
		std::vector<float> vertCrumple(rVertCount, 0.0f);

		// 1. Sim edge buckling mapped onto render verts
		if (optSimParticles && !optSimParticles->empty()) {
			const auto& sp = *optSimParticles;
			std::vector<float> simBuckle(cooked.activeSimCount, 0.0f);
			for (const auto& sc : cooked.stretchConstraints) {
				if (sc.RestLength <= 1e-4f || sc.V0 >= sp.size() || sc.V1 >= sp.size()) continue;
				const float3 p0{ sp[sc.V0].Pos.x, sp[sc.V0].Pos.y, sp[sc.V0].Pos.z };
				const float3 p1{ sp[sc.V1].Pos.x, sp[sc.V1].Pos.y, sp[sc.V1].Pos.z };
				if (!IsFinite3(p0) || !IsFinite3(p1)) continue;
				const float ratio = ClothOffline::detail::Dist3(p0, p1) / sc.RestLength;
				if (ratio < 0.90f) {
					const float b = std::clamp((0.90f - ratio) / 0.25f, 0.0f, 1.0f);
					simBuckle[sc.V0] = std::max(simBuckle[sc.V0], b);
					simBuckle[sc.V1] = std::max(simBuckle[sc.V1], b);
				}
			}
			for (uint32_t vi = 0; vi < rVertCount; ++vi) {
				if (!renderIsFree[vi]) continue;
				const auto& rv = cooked.renderVerts[vi];
				if (cooked.usedProxyMesh && rv.ProxyBary.w > 0.5f && rv.ActiveSimIdx < cooked.clothTriangles.size()) {
					const auto& tr = cooked.clothTriangles[rv.ActiveSimIdx];
					const float u = rv.ProxyBary.x, v = rv.ProxyBary.y, w = 1.0f - u - v;
					vertCrumple[vi] = std::max(vertCrumple[vi], std::clamp(w * simBuckle[tr.V0] + u * simBuckle[tr.V1] + v * simBuckle[tr.V2], 0.0f, 1.0f));
				} else if (!cooked.usedProxyMesh && rv.ActiveSimIdx < simBuckle.size()) {
					vertCrumple[vi] = std::max(vertCrumple[vi], simBuckle[rv.ActiveSimIdx]);
				}
			}
		}

		// 2. Render dihedral creases
		for (const auto& e : pre.renderFreeDihedralEdges) {
			const float curRad = ComputeSignedDihedralRad(renderPos[e.r0], renderPos[e.r1], renderPos[e.oppA], renderPos[e.oppB], e.flipB);
			const float deltaDeg = std::abs(WrapAngleRad(curRad - e.restDihedralRad)) * kRadToDeg;
			if (deltaDeg > 20.0f) {
				const float c = std::clamp((deltaDeg - 20.0f) / 45.0f, 0.0f, 1.0f);
				for (uint32_t vi : { e.r0, e.r1, e.oppA, e.oppB }) {
					if (renderIsFree[vi]) vertCrumple[vi] = std::max(vertCrumple[vi], c);
				}
			}
		}

		// 3. Collapsed triangles & flipped normals + deformed geometric vertex normals
		std::vector<float3> curGeoNorm(rVertCount, { 0.0f, 0.0f, 0.0f });
		for (uint32_t t = 0; t < rTriCount; ++t) {
			const uint32_t i0 = cooked.renderTriangles[t * 3 + 0];
			const uint32_t i1 = cooked.renderTriangles[t * 3 + 1];
			const uint32_t i2 = cooked.renderTriangles[t * 3 + 2];
			if (i0 >= rVertCount || i1 >= rVertCount || i2 >= rVertCount) continue;
			const float3 cr = ClothOffline::detail::Cross3(
				ClothOffline::detail::Sub3(renderPos[i1], renderPos[i0]),
				ClothOffline::detail::Sub3(renderPos[i2], renderPos[i0]));
			curGeoNorm[i0] = ClothOffline::detail::Add3(curGeoNorm[i0], cr);
			curGeoNorm[i1] = ClothOffline::detail::Add3(curGeoNorm[i1], cr);
			curGeoNorm[i2] = ClothOffline::detail::Add3(curGeoNorm[i2], cr);

			if (!pre.renderTriHasFreeVert[t] || pre.restRenderTriAreas[t] <= 1e-5f) continue;
			const float curArea = 0.5f * std::sqrt(ClothOffline::detail::LenSq3(cr));
			const float areaRatio = curArea / pre.restRenderTriAreas[t];
			if (areaRatio < 0.45f) {
				const float c = std::clamp((0.45f - areaRatio) / 0.35f, 0.0f, 1.0f);
				for (uint32_t vi : { i0, i1, i2 }) {
					if (renderIsFree[vi]) vertCrumple[vi] = std::max(vertCrumple[vi], c);
				}
			}

			const float3 crRest = ClothOffline::detail::Cross3(
				ClothOffline::detail::Sub3(renderTargetPos[i1], renderTargetPos[i0]),
				ClothOffline::detail::Sub3(renderTargetPos[i2], renderTargetPos[i0]));
			if (curArea > 1e-5f && ClothOffline::detail::LenSq3(crRest) > 1e-8f) {
				const float3 nCur = ClothOffline::detail::SafeNormalize(cr, { 0, 0, 1 });
				const float3 nRest = ClothOffline::detail::SafeNormalize(crRest, { 0, 0, 1 });
				const float nd = ClothOffline::detail::Dot3(nCur, nRest);
				if (nd < -0.15f) {
					const float c = std::clamp((-0.15f - nd) / 0.65f, 0.0f, 1.0f);
					for (uint32_t vi : { i0, i1, i2 }) {
						if (renderIsFree[vi]) vertCrumple[vi] = std::max(vertCrumple[vi], c);
					}
				}
			}
		}

		// 4. Local normal roughness delta
		for (uint32_t vi = 0; vi < rVertCount; ++vi) {
			if (!renderIsFree[vi] || pre.render1Ring[vi].empty()) continue;
			curGeoNorm[vi] = ClothOffline::detail::SafeNormalize(curGeoNorm[vi], { 0, 0, 1 });
		}
		for (uint32_t vi = 0; vi < rVertCount; ++vi) {
			if (!renderIsFree[vi] || pre.render1Ring[vi].empty()) continue;
			float3 sumN{ 0, 0, 0 };
			for (uint32_t nb : pre.render1Ring[vi])
				sumN = ClothOffline::detail::Add3(sumN, curGeoNorm[nb]);
			const float3 avgN = ClothOffline::detail::SafeNormalize(sumN, curGeoNorm[vi]);
			const float r = std::max(0.0f, 1.0f - ClothOffline::detail::Dot3(curGeoNorm[vi], avgN));
			const float deltaR = std::max(0.0f, r - pre.bindVertRoughness[vi]);
			vertCrumple[vi] = std::max(vertCrumple[vi], 0.35f * std::clamp(deltaR / 0.35f, 0.0f, 1.0f));
		}

		return vertCrumple;
	}

	inline ScenarioDiagResult EvaluateScenarioDiagnostics(
		const ClothOffline::CookedOfflineResult& cooked,
		const ClothOffline::CookConfig& cookCfg,
		const PrecomputedMeshDiag& pre,
		const JitterHistoryTracker& jitterTracker,
		const ClothOffline::ColliderRigState& colliders,
		const std::vector<OuterInnerPair>& outerInnerPairs,
		const std::vector<uint8_t>& shellIsOuterRole,
		const std::vector<ClothOffline::SimParticleStateGPU>& finalParticles,
		const std::vector<float3>& renderPos,
		const std::vector<float3>& renderTargetPos,
		const std::vector<uint8_t>& renderIsFree,
		std::vector<float>& outVertPenDepth,
		std::vector<uint8_t>& outVertLayerClip)
	{
		ScenarioDiagResult out{};
		const uint32_t rVertCount = cooked.renderVertexCount;
		const uint32_t rTriCount = static_cast<uint32_t>(cooked.renderTriangles.size() / 3u);
		const float3 pelvisC{ colliders.bodyCenterLocal.x, colliders.bodyCenterLocal.y, colliders.bodyCenterLocal.z };

		outVertPenDepth.assign(rVertCount, 0.0f);
		outVertLayerClip.assign(rVertCount, 0u);

		// 1. Body capsule penetration per capsule & per vertex
		std::vector<double> capDepthSum(colliders.capsuleCount, 0.0);
		std::vector<float> capMaxDepth(colliders.capsuleCount, 0.0f);
		std::vector<uint32_t> capHits(colliders.capsuleCount, 0u);

		float curFreeZMin = FLT_MAX, curFreeZMax = -FLT_MAX;
		for (uint32_t vi = 0; vi < rVertCount; ++vi) {
			if (!renderIsFree[vi] || !IsFinite3(renderPos[vi])) continue;
			curFreeZMin = std::min(curFreeZMin, renderPos[vi].z);
			curFreeZMax = std::max(curFreeZMax, renderPos[vi].z);

			float worstPen = 0.0f;
			for (uint32_t ci = 0; ci < colliders.capsuleCount; ++ci) {
				const float pen = CapsulePenetrationDepth(renderPos[vi], colliders.capsules[ci]);
				if (pen > 0.0f) {
					++capHits[ci];
					capDepthSum[ci] += static_cast<double>(pen);
					capMaxDepth[ci] = std::max(capMaxDepth[ci], pen);
					worstPen = std::max(worstPen, pen);
				}
			}
			if (worstPen > 0.0f) {
				++out.bodyPenVerts;
				out.maxBodyPenDepth = std::max(out.maxBodyPenDepth, worstPen);
				outVertPenDepth[vi] = worstPen;
			}
		}
		if (curFreeZMin >= curFreeZMax) {
			curFreeZMin = pre.freeZMin;
			curFreeZMax = pre.freeZMax;
		}

		for (uint32_t ci = 0; ci < colliders.capsuleCount; ++ci) {
			if (capHits[ci] == 0) continue;
			BodyCapsuleHit hit{};
			hit.label = colliders.labels[ci];
			hit.group = ColliderGroupToString(colliders.groups[ci]);
			hit.verts = capHits[ci];
			hit.maxDepth = SafeFloat(capMaxDepth[ci]);
			hit.meanDepth = SafeFloat(static_cast<float>(capDepthSum[ci] / static_cast<double>(capHits[ci])));
			out.bodyPenetrationByCapsule.push_back(std::move(hit));
		}
		std::sort(out.bodyPenetrationByCapsule.begin(), out.bodyPenetrationByCapsule.end(),
			[](const BodyCapsuleHit& a, const BodyCapsuleHit& b) {
				if (a.verts != b.verts) return a.verts > b.verts;
				return a.maxDepth > b.maxDepth;
			});

		// 2. Layer clipping by shell pair + by zone
		if (!outerInnerPairs.empty()) {
			constexpr float kGridCell = 6.0f;
			std::vector<float3> triOutN(rTriCount);
			std::vector<uint32_t> triShell(rTriCount, ClothOffline::kInvalidSimIndex);
			std::unordered_map<ClothOffline::detail::WeldKey, std::vector<uint32_t>, ClothOffline::detail::WeldKeyHash> curGrid;

			for (uint32_t t = 0; t < rTriCount; ++t) {
				const uint32_t i0 = cooked.renderTriangles[t * 3 + 0];
				const uint32_t i1 = cooked.renderTriangles[t * 3 + 1];
				const uint32_t i2 = cooked.renderTriangles[t * 3 + 2];
				const uint32_t s0 = cooked.renderVertShell[i0];
				if (s0 >= cooked.shellCount) continue;
				const float3 cr = ClothOffline::detail::Cross3(
					ClothOffline::detail::Sub3(renderPos[i1], renderPos[i0]),
					ClothOffline::detail::Sub3(renderPos[i2], renderPos[i0]));
				if (ClothOffline::detail::LenSq3(cr) < 1e-8f) continue;
				float3 n = ClothOffline::detail::SafeNormalize(cr, { 0.0f, -1.0f, 0.0f });
				const float3 cent = ClothOffline::detail::Scale3(
					ClothOffline::detail::Add3(ClothOffline::detail::Add3(renderPos[i0], renderPos[i1]), renderPos[i2]), 1.0f / 3.0f);
				if (ClothOffline::detail::Dot3(n, { cent.x - pelvisC.x, cent.y - pelvisC.y, 0.0f }) < 0.0f)
					n = ClothOffline::detail::Scale3(n, -1.0f);
				triShell[t] = s0;
				triOutN[t] = n;
				const int32_t minX = static_cast<int32_t>(std::floor((std::min({ renderPos[i0].x, renderPos[i1].x, renderPos[i2].x }) - 3.0f) / kGridCell));
				const int32_t maxX = static_cast<int32_t>(std::floor((std::max({ renderPos[i0].x, renderPos[i1].x, renderPos[i2].x }) + 3.0f) / kGridCell));
				const int32_t minY = static_cast<int32_t>(std::floor((std::min({ renderPos[i0].y, renderPos[i1].y, renderPos[i2].y }) - 3.0f) / kGridCell));
				const int32_t maxY = static_cast<int32_t>(std::floor((std::max({ renderPos[i0].y, renderPos[i1].y, renderPos[i2].y }) + 3.0f) / kGridCell));
				const int32_t minZ = static_cast<int32_t>(std::floor((std::min({ renderPos[i0].z, renderPos[i1].z, renderPos[i2].z }) - 3.0f) / kGridCell));
				const int32_t maxZ = static_cast<int32_t>(std::floor((std::max({ renderPos[i0].z, renderPos[i1].z, renderPos[i2].z }) + 3.0f) / kGridCell));
				for (int32_t gx = minX; gx <= maxX; ++gx)
					for (int32_t gy = minY; gy <= maxY; ++gy)
						for (int32_t gz = minZ; gz <= maxZ; ++gz)
							curGrid[{ gx, gy, gz }].push_back(t);
			}

			std::vector<uint32_t> pairClipCount(outerInnerPairs.size(), 0u);
			std::vector<uint32_t> shellOuterFreeCount(cooked.shellCount, 0u);
			uint32_t outerFreeVerts = 0;

			for (uint32_t vi = 0; vi < rVertCount; ++vi) {
				if (!renderIsFree[vi]) continue;
				const uint32_t sid = cooked.renderVertShell[vi];
				if (sid >= cooked.shellCount || !shellIsOuterRole[sid]) continue;
				++outerFreeVerts;
				++shellOuterFreeCount[sid];

				const auto& p = renderPos[vi];
				const int32_t cx = static_cast<int32_t>(std::floor(p.x / kGridCell));
				const int32_t cy = static_cast<int32_t>(std::floor(p.y / kGridCell));
				const int32_t cz = static_cast<int32_t>(std::floor(p.z / kGridCell));

				bool clippedAny = false;
				for (size_t pi = 0; pi < outerInnerPairs.size(); ++pi) {
					const auto& pair = outerInnerPairs[pi];
					if (pair.outerShell != sid) continue;
					float bestD2 = 36.0f;
					float bestSigned = 1e9f;
					for (int32_t dx = -1; dx <= 1; ++dx)
						for (int32_t dy = -1; dy <= 1; ++dy)
							for (int32_t dz = -1; dz <= 1; ++dz) {
								auto git = curGrid.find({ cx + dx, cy + dy, cz + dz });
								if (git == curGrid.end()) continue;
								for (uint32_t t : git->second) {
									if (triShell[t] != pair.innerShell) continue;
									float u = 0, v = 0; float3 cp{};
									const float d2 = ClothOffline::detail::ClosestPointOnTriangle(
										p,
										renderPos[cooked.renderTriangles[t * 3 + 0]],
										renderPos[cooked.renderTriangles[t * 3 + 1]],
										renderPos[cooked.renderTriangles[t * 3 + 2]],
										u, v, cp);
									if (d2 < bestD2) {
										bestD2 = d2;
										bestSigned = ClothOffline::detail::Dot3(ClothOffline::detail::Sub3(p, cp), triOutN[t]);
									}
								}
							}
					if (bestD2 < 36.0f && bestSigned < -0.15f) {
						++pairClipCount[pi];
						clippedAny = true;
					}
				}
				if (clippedAny) {
					++out.layerClipVerts;
					outVertLayerClip[vi] = 1u;
					const std::string zone = ClassifyClothZone(p, pelvisC, curFreeZMin, curFreeZMax);
					++out.layerClipByZone[zone];
				}
			}

			out.layerClipPct = outerFreeVerts > 0
				? SafeFloat(100.0f * static_cast<float>(out.layerClipVerts) / static_cast<float>(outerFreeVerts))
				: 0.0f;

			for (size_t pi = 0; pi < outerInnerPairs.size(); ++pi) {
				const auto& pair = outerInnerPairs[pi];
				const uint32_t denom = (pair.outerShell < cooked.shellCount) ? shellOuterFreeCount[pair.outerShell] : 0u;
				ShellPairClip spc{};
				spc.outerShell = pair.outerShell;
				spc.innerShell = pair.innerShell;
				spc.verts = pairClipCount[pi];
				spc.pct = denom > 0 ? SafeFloat(100.0f * static_cast<float>(spc.verts) / static_cast<float>(denom)) : 0.0f;
				out.layerClipByShellPair.push_back(spc);
			}
			std::sort(out.layerClipByShellPair.begin(), out.layerClipByShellPair.end(),
				[](const ShellPairClip& a, const ShellPairClip& b) { return a.verts > b.verts; });
		}

		// 3. Jitter summary
		out.jitter = jitterTracker.Finalize();
		out.speedClampVerts = out.jitter.speedClampVerts;

		// 4. Limiter saturation & constraint fight
		{
			const float maxDistScale = std::max(cookCfg.material.maxDistScale, 0.05f);
			const float tetherSlackMult = 1.0f + std::max(cookCfg.material.tetherSlack, 0.0f);
			uint32_t maxDistEligible = 0, maxDistTaut = 0;
			uint32_t tetherEligible = 0, tetherTaut = 0;

			for (uint32_t a = 0; a < cooked.activeSimCount && a < finalParticles.size(); ++a) {
				const auto& spRest = cooked.simParticles[a];
				const auto& st = finalParticles[a];
				if (spRest.PosBind.w <= 0.0f || st.Pos.w <= 0.0f) continue;

				const float3 p{ st.Pos.x, st.Pos.y, st.Pos.z };
				const float3 tp{ st.TargetPos.x, st.TargetPos.y, st.TargetPos.z };
				if (!IsFinite3(p)) continue;

				bool isMaxDistTaut = false;
				const float maxDist = spRest.NormalBind.w * maxDistScale;
				if (maxDist > 1e-4f && IsFinite3(tp)) {
					++maxDistEligible;
					if (ClothOffline::detail::Dist3(p, tp) >= 0.96f * maxDist) {
						++maxDistTaut;
						isMaxDistTaut = true;
					}
				}

				bool isTetherTaut = false;
				const float tetherLen = spRest.TetherData.x * tetherSlackMult;
				const uint32_t anc = spRest.TetherAnchor;
				if (tetherLen > 1e-4f && anc < cooked.activeSimCount && anc < finalParticles.size()) {
					const float3 ap{ finalParticles[anc].Pos.x, finalParticles[anc].Pos.y, finalParticles[anc].Pos.z };
					if (IsFinite3(ap)) {
						++tetherEligible;
						if (ClothOffline::detail::Dist3(p, ap) >= 0.97f * tetherLen) {
							++tetherTaut;
							isTetherTaut = true;
						}
					}
				}

				float simPen = 0.0f;
				for (uint32_t ci = 0; ci < colliders.capsuleCount; ++ci)
					simPen = std::max(simPen, CapsulePenetrationDepth(p, colliders.capsules[ci]));
				if (simPen > 0.05f && (isMaxDistTaut || isTetherTaut || spRest.TetherData.x < 4.0f))
					++out.constraintFightVerts;
			}

			out.maxDistClampPct = maxDistEligible > 0
				? SafeFloat(100.0f * static_cast<float>(maxDistTaut) / static_cast<float>(maxDistEligible))
				: 0.0f;
			out.tetherClampPct = tetherEligible > 0
				? SafeFloat(100.0f * static_cast<float>(tetherTaut) / static_cast<float>(tetherEligible))
				: 0.0f;
		}

		// 5. Deep cloth crumple metrics
		{
			// 5a. Buckled sim stretch edges
			uint32_t stretchEligible = 0, stretchBuckled = 0;
			float minER = 1.0f;
			for (const auto& sc : cooked.stretchConstraints) {
				if (sc.RestLength <= 1e-4f || sc.V0 >= finalParticles.size() || sc.V1 >= finalParticles.size()) continue;
				if (cooked.simParticles[sc.V0].PosBind.w <= 0.0f && cooked.simParticles[sc.V1].PosBind.w <= 0.0f) continue;
				const float3 p0{ finalParticles[sc.V0].Pos.x, finalParticles[sc.V0].Pos.y, finalParticles[sc.V0].Pos.z };
				const float3 p1{ finalParticles[sc.V1].Pos.x, finalParticles[sc.V1].Pos.y, finalParticles[sc.V1].Pos.z };
				if (!IsFinite3(p0) || !IsFinite3(p1)) continue;
				const float ratio = ClothOffline::detail::Dist3(p0, p1) / sc.RestLength;
				++stretchEligible;
				minER = std::min(minER, ratio);
				if (ratio < 0.85f) ++stretchBuckled;
			}
			out.buckledEdgePct = stretchEligible > 0
				? SafeFloat(100.0f * static_cast<float>(stretchBuckled) / static_cast<float>(stretchEligible))
				: 0.0f;
			out.minEdgeRatio = stretchEligible > 0 ? SafeFloat(minER, 1.0f) : 1.0f;

			// 5b. Sim dihedral deltas
			if (!pre.simDihedralEdges.empty()) {
				std::vector<float> deltas;
				deltas.reserve(pre.simDihedralEdges.size());
				double sumD = 0.0;
				uint32_t sharpCnt = 0;
				for (const auto& e : pre.simDihedralEdges) {
					const float3 p0{ finalParticles[e.v0].Pos.x, finalParticles[e.v0].Pos.y, finalParticles[e.v0].Pos.z };
					const float3 p1{ finalParticles[e.v1].Pos.x, finalParticles[e.v1].Pos.y, finalParticles[e.v1].Pos.z };
					const float3 pA{ finalParticles[e.oppA].Pos.x, finalParticles[e.oppA].Pos.y, finalParticles[e.oppA].Pos.z };
					const float3 pB{ finalParticles[e.oppB].Pos.x, finalParticles[e.oppB].Pos.y, finalParticles[e.oppB].Pos.z };
					const float curRad = ComputeSignedDihedralRad(p0, p1, pA, pB, e.flipB);
					const float deg = std::abs(WrapAngleRad(curRad - e.restDihedralRad)) * kRadToDeg;
					deltas.push_back(deg);
					sumD += static_cast<double>(deg);
					if (deg > 35.0f) ++sharpCnt;
				}
				out.simMeanDihedralDeltaDeg = SafeFloat(static_cast<float>(sumD / static_cast<double>(deltas.size())));
				out.simP95DihedralDeltaDeg = ComputePercentile(deltas, 0.95f);
				out.simSharpCreasePct = SafeFloat(100.0f * static_cast<float>(sharpCnt) / static_cast<float>(deltas.size()));
			}

			// 5c. Render dihedral deltas
			if (!pre.renderFreeDihedralEdges.empty()) {
				std::vector<float> deltas;
				deltas.reserve(pre.renderFreeDihedralEdges.size());
				double sumD = 0.0;
				uint32_t sharpCnt = 0;
				for (const auto& e : pre.renderFreeDihedralEdges) {
					const float curRad = ComputeSignedDihedralRad(renderPos[e.r0], renderPos[e.r1], renderPos[e.oppA], renderPos[e.oppB], e.flipB);
					const float deg = std::abs(WrapAngleRad(curRad - e.restDihedralRad)) * kRadToDeg;
					deltas.push_back(deg);
					sumD += static_cast<double>(deg);
					if (deg > 35.0f) ++sharpCnt;
				}
				out.renderMeanDihedralDeltaDeg = SafeFloat(static_cast<float>(sumD / static_cast<double>(deltas.size())));
				out.renderP95DihedralDeltaDeg = ComputePercentile(deltas, 0.95f);
				out.renderSharpCreasePct = SafeFloat(100.0f * static_cast<float>(sharpCnt) / static_cast<float>(deltas.size()));
			}

			// 5d. Collapsed tris, flipped normals, deformed geometric normal roughness
			std::vector<float3> curGeoNorm(rVertCount, { 0.0f, 0.0f, 0.0f });
			uint32_t freeTris = 0, collapsedTris = 0, flipEligible = 0, flippedTris = 0;
			float minAR = 1.0f;
			for (uint32_t t = 0; t < rTriCount; ++t) {
				const uint32_t i0 = cooked.renderTriangles[t * 3 + 0];
				const uint32_t i1 = cooked.renderTriangles[t * 3 + 1];
				const uint32_t i2 = cooked.renderTriangles[t * 3 + 2];
				if (i0 >= rVertCount || i1 >= rVertCount || i2 >= rVertCount) continue;
				const float3 cr = ClothOffline::detail::Cross3(
					ClothOffline::detail::Sub3(renderPos[i1], renderPos[i0]),
					ClothOffline::detail::Sub3(renderPos[i2], renderPos[i0]));
				curGeoNorm[i0] = ClothOffline::detail::Add3(curGeoNorm[i0], cr);
				curGeoNorm[i1] = ClothOffline::detail::Add3(curGeoNorm[i1], cr);
				curGeoNorm[i2] = ClothOffline::detail::Add3(curGeoNorm[i2], cr);

				if (!pre.renderTriHasFreeVert[t] || pre.restRenderTriAreas[t] <= 1e-5f) continue;
				++freeTris;
				const float curArea = 0.5f * std::sqrt(ClothOffline::detail::LenSq3(cr));
				const float ar = curArea / pre.restRenderTriAreas[t];
				minAR = std::min(minAR, ar);
				if (ar < 0.25f) ++collapsedTris;

				const float3 crRest = ClothOffline::detail::Cross3(
					ClothOffline::detail::Sub3(renderTargetPos[i1], renderTargetPos[i0]),
					ClothOffline::detail::Sub3(renderTargetPos[i2], renderTargetPos[i0]));
				if (curArea > 1e-5f && ClothOffline::detail::LenSq3(crRest) > 1e-8f) {
					++flipEligible;
					const float3 nCur = ClothOffline::detail::SafeNormalize(cr, { 0, 0, 1 });
					const float3 nRest = ClothOffline::detail::SafeNormalize(crRest, { 0, 0, 1 });
					if (ClothOffline::detail::Dot3(nCur, nRest) < -0.35f) ++flippedTris;
				}
			}
			out.collapsedTriPct = freeTris > 0 ? SafeFloat(100.0f * static_cast<float>(collapsedTris) / static_cast<float>(freeTris)) : 0.0f;
			out.minTriAreaRatio = freeTris > 0 ? SafeFloat(minAR, 1.0f) : 1.0f;
			out.flippedNormalPct = flipEligible > 0 ? SafeFloat(100.0f * static_cast<float>(flippedTris) / static_cast<float>(flipEligible)) : 0.0f;

			for (uint32_t vi = 0; vi < rVertCount; ++vi) {
				if (!renderIsFree[vi]) continue;
				curGeoNorm[vi] = ClothOffline::detail::SafeNormalize(curGeoNorm[vi], { 0.0f, 0.0f, 1.0f });
			}
			double curRoughSum = 0.0;
			uint32_t curRoughCnt = 0;
			for (uint32_t vi = 0; vi < rVertCount; ++vi) {
				if (!renderIsFree[vi] || pre.render1Ring[vi].empty()) continue;
				float3 sumN{ 0, 0, 0 };
				for (uint32_t nb : pre.render1Ring[vi])
					sumN = ClothOffline::detail::Add3(sumN, curGeoNorm[nb]);
				const float3 avgN = ClothOffline::detail::SafeNormalize(sumN, curGeoNorm[vi]);
				const float r = std::max(0.0f, 1.0f - ClothOffline::detail::Dot3(curGeoNorm[vi], avgN));
				curRoughSum += static_cast<double>(r);
				++curRoughCnt;
			}
			const float curMeanRough = curRoughCnt > 0 ? static_cast<float>(curRoughSum / static_cast<double>(curRoughCnt)) : pre.bindNormalRoughness;
			out.normalRoughnessRatio = SafeFloat(curMeanRough / std::max(pre.bindNormalRoughness, 1e-4f), 1.0f);

			// 5e. Composite crumple score & source classification
			const float cBuckle = std::clamp(out.buckledEdgePct / 15.0f, 0.0f, 1.0f);
			const float cSimCrease = std::clamp(out.simSharpCreasePct / 20.0f, 0.0f, 1.0f);
			const float cRenCrease = std::clamp(out.renderSharpCreasePct / 25.0f, 0.0f, 1.0f);
			const float cCollapse = std::clamp(out.collapsedTriPct / 8.0f, 0.0f, 1.0f);
			const float cFlip = std::clamp(out.flippedNormalPct / 5.0f, 0.0f, 1.0f);
			const float cRough = std::clamp((out.normalRoughnessRatio - 1.15f) / 1.50f, 0.0f, 1.0f);
			out.crumpleScore = SafeFloat(std::clamp(
				20.0f * cBuckle + 15.0f * cSimCrease + 20.0f * cRenCrease + 15.0f * cCollapse + 15.0f * cFlip + 15.0f * cRough,
				0.0f, 100.0f));

			if (out.crumpleScore < 12.0f && out.buckledEdgePct < 3.0f && out.renderSharpCreasePct < 5.0f &&
				out.collapsedTriPct < 1.0f && out.flippedNormalPct < 1.0f) {
				out.crumpleSource = "clean";
			} else if (out.constraintFightVerts >= 5 ||
				(out.bodyPenVerts >= 10 && out.maxBodyPenDepth > 0.35f && out.buckledEdgePct >= 2.0f)) {
				out.crumpleSource = "collision_pinch";
			} else if (cooked.usedProxyMesh &&
				((out.renderSharpCreasePct > out.simSharpCreasePct * 1.8f + 4.0f) ||
				 (out.buckledEdgePct < 3.0f && out.simSharpCreasePct < 6.0f &&
				  (out.renderSharpCreasePct > 8.0f || out.normalRoughnessRatio > 1.8f || out.collapsedTriPct > 2.0f)))) {
				out.crumpleSource = "proxy_upsample";
			} else {
				out.crumpleSource = "solver_buckling";
			}

			out.vertCrumple = ComputeFrameVertCrumple(cooked, pre, renderPos, renderTargetPos, renderIsFree, &finalParticles);
		}

		// 6. Silhouette volume preservation
		{
			std::vector<float> radTop, radMid, radHem;
			for (uint32_t vi = 0; vi < rVertCount; ++vi) {
				if (!renderIsFree[vi] || !IsFinite3(renderPos[vi])) continue;
				const float r = std::hypot(renderPos[vi].x - pelvisC.x, renderPos[vi].y - pelvisC.y);
				const uint8_t zt = pre.renderVertZThird[vi];
				if (zt == 2u) radTop.push_back(r);
				else if (zt == 1u) radMid.push_back(r);
				else if (zt == 0u) radHem.push_back(r);
			}
			out.silhouetteRatioTop = !radTop.empty() ? SafeFloat(ComputeMedian(radTop) / std::max(pre.bindMedianRadTop, 1e-3f), 1.0f) : 1.0f;
			out.silhouetteRatioMid = !radMid.empty() ? SafeFloat(ComputeMedian(radMid) / std::max(pre.bindMedianRadMid, 1e-3f), 1.0f) : 1.0f;
			out.silhouetteRatioHem = !radHem.empty() ? SafeFloat(ComputeMedian(radHem) / std::max(pre.bindMedianRadHem, 1e-3f), 1.0f) : 1.0f;
		}

		// 7. Pin-seam continuity
		{
			if (!pre.seamFacePairs.empty()) {
				double sumJump = 0.0;
				float maxJump = 0.0f;
				for (const auto& e : pre.seamFacePairs) {
					const float curRad = ComputeSignedDihedralRad(renderPos[e.r0], renderPos[e.r1], renderPos[e.oppA], renderPos[e.oppB], e.flipB);
					const float deg = std::abs(WrapAngleRad(curRad - e.restDihedralRad)) * kRadToDeg;
					sumJump += static_cast<double>(deg);
					maxJump = std::max(maxJump, deg);
				}
				out.seamMaxAngleJumpDeg = SafeFloat(maxJump);
				out.seamMeanAngleJumpDeg = SafeFloat(static_cast<float>(sumJump / static_cast<double>(pre.seamFacePairs.size())));
			}
			float maxSr = 1.0f;
			for (const auto& se : pre.pinSeamEdges) {
				if (se.restLen <= 1e-4f) continue;
				const float sr = ClothOffline::detail::Dist3(renderPos[se.rPin], renderPos[se.rFree]) / se.restLen;
				maxSr = std::max(maxSr, sr);
			}
			out.seamMaxStretchRatio = SafeFloat(maxSr, 1.0f);
		}

		// 8. Actionable suggestions
		auto addSug = [&](std::string severity, std::string code, std::string zone, float val, std::string action) {
			out.suggestions.push_back({ std::move(severity), std::move(code), std::move(zone), SafeFloat(val), std::move(action) });
		};

		if (out.crumpleSource == "solver_buckling" && out.crumpleScore >= 12.0f) {
			addSug(out.crumpleScore >= 35.0f ? "critical" : "warn", "CRUMPLE_SOLVER_BUCKLING", "cloth", out.crumpleScore,
				"Sim mesh is buckling; lower bendCompliance (stiffer bending) or increase substeps, or relax tight stretch/tether constraints.");
		} else if (out.crumpleSource == "proxy_upsample" && out.crumpleScore >= 12.0f) {
			addSug(out.crumpleScore >= 35.0f ? "critical" : "warn", "CRUMPLE_PROXY_AMPLIFICATION", "proxy", out.crumpleScore,
				"Render mesh creases exceed sim mesh; increase --proxy-target (e.g. 896 or 0 to disable) or inspect proxy bind distances.");
		} else if (out.crumpleSource == "collision_pinch" && out.crumpleScore >= 12.0f) {
			addSug(out.crumpleScore >= 35.0f ? "critical" : "warn", "CRUMPLE_COLLISION_PINCH", "colliders", out.crumpleScore,
				"Cloth pinched between body capsules and constraints; relax maxDistScale/tetherSlack or tune capsule radii.");
		}

		if (out.seamMaxAngleJumpDeg > 40.0f || out.seamMaxStretchRatio > 1.35f) {
			addSug(out.seamMaxAngleJumpDeg > 65.0f ? "critical" : "warn", "SEAM_KINK", "pin-seam", out.seamMaxAngleJumpDeg,
				"Sharp kink or overstretch along pin boundary; increase --seam-fade or feather mask weights over 2-3 edge rings.");
		}

		if (!out.bodyPenetrationByCapsule.empty()) {
			const auto& topCap = out.bodyPenetrationByCapsule.front();
			if (topCap.verts >= 8 || topCap.maxDepth > 0.30f) {
				addSug(topCap.maxDepth > 0.80f ? "critical" : "warn", "CAPSULE_HOTSPOT", topCap.label, topCap.maxDepth,
					"Persistent penetration into capsule '" + topCap.label + "'; increase capsule radius/colliderScale or backstopStrength.");
			}
		}

		if (out.layerClipPct > 3.0f || out.layerClipVerts >= 10) {
			std::string topZone = "all";
			uint32_t topCnt = 0;
			for (const auto& [z, cnt] : out.layerClipByZone) {
				if (cnt > topCnt) { topCnt = cnt; topZone = z; }
			}
			addSug(out.layerClipPct > 10.0f ? "critical" : "warn", "LAYER_CLIP_ZONE", topZone, out.layerClipPct,
				"Outer shell clipping behind inner shell in " + topZone + "; verify --layer-mode auto or increase signed separation.");
		}

		if (out.jitter.jitterVerts >= 10 || out.jitter.jitterSignFlipHz > 3.0f || out.speedClampVerts >= 5) {
			addSug(out.jitter.jitterVerts >= 40 ? "critical" : "warn", "JITTER_OSCILLATION", "sim", out.jitter.jitterSignFlipHz,
				"High-frequency oscillation detected; increase damping, increase substeps, or soften stretchCompliance.");
		}

		if (out.constraintFightVerts >= 5) {
			addSug(out.constraintFightVerts >= 20 ? "critical" : "warn", "CONSTRAINT_FIGHT", "colliders", static_cast<float>(out.constraintFightVerts),
				"Particles are simultaneously penetrating capsules and hitting maxDist/tether limits; increase maxDistScale or tetherSlack.");
		}

		{
			const float minSil = std::min({ out.silhouetteRatioTop, out.silhouetteRatioMid, out.silhouetteRatioHem });
			const float maxSil = std::max({ out.silhouetteRatioTop, out.silhouetteRatioMid, out.silhouetteRatioHem });
			if (minSil < 0.78f) {
				const char* z = (minSil == out.silhouetteRatioHem) ? "Hem" : ((minSil == out.silhouetteRatioMid) ? "Mid" : "Top");
				addSug("warn", "SILHOUETTE_DEFLATED", z, minSil,
					"Skirt silhouette collapsed inward in " + std::string(z) + " third; increase petticoatStrength/petticoatFullness or stiffness.");
			}
			if (maxSil > 1.35f) {
				const char* z = (maxSil == out.silhouetteRatioHem) ? "Hem" : ((maxSil == out.silhouetteRatioMid) ? "Mid" : "Top");
				addSug("warn", "SILHOUETTE_BALLOONED", z, maxSil,
					"Skirt silhouette ballooned outward in " + std::string(z) + " third; lower petticoatFullness/liftCoeff or tighten maxDistScale.");
			}
		}

		if (out.maxDistClampPct > 25.0f) {
			addSug("info", "MAXDIST_CHOKED", "cloth", out.maxDistClampPct,
				"Over 25% of free sim particles are clamped by maxDist; raise maxDistScale to restore natural sway.");
		}
		if (out.tetherClampPct > 25.0f) {
			addSug("info", "TETHER_TAUT", "cloth", out.tetherClampPct,
				"Over 25% of free sim particles are taut on LRA tethers; raise tetherSlack for freer stride/drape.");
		}

		return out;
	}

	// =========================================================================
	// Pre-Sim Static Authoring Lint (for `inspect`)
	// =========================================================================
	struct MaskLintResult
	{
		bool evaluated = false;
		uint32_t uvBleedVerts = 0;
		uint32_t steepMaskEdges = 0;
		uint32_t orphanFreeClusters = 0;
		uint32_t freeVerts = 0;
	};

	struct BindPosePenetrationResult
	{
		bool evaluated = false;
		uint32_t verts = 0;
		float maxDepth = 0.0f;
		std::vector<BodyCapsuleHit> byCapsule;
	};

	inline MaskLintResult ComputeMaskLint(
		const std::vector<ClothOffline::RenderRestVertexGPU>& verts,
		const std::vector<float2>& uvs,
		const std::vector<uint32_t>& triangles,
		const ClothOffline::UvMaskTexture& maskTex,
		float freeWeightThreshold = 0.05f)
	{
		MaskLintResult out{};
		if (!maskTex.IsValid() || verts.empty() || uvs.size() != verts.size())
			return out;
		out.evaluated = true;

		const uint32_t vc = static_cast<uint32_t>(verts.size());
		const uint32_t tc = static_cast<uint32_t>(triangles.size() / 3u);
		std::vector<float> rVals(vc, 0.0f);
		std::vector<uint8_t> isFree(vc, 0u);
		for (uint32_t vi = 0; vi < vc; ++vi) {
			rVals[vi] = maskTex.Sample(uvs[vi].x, uvs[vi].y).x;
			if (rVals[vi] >= freeWeightThreshold) {
				isFree[vi] = 1u;
				++out.freeVerts;
			}
		}

		// 1. UV seam bleed check (compare bilinear sample vs centroid-nudged UV sample)
		std::vector<uint8_t> bleedVert(vc, 0u);
		auto wrap01 = [](float v) -> float {
			float r = v - std::floor(v);
			return r < 0.0f ? r + 1.0f : r;
		};
		for (uint32_t t = 0; t < tc; ++t) {
			const uint32_t idx[3] = { triangles[t * 3 + 0], triangles[t * 3 + 1], triangles[t * 3 + 2] };
			if (idx[0] >= vc || idx[1] >= vc || idx[2] >= vc) continue;
			const float u[3] = { wrap01(uvs[idx[0]].x), wrap01(uvs[idx[1]].x), wrap01(uvs[idx[2]].x) };
			const float v[3] = { wrap01(uvs[idx[0]].y), wrap01(uvs[idx[1]].y), wrap01(uvs[idx[2]].y) };
			if (std::max({ std::abs(u[0] - u[1]), std::abs(u[1] - u[2]), std::abs(u[2] - u[0]) }) > 0.45f ||
				std::max({ std::abs(v[0] - v[1]), std::abs(v[1] - v[2]), std::abs(v[2] - v[0]) }) > 0.45f)
				continue;
			const float uC = (u[0] + u[1] + u[2]) / 3.0f;
			const float vC = (v[0] + v[1] + v[2]) / 3.0f;
			for (int k = 0; k < 3; ++k) {
				const float du = uC - u[k];
				const float dv = vC - v[k];
				const float pixDist = std::hypot(du * static_cast<float>(maskTex.width), dv * static_cast<float>(maskTex.height));
				if (pixDist < 0.25f) continue;
				const float frac = std::min(0.25f, 1.5f / pixDist);
				const float rNudge = maskTex.Sample(u[k] + frac * du, v[k] + frac * dv).x;
				if (std::abs(rVals[idx[k]] - rNudge) > 0.15f)
					bleedVert[idx[k]] = 1u;
			}
		}
		for (uint8_t b : bleedVert) {
			if (b) ++out.uvBleedVerts;
		}

		// 2. Steep mask edges & welded adjacency for orphan cluster check
		std::vector<uint32_t> vToW(vc, 0u);
		uint32_t wCnt = 0;
		{
			std::unordered_map<ClothOffline::detail::WeldKey, uint32_t, ClothOffline::detail::WeldKeyHash> wmap;
			wmap.reserve(vc);
			for (uint32_t vi = 0; vi < vc; ++vi) {
				const auto& p = verts[vi].PosBind;
				const ClothOffline::detail::WeldKey k{
					static_cast<int32_t>(std::lround(p.x * 100.0f)),
					static_cast<int32_t>(std::lround(p.y * 100.0f)),
					static_cast<int32_t>(std::lround(p.z * 100.0f))
				};
				auto [it, ins] = wmap.try_emplace(k, wCnt);
				if (ins) ++wCnt;
				vToW[vi] = it->second;
			}
		}

		std::vector<uint8_t> wFree(wCnt, 0u);
		for (uint32_t vi = 0; vi < vc; ++vi) {
			if (isFree[vi]) wFree[vToW[vi]] = 1u;
		}

		std::unordered_set<uint64_t> seenRenderEdge;
		std::vector<std::vector<uint32_t>> wAdj(wCnt);
		for (uint32_t t = 0; t < tc; ++t) {
			const uint32_t idx[3] = { triangles[t * 3 + 0], triangles[t * 3 + 1], triangles[t * 3 + 2] };
			if (idx[0] >= vc || idx[1] >= vc || idx[2] >= vc) continue;
			for (int e = 0; e < 3; ++e) {
				const uint32_t a = idx[e], b = idx[(e + 1) % 3];
				if (a != b && seenRenderEdge.insert(ClothOffline::detail::MakeEdgeKey(a, b)).second) {
					if (std::abs(rVals[a] - rVals[b]) > 0.45f)
						++out.steepMaskEdges;
				}
				const uint32_t wa = vToW[a], wb = vToW[b];
				if (wa != wb) {
					wAdj[wa].push_back(wb);
					wAdj[wb].push_back(wa);
				}
			}
		}

		// 3. Orphan free clusters (connected free welded verts with zero pinned neighbors)
		std::vector<uint8_t> visited(wCnt, 0u);
		std::vector<uint32_t> q;
		for (uint32_t w = 0; w < wCnt; ++w) {
			if (!wFree[w] || visited[w]) continue;
			visited[w] = 1u;
			q.clear();
			q.push_back(w);
			bool hasPinnedNeighbor = false;
			for (size_t qi = 0; qi < q.size(); ++qi) {
				const uint32_t cur = q[qi];
				for (uint32_t nb : wAdj[cur]) {
					if (!wFree[nb]) {
						hasPinnedNeighbor = true;
					} else if (!visited[nb]) {
						visited[nb] = 1u;
						q.push_back(nb);
					}
				}
			}
			if (!hasPinnedNeighbor)
				++out.orphanFreeClusters;
		}

		return out;
	}

	inline BindPosePenetrationResult ComputeBindPosePenetration(
		const std::vector<ClothOffline::RenderRestVertexGPU>& verts,
		const std::vector<uint8_t>& isFreeVert,
		const ClothOffline::ColliderRigState& colliders)
	{
		BindPosePenetrationResult out{};
		if (verts.empty() || colliders.capsuleCount == 0)
			return out;
		out.evaluated = true;

		std::vector<uint32_t> capHits(colliders.capsuleCount, 0u);
		std::vector<float> capMax(colliders.capsuleCount, 0.0f);
		std::vector<double> capSum(colliders.capsuleCount, 0.0);

		const uint32_t vc = static_cast<uint32_t>(verts.size());
		for (uint32_t vi = 0; vi < vc; ++vi) {
			if (vi < isFreeVert.size() && !isFreeVert[vi]) continue;
			const float3 p{ verts[vi].PosBind.x, verts[vi].PosBind.y, verts[vi].PosBind.z };
			float worst = 0.0f;
			for (uint32_t ci = 0; ci < colliders.capsuleCount; ++ci) {
				const float pen = CapsulePenetrationDepth(p, colliders.capsules[ci]);
				if (pen > 0.0f) {
					++capHits[ci];
					capMax[ci] = std::max(capMax[ci], pen);
					capSum[ci] += static_cast<double>(pen);
					worst = std::max(worst, pen);
				}
			}
			if (worst > 0.0f) {
				++out.verts;
				out.maxDepth = std::max(out.maxDepth, worst);
			}
		}

		for (uint32_t ci = 0; ci < colliders.capsuleCount; ++ci) {
			if (capHits[ci] == 0) continue;
			out.byCapsule.push_back({
				colliders.labels[ci],
				ColliderGroupToString(colliders.groups[ci]),
				capHits[ci],
				SafeFloat(capMax[ci]),
				SafeFloat(static_cast<float>(capSum[ci] / static_cast<double>(capHits[ci])))
			});
		}
		std::sort(out.byCapsule.begin(), out.byCapsule.end(),
			[](const BodyCapsuleHit& a, const BodyCapsuleHit& b) {
				if (a.verts != b.verts) return a.verts > b.verts;
				return a.maxDepth > b.maxDepth;
			});

		return out;
	}

	inline std::vector<DiagSuggestion> BuildInspectSuggestions(
		const MaskLintResult& maskLint,
		const BindPosePenetrationResult& bindPen)
	{
		std::vector<DiagSuggestion> sugs;
		if (maskLint.evaluated) {
			if (maskLint.steepMaskEdges > 0) {
				sugs.push_back({
					maskLint.steepMaskEdges > 50 ? "warn" : "info",
					"MASK_STEEP_EDGE", "uv-mask", static_cast<float>(maskLint.steepMaskEdges),
					"UV mask has edges with >0.45 R-channel jump; feather the cloth-to-pin gradient over 2-3 edge rings."
				});
			}
			if (maskLint.uvBleedVerts > 0) {
				sugs.push_back({
					maskLint.uvBleedVerts > 25 ? "warn" : "info",
					"UV_SEAM_BLEED", "uv-seams", static_cast<float>(maskLint.uvBleedVerts),
					"Bilinear mask sampling bleeds across UV island seams; dilate UV islands by 4-8px when painting masks."
				});
			}
			if (maskLint.orphanFreeClusters > 0) {
				sugs.push_back({
					"critical",
					"ORPHAN_FREE_CLUSTER", "topology", static_cast<float>(maskLint.orphanFreeClusters),
					"Disconnected free cloth island has zero pinned neighbors; anchor it or paint its R channel < 0.05."
				});
			}
		}
		if (bindPen.evaluated && bindPen.verts > 0) {
			const std::string zone = bindPen.byCapsule.empty() ? "body" : bindPen.byCapsule.front().label;
			sugs.push_back({
				bindPen.maxDepth > 0.50f ? "critical" : "warn",
				"BIND_POSE_PENETRATION", zone, bindPen.maxDepth,
				"Bind-pose cloth already intersects body capsule '" + zone + "'; adjust colliderScale or outfit bind clearance."
			});
		}
		return sugs;
	}

	// =========================================================================
	// UV Diagnostic Heatmap Rasterizer
	// =========================================================================
	inline void RenderDiagUvAtlas(
		uint32_t size,
		const std::vector<float2>& uvs,
		const std::vector<uint32_t>& tris,
		const std::vector<float>& vertBodyPenNorm,
		const std::vector<uint8_t>& vertLayerClip,
		const std::vector<float>& vertCrumple,
		const std::vector<float>& vertJitterNorm,
		std::vector<uint8_t>& outRgba,
		std::vector<uint8_t>& outPreviewRgba)
	{
		if (size < 64) size = 64;
		const size_t pixCount = static_cast<size_t>(size) * size;
		outRgba.assign(pixCount * 4u, 0u);
		outPreviewRgba.assign(pixCount * 4u, 255u);
		for (size_t i = 0; i < pixCount; ++i) {
			outPreviewRgba[i * 4 + 0] = 16;
			outPreviewRgba[i * 4 + 1] = 18;
			outPreviewRgba[i * 4 + 2] = 24;
			outPreviewRgba[i * 4 + 3] = 255;
		}

		const uint32_t vc = static_cast<uint32_t>(uvs.size());
		const uint32_t tc = static_cast<uint32_t>(tris.size() / 3u);
		auto wrap01 = [](float v) -> float {
			float r = v - std::floor(v);
			return r < 0.0f ? r + 1.0f : r;
		};

		auto rasterTri = [&](
			int x0, int y0, int x1, int y1, int x2, int y2,
			int clipX0, int clipY0, int clipX1, int clipY1,
			auto&& shadePixel) {
			const int minX = std::max(clipX0, std::min({ x0, x1, x2 }));
			const int maxX = std::min(clipX1 - 1, std::max({ x0, x1, x2 }));
			const int minY = std::max(clipY0, std::min({ y0, y1, y2 }));
			const int maxY = std::min(clipY1 - 1, std::max({ y0, y1, y2 }));
			const float area = static_cast<float>((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0));
			if (std::abs(area) < 0.5f) return;
			const float invA = 1.0f / area;
			for (int py = minY; py <= maxY; ++py) {
				for (int px = minX; px <= maxX; ++px) {
					const float w0 = static_cast<float>((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * invA;
					const float w1 = static_cast<float>((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * invA;
					const float w2 = 1.0f - w0 - w1;
					if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;
					shadePixel(px, py, std::clamp(w0, 0.0f, 1.0f), std::clamp(w1, 0.0f, 1.0f), std::clamp(w2, 0.0f, 1.0f));
				}
			}
		};

		auto drawLineBlend = [&](std::vector<uint8_t>& buf, int x0, int y0, int x1, int y1,
			int clipX0, int clipY0, int clipX1, int clipY1, uint8_t r, uint8_t g, uint8_t b, float alpha) {
			const int steps = std::max(std::abs(x1 - x0), std::abs(y1 - y0));
			if (steps == 0) return;
			for (int s = 0; s <= steps; ++s) {
				const float t = static_cast<float>(s) / static_cast<float>(steps);
				const int px = static_cast<int>(std::lround(x0 + (x1 - x0) * t));
				const int py = static_cast<int>(std::lround(y0 + (y1 - y0) * t));
				if (px < clipX0 || py < clipY0 || px >= clipX1 || py >= clipY1) continue;
				const size_t idx = (static_cast<size_t>(py) * size + static_cast<size_t>(px)) * 4u;
				buf[idx + 0] = static_cast<uint8_t>(std::clamp(buf[idx + 0] * (1.0f - alpha) + r * alpha, 0.0f, 255.0f));
				buf[idx + 1] = static_cast<uint8_t>(std::clamp(buf[idx + 1] * (1.0f - alpha) + g * alpha, 0.0f, 255.0f));
				buf[idx + 2] = static_cast<uint8_t>(std::clamp(buf[idx + 2] * (1.0f - alpha) + b * alpha, 0.0f, 255.0f));
			}
		};

		auto getSafe = [](const std::vector<float>& vec, uint32_t vi) -> float {
			return (vi < vec.size()) ? std::clamp(SafeFloat(vec[vi]), 0.0f, 1.0f) : 0.0f;
		};
		auto getClip = [](const std::vector<uint8_t>& vec, uint32_t vi) -> float {
			return (vi < vec.size() && vec[vi] != 0) ? 1.0f : 0.0f;
		};

		const int half = static_cast<int>(size / 2u);
		const int S = static_cast<int>(size);

		for (uint32_t t = 0; t < tc; ++t) {
			const uint32_t i0 = tris[t * 3 + 0];
			const uint32_t i1 = tris[t * 3 + 1];
			const uint32_t i2 = tris[t * 3 + 2];
			if (i0 >= vc || i1 >= vc || i2 >= vc) continue;

			const float u0 = wrap01(uvs[i0].x), v0 = wrap01(uvs[i0].y);
			const float u1 = wrap01(uvs[i1].x), v1 = wrap01(uvs[i1].y);
			const float u2 = wrap01(uvs[i2].x), v2 = wrap01(uvs[i2].y);
			if (std::max({ std::abs(u0 - u1), std::abs(u1 - u2), std::abs(u2 - u0) }) > 0.45f ||
				std::max({ std::abs(v0 - v1), std::abs(v1 - v2), std::abs(v2 - v0) }) > 0.45f)
				continue;

			const float r0 = getSafe(vertBodyPenNorm, i0), r1 = getSafe(vertBodyPenNorm, i1), r2 = getSafe(vertBodyPenNorm, i2);
			const float g0 = getClip(vertLayerClip, i0), g1 = getClip(vertLayerClip, i1), g2 = getClip(vertLayerClip, i2);
			const float b0 = getSafe(vertCrumple, i0), b1 = getSafe(vertCrumple, i1), b2 = getSafe(vertCrumple, i2);
			const float a0 = getSafe(vertJitterNorm, i0), a1 = getSafe(vertJitterNorm, i1), a2 = getSafe(vertJitterNorm, i2);

			// 1. Full-res packed RGBA data atlas: R=bodyPen/1.5, G=layerClip, B=crumple, A=jitter
			{
				const int x0 = static_cast<int>(u0 * (S - 1)), y0 = static_cast<int>(v0 * (S - 1));
				const int x1 = static_cast<int>(u1 * (S - 1)), y1 = static_cast<int>(v1 * (S - 1));
				const int x2 = static_cast<int>(u2 * (S - 1)), y2 = static_cast<int>(v2 * (S - 1));
				rasterTri(x0, y0, x1, y1, x2, y2, 0, 0, S, S, [&](int px, int py, float w0, float w1, float w2) {
					const size_t idx = (static_cast<size_t>(py) * size + static_cast<size_t>(px)) * 4u;
					outRgba[idx + 0] = static_cast<uint8_t>(std::clamp((w0 * r0 + w1 * r1 + w2 * r2) * 255.0f, 0.0f, 255.0f));
					outRgba[idx + 1] = static_cast<uint8_t>(std::clamp((w0 * g0 + w1 * g1 + w2 * g2) * 255.0f, 0.0f, 255.0f));
					outRgba[idx + 2] = static_cast<uint8_t>(std::clamp((w0 * b0 + w1 * b1 + w2 * b2) * 255.0f, 0.0f, 255.0f));
					outRgba[idx + 3] = static_cast<uint8_t>(std::clamp((w0 * a0 + w1 * a1 + w2 * a2) * 255.0f, 0.0f, 255.0f));
				});
			}

			// 2. 2x2 tinted preview panels
			const int qx0 = static_cast<int>(u0 * (half - 1)), qy0 = static_cast<int>(v0 * (half - 1));
			const int qx1 = static_cast<int>(u1 * (half - 1)), qy1 = static_cast<int>(v1 * (half - 1));
			const int qx2 = static_cast<int>(u2 * (half - 1)), qy2 = static_cast<int>(v2 * (half - 1));

			// TL: BodyPen Red
			rasterTri(qx0, qy0, qx1, qy1, qx2, qy2, 0, 0, half, half, [&](int px, int py, float w0, float w1, float w2) {
				const float val = std::clamp(w0 * r0 + w1 * r1 + w2 * r2, 0.0f, 1.0f);
				const size_t idx = (static_cast<size_t>(py) * size + static_cast<size_t>(px)) * 4u;
				outPreviewRgba[idx + 0] = static_cast<uint8_t>(std::lerp(42.0f, 255.0f, val));
				outPreviewRgba[idx + 1] = static_cast<uint8_t>(std::lerp(48.0f, 36.0f, val));
				outPreviewRgba[idx + 2] = static_cast<uint8_t>(std::lerp(64.0f, 36.0f, val));
			});
			// TR: LayerClip Orange
			rasterTri(half + qx0, qy0, half + qx1, qy1, half + qx2, qy2, half, 0, S, half, [&](int px, int py, float w0, float w1, float w2) {
				const float val = std::clamp(w0 * g0 + w1 * g1 + w2 * g2, 0.0f, 1.0f);
				const size_t idx = (static_cast<size_t>(py) * size + static_cast<size_t>(px)) * 4u;
				outPreviewRgba[idx + 0] = static_cast<uint8_t>(std::lerp(42.0f, 255.0f, val));
				outPreviewRgba[idx + 1] = static_cast<uint8_t>(std::lerp(48.0f, 148.0f, val));
				outPreviewRgba[idx + 2] = static_cast<uint8_t>(std::lerp(64.0f, 24.0f, val));
			});
			// BL: Crumple Cyan -> Magenta
			rasterTri(qx0, half + qy0, qx1, half + qy1, qx2, half + qy2, 0, half, half, S, [&](int px, int py, float w0, float w1, float w2) {
				const float val = std::clamp(w0 * b0 + w1 * b1 + w2 * b2, 0.0f, 1.0f);
				const size_t idx = (static_cast<size_t>(py) * size + static_cast<size_t>(px)) * 4u;
				if (val < 0.05f) {
					outPreviewRgba[idx + 0] = 36; outPreviewRgba[idx + 1] = 52; outPreviewRgba[idx + 2] = 74;
				} else if (val < 0.5f) {
					const float k = val / 0.5f;
					outPreviewRgba[idx + 0] = static_cast<uint8_t>(std::lerp(30.0f, 36.0f, k));
					outPreviewRgba[idx + 1] = static_cast<uint8_t>(std::lerp(90.0f, 220.0f, k));
					outPreviewRgba[idx + 2] = static_cast<uint8_t>(std::lerp(130.0f, 245.0f, k));
				} else {
					const float k = (val - 0.5f) / 0.5f;
					outPreviewRgba[idx + 0] = static_cast<uint8_t>(std::lerp(36.0f, 250.0f, k));
					outPreviewRgba[idx + 1] = static_cast<uint8_t>(std::lerp(220.0f, 40.0f, k));
					outPreviewRgba[idx + 2] = static_cast<uint8_t>(std::lerp(245.0f, 210.0f, k));
				}
			});
			// BR: Jitter Yellow
			rasterTri(half + qx0, half + qy0, half + qx1, half + qy1, half + qx2, half + qy2, half, half, S, S, [&](int px, int py, float w0, float w1, float w2) {
				const float val = std::clamp(w0 * a0 + w1 * a1 + w2 * a2, 0.0f, 1.0f);
				const size_t idx = (static_cast<size_t>(py) * size + static_cast<size_t>(px)) * 4u;
				outPreviewRgba[idx + 0] = static_cast<uint8_t>(std::lerp(42.0f, 255.0f, val));
				outPreviewRgba[idx + 1] = static_cast<uint8_t>(std::lerp(48.0f, 230.0f, val));
				outPreviewRgba[idx + 2] = static_cast<uint8_t>(std::lerp(64.0f, 36.0f, val));
			});
		}

		// Subtle UV wireframe overlay on all 4 preview panels
		for (uint32_t t = 0; t < tc; ++t) {
			const uint32_t i0 = tris[t * 3 + 0];
			const uint32_t i1 = tris[t * 3 + 1];
			const uint32_t i2 = tris[t * 3 + 2];
			if (i0 >= vc || i1 >= vc || i2 >= vc) continue;
			const float u0 = wrap01(uvs[i0].x), v0 = wrap01(uvs[i0].y);
			const float u1 = wrap01(uvs[i1].x), v1 = wrap01(uvs[i1].y);
			const float u2 = wrap01(uvs[i2].x), v2 = wrap01(uvs[i2].y);
			if (std::max({ std::abs(u0 - u1), std::abs(u1 - u2), std::abs(u2 - u0) }) > 0.45f ||
				std::max({ std::abs(v0 - v1), std::abs(v1 - v2), std::abs(v2 - v0) }) > 0.45f)
				continue;

			const int qx0 = static_cast<int>(u0 * (half - 1)), qy0 = static_cast<int>(v0 * (half - 1));
			const int qx1 = static_cast<int>(u1 * (half - 1)), qy1 = static_cast<int>(v1 * (half - 1));
			const int qx2 = static_cast<int>(u2 * (half - 1)), qy2 = static_cast<int>(v2 * (half - 1));
			const int ox[4] = { 0, half, 0, half };
			const int oy[4] = { 0, 0, half, half };
			for (int q = 0; q < 4; ++q) {
				const int cx0 = ox[q], cy0 = oy[q], cx1 = ox[q] + half, cy1 = oy[q] + half;
				drawLineBlend(outPreviewRgba, cx0 + qx0, cy0 + qy0, cx0 + qx1, cy0 + qy1, cx0, cy0, cx1, cy1, 225, 232, 245, 0.16f);
				drawLineBlend(outPreviewRgba, cx0 + qx1, cy0 + qy1, cx0 + qx2, cy0 + qy2, cx0, cy0, cx1, cy1, 225, 232, 245, 0.16f);
				drawLineBlend(outPreviewRgba, cx0 + qx2, cy0 + qy2, cx0 + qx0, cy0 + qy0, cx0, cy0, cx1, cy1, 225, 232, 245, 0.16f);
			}
		}

		// Dark border dividers between the 4 quadrants
		auto fillDark = [&](int x0, int y0, int x1, int y1) {
			const int cx0 = std::max(0, x0), cy0 = std::max(0, y0);
			const int cx1 = std::min(S, x1), cy1 = std::min(S, y1);
			for (int y = cy0; y < cy1; ++y) {
				for (int x = cx0; x < cx1; ++x) {
					const size_t idx = (static_cast<size_t>(y) * size + static_cast<size_t>(x)) * 4u;
					outPreviewRgba[idx + 0] = 8;
					outPreviewRgba[idx + 1] = 10;
					outPreviewRgba[idx + 2] = 14;
				}
			}
		};
		fillDark(half - 2, 0, half + 2, S);
		fillDark(0, half - 2, S, half + 2);
		fillDark(0, 0, S, 2);
		fillDark(0, S - 2, S, S);
		fillDark(0, 0, 2, S);
		fillDark(S - 2, 0, S, S);
	}

	// =========================================================================
	// Self-Collision Diagnostics (Tri-Tri Intersection + Proximity)
	// =========================================================================
	struct SelfCollisionMetrics
	{
		uint32_t selfIntersectTris = 0;
		uint32_t totalParticipatingTris = 0;
		float selfIntersectTriPct = 0.0f;
		uint32_t selfProximityVerts = 0;
		uint32_t totalFreeParticipatingVerts = 0;
		float selfProximityPct = 0.0f;
		float maskActivePct = 0.0f;
		std::vector<float> perSimIntersectHit;  // 0..1 per sim particle for viewport highlighting
	};

	namespace sc_detail
	{
		inline bool SegmentIntersectsTriangleMT(
			const float3& p0, const float3& p1,
			const float3& a, const float3& b, const float3& c)
		{
			const float3 dir = ClothOffline::detail::Sub3(p1, p0);
			const float3 e1 = ClothOffline::detail::Sub3(b, a);
			const float3 e2 = ClothOffline::detail::Sub3(c, a);
			const float3 pvec = ClothOffline::detail::Cross3(dir, e2);
			const float det = ClothOffline::detail::Dot3(e1, pvec);
			if (std::abs(det) < 1e-8f)
				return false;
			const float invDet = 1.0f / det;
			const float3 tvec = ClothOffline::detail::Sub3(p0, a);
			const float u = ClothOffline::detail::Dot3(tvec, pvec) * invDet;
			if (u <= 0.002f || u >= 0.998f)
				return false;
			const float3 qvec = ClothOffline::detail::Cross3(tvec, e1);
			const float v = ClothOffline::detail::Dot3(dir, qvec) * invDet;
			if (v <= 0.002f || (u + v) >= 0.998f)
				return false;
			const float t = ClothOffline::detail::Dot3(e2, qvec) * invDet;
			return (t > 0.002f && t < 0.998f);
		}

		inline bool TrianglesProperlyIntersect(
			const float3& a0, const float3& a1, const float3& a2,
			const float3& b0, const float3& b1, const float3& b2)
		{
			if (SegmentIntersectsTriangleMT(a0, a1, b0, b1, b2) ||
				SegmentIntersectsTriangleMT(a1, a2, b0, b1, b2) ||
				SegmentIntersectsTriangleMT(a2, a0, b0, b1, b2) ||
				SegmentIntersectsTriangleMT(b0, b1, a0, a1, a2) ||
				SegmentIntersectsTriangleMT(b1, b2, a0, a1, a2) ||
				SegmentIntersectsTriangleMT(b2, b0, a0, a1, a2)) {
				return true;
			}
			return false;
		}
	}

	inline SelfCollisionMetrics ComputeSelfCollisionMetrics(
		const ClothOffline::CookedOfflineResult& cooked,
		const std::vector<ClothOffline::SimParticleStateGPU>& particles,
		float thickness)
	{
		SelfCollisionMetrics out{};
		const uint32_t simCount = cooked.activeSimCount;
		const uint32_t triCount = static_cast<uint32_t>(cooked.clothTriangles.size());
		out.perSimIntersectHit.assign(simCount, 0.0f);
		out.maskActivePct = cooked.selfColMaskActivePct;
		if (simCount == 0 || triCount == 0 || particles.size() < simCount)
			return out;

		const bool hasSc = (cooked.selfColData.size() >= simCount);
		auto scW = [&](uint32_t i) { return hasSc ? cooked.selfColData[i].x : 1.0f; };
		auto scShell = [&](uint32_t i) { return hasSc ? cooked.selfColData[i].z : 0.0f; };

		std::vector<float3> curP(simCount), bindP(simCount);
		std::vector<uint8_t> isFree(simCount, 0u);
		for (uint32_t i = 0; i < simCount; ++i) {
			curP[i] = { particles[i].Pos.x, particles[i].Pos.y, particles[i].Pos.z };
			bindP[i] = { cooked.simParticles[i].PosBind.x, cooked.simParticles[i].PosBind.y, cooked.simParticles[i].PosBind.z };
			isFree[i] = (cooked.simParticles[i].PosBind.w > 0.0f && IsFinite3(curP[i])) ? 1u : 0u;
		}

		// 1. Triangle-triangle intersection check (excluding vertex-sharing & bind-pose intersecting/adjacent pairs)
		struct TriBox { float3 mn, mx; uint32_t idx; uint8_t participates; uint8_t anyFree; };
		std::vector<TriBox> boxes;
		boxes.reserve(triCount);
		float cellSize = std::clamp(cooked.selfColCellSize, 3.0f, 12.0f);
		for (uint32_t t = 0; t < triCount; ++t) {
			const auto& tr = cooked.clothTriangles[t];
			if (tr.V0 >= simCount || tr.V1 >= simCount || tr.V2 >= simCount) continue;
			const bool anyFree = (isFree[tr.V0] || isFree[tr.V1] || isFree[tr.V2]);
			const bool participates = (scW(tr.V0) > 0.01f || scW(tr.V1) > 0.01f || scW(tr.V2) > 0.01f);
			if (!participates) continue;
			if (anyFree) ++out.totalParticipatingTris;
			const float3& a = curP[tr.V0];
			const float3& b = curP[tr.V1];
			const float3& c = curP[tr.V2];
			if (!IsFinite3(a) || !IsFinite3(b) || !IsFinite3(c)) continue;
			float3 mn{ std::min({ a.x, b.x, c.x }), std::min({ a.y, b.y, c.y }), std::min({ a.z, b.z, c.z }) };
			float3 mx{ std::max({ a.x, b.x, c.x }), std::max({ a.y, b.y, c.y }), std::max({ a.z, b.z, c.z }) };
			boxes.push_back({ mn, mx, t, 1u, static_cast<uint8_t>(anyFree ? 1u : 0u) });
		}

		std::unordered_map<ClothOffline::detail::WeldKey, std::vector<uint32_t>, ClothOffline::detail::WeldKeyHash> triGrid;
		triGrid.reserve(boxes.size() * 2u);
		const float invCell = 1.0f / cellSize;
		for (uint32_t bi = 0; bi < static_cast<uint32_t>(boxes.size()); ++bi) {
			const auto& bx = boxes[bi];
			const int32_t x0 = static_cast<int32_t>(std::floor(bx.mn.x * invCell));
			const int32_t y0 = static_cast<int32_t>(std::floor(bx.mn.y * invCell));
			const int32_t z0 = static_cast<int32_t>(std::floor(bx.mn.z * invCell));
			const int32_t x1 = static_cast<int32_t>(std::floor(bx.mx.x * invCell));
			const int32_t y1 = static_cast<int32_t>(std::floor(bx.mx.y * invCell));
			const int32_t z1 = static_cast<int32_t>(std::floor(bx.mx.z * invCell));
			// Cap spans on pathological huge triangles to avoid O(N) cell blowup
			if ((x1 - x0) > 6 || (y1 - y0) > 6 || (z1 - z0) > 6) continue;
			for (int32_t gz = z0; gz <= z1; ++gz)
				for (int32_t gy = y0; gy <= y1; ++gy)
					for (int32_t gx = x0; gx <= x1; ++gx)
						triGrid[{ gx, gy, gz }].push_back(bi);
		}

		std::unordered_set<uint64_t> testedPairs;
		std::vector<uint8_t> triHit(triCount, 0u);
		testedPairs.reserve(boxes.size() * 4u);
		for (const auto& [key, bucket] : triGrid) {
			for (size_t i = 0; i < bucket.size(); ++i) {
				const auto& bA = boxes[bucket[i]];
				const auto& tA = cooked.clothTriangles[bA.idx];
				for (size_t j = i + 1; j < bucket.size(); ++j) {
					const auto& bB = boxes[bucket[j]];
					if (!bA.anyFree && !bB.anyFree) continue;
					if (bA.mx.x < bB.mn.x || bB.mx.x < bA.mn.x ||
						bA.mx.y < bB.mn.y || bB.mx.y < bA.mn.y ||
						bA.mx.z < bB.mn.z || bB.mx.z < bA.mn.z)
						continue;
					const uint32_t lo = std::min(bA.idx, bB.idx);
					const uint32_t hi = std::max(bA.idx, bB.idx);
					const uint64_t pKey = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
					if (!testedPairs.insert(pKey).second) continue;

					const auto& tB = cooked.clothTriangles[bB.idx];
					if (tA.V0 == tB.V0 || tA.V0 == tB.V1 || tA.V0 == tB.V2 ||
						tA.V1 == tB.V0 || tA.V1 == tB.V1 || tA.V1 == tB.V2 ||
						tA.V2 == tB.V0 || tA.V2 == tB.V1 || tA.V2 == tB.V2)
						continue;

					// Exclude pairs that were already intersecting at bind pose (authored overlapping trims)
					if (!sc_detail::TrianglesProperlyIntersect(
						curP[tA.V0], curP[tA.V1], curP[tA.V2],
						curP[tB.V0], curP[tB.V1], curP[tB.V2]))
						continue;
					if (sc_detail::TrianglesProperlyIntersect(
						bindP[tA.V0], bindP[tA.V1], bindP[tA.V2],
						bindP[tB.V0], bindP[tB.V1], bindP[tB.V2]))
						continue;

					triHit[bA.idx] = 1u;
					triHit[bB.idx] = 1u;
					out.perSimIntersectHit[tA.V0] = 1.0f;
					out.perSimIntersectHit[tA.V1] = 1.0f;
					out.perSimIntersectHit[tA.V2] = 1.0f;
					out.perSimIntersectHit[tB.V0] = 1.0f;
					out.perSimIntersectHit[tB.V1] = 1.0f;
					out.perSimIntersectHit[tB.V2] = 1.0f;
				}
			}
		}
		for (uint32_t t = 0; t < triCount; ++t) {
			if (triHit[t]) ++out.selfIntersectTris;
		}
		out.selfIntersectTriPct = out.totalParticipatingTris > 0
			? SafeFloat(100.0f * static_cast<float>(out.selfIntersectTris) / static_cast<float>(out.totalParticipatingTris))
			: 0.0f;

		// 2. Self-proximity / wadding check (free participating particles within 1.8 * thickness)
		const float effThk = std::max(thickness, 0.35f);
		const float proxDist = 1.8f * effThk;
		const float proxDistSq = proxDist * proxDist;
		const float bindSkipDist = std::max(2.8f * effThk, 2.5f);
		const float pCell = std::max(proxDist, 2.0f);
		const float invPCell = 1.0f / pCell;
		std::unordered_map<ClothOffline::detail::WeldKey, std::vector<uint32_t>, ClothOffline::detail::WeldKeyHash> pGrid;
		pGrid.reserve(simCount * 2u);
		for (uint32_t i = 0; i < simCount; ++i) {
			if (!IsFinite3(curP[i]) || scW(i) <= 0.05f) continue;
			pGrid[{
				static_cast<int32_t>(std::floor(curP[i].x * invPCell)),
				static_cast<int32_t>(std::floor(curP[i].y * invPCell)),
				static_cast<int32_t>(std::floor(curP[i].z * invPCell))
			}].push_back(i);
		}
		for (uint32_t i = 0; i < simCount; ++i) {
			if (!isFree[i] || scW(i) <= 0.05f) continue;
			++out.totalFreeParticipatingVerts;
			const int32_t cx = static_cast<int32_t>(std::floor(curP[i].x * invPCell));
			const int32_t cy = static_cast<int32_t>(std::floor(curP[i].y * invPCell));
			const int32_t cz = static_cast<int32_t>(std::floor(curP[i].z * invPCell));
			bool tooClose = false;
			for (int32_t dz = -1; dz <= 1 && !tooClose; ++dz) {
				for (int32_t dy = -1; dy <= 1 && !tooClose; ++dy) {
					for (int32_t dx = -1; dx <= 1 && !tooClose; ++dx) {
						auto git = pGrid.find({ cx + dx, cy + dy, cz + dz });
						if (git == pGrid.end()) continue;
						for (uint32_t j : git->second) {
							if (j == i) continue;
							const float d2 = ClothOffline::detail::LenSq3(ClothOffline::detail::Sub3(curP[i], curP[j]));
							if (d2 >= proxDistSq) continue;
							const float bd = ClothOffline::detail::Dist3(bindP[i], bindP[j]);
							const bool sameSh = (std::abs(scShell(i) - scShell(j)) < 0.5f);
							if (sameSh && bd < bindSkipDist) continue;
							if (!sameSh && bd < std::max(0.8f * proxDist, 0.35f)) continue;
							tooClose = true;
							break;
						}
					}
				}
			}
			if (tooClose) ++out.selfProximityVerts;
		}
		out.selfProximityPct = out.totalFreeParticipatingVerts > 0
			? SafeFloat(100.0f * static_cast<float>(out.selfProximityVerts) / static_cast<float>(out.totalFreeParticipatingVerts))
			: 0.0f;

		return out;
	}

	// =========================================================================
	// JSON Serialization Helpers
	// =========================================================================
	inline nlohmann::json SuggestionsToJson(const std::vector<DiagSuggestion>& sugs)
	{
		nlohmann::json arr = nlohmann::json::array();
		for (const auto& s : sugs) {
			arr.push_back({
				{ "severity", s.severity },
				{ "code", s.code },
				{ "zone", s.zone },
				{ "value", s.value },
				{ "action", s.action }
			});
		}
		return arr;
	}

	inline nlohmann::json CapsuleHitsToJson(const std::vector<BodyCapsuleHit>& hits)
	{
		nlohmann::json arr = nlohmann::json::array();
		for (const auto& h : hits) {
			arr.push_back({
				{ "label", h.label },
				{ "group", h.group },
				{ "verts", h.verts },
				{ "maxDepth", h.maxDepth },
				{ "meanDepth", h.meanDepth }
			});
		}
		return arr;
	}
}
