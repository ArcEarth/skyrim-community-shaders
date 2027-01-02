#pragma once

#include "NifReader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ClothOffline
{
	using float2 = Nif::float2;
	using float3 = Nif::float3;
	using float4 = Nif::float4;

	inline constexpr uint32_t kInvalidSimIndex = 0xFFFFFFFFu;
	inline constexpr uint32_t kMaxBodyCapsules = 32u;
	inline constexpr uint32_t kMaxEnvPlanes = 6u;
	inline constexpr uint32_t kMaxForceFields = 4u;
	inline constexpr uint32_t kFusedMaxParticles = 1024u;
	inline constexpr float kSkyrimGravityUnits = 686.7f;
	inline constexpr float kMaxInertiaStepUnits = 12.0f;
	inline constexpr float kMaxClothSpeedUnits = 900.0f;

	// =========================================================================
	// Exact GPU Struct Mirrors (validated by static_assert against ClothCommon.hlsli)
	// =========================================================================
	struct alignas(16) SimRestParticleGPU
	{
		float4 PosBind;
		float4 NormalBind;
		float4 TetherData;
		float4 BoneWeights;
		uint32_t BoneIndices[4];
		uint32_t TetherAnchor;
		uint32_t RefNeighborIdx;
		uint32_t ProxyAdjOffset;
		uint32_t ProxyAdjCount;
	};
	static_assert(sizeof(SimRestParticleGPU) == 96);

	struct alignas(16) ProxyVertexFrameGPU
	{
		float4 SmoothNormal;
		float4 DeformQuat;
		float4 PrevDeformQuat;
	};
	static_assert(sizeof(ProxyVertexFrameGPU) == 48);

	struct alignas(16) RenderRestVertexGPU
	{
		float4 PosBind;
		float4 NormalBind;
		float4 BitangentBind;
		float4 TangentExtra;
		float4 BoneWeights;
		uint32_t BoneIndices[4];
		uint32_t ActiveSimIdx;
		uint32_t TriListOffset;
		uint32_t TriListCount;
		uint32_t Pad0;
		float4 ProxyBary;
	};
	static_assert(sizeof(RenderRestVertexGPU) == 128);

	struct alignas(16) EdgeConstraintGPU
	{
		uint32_t V0;
		uint32_t V1;
		float RestLength;
		float ComplianceScale;
	};
	static_assert(sizeof(EdgeConstraintGPU) == 16);

	struct alignas(16) SimTriangleGPU
	{
		uint32_t V0;
		uint32_t V1;
		uint32_t V2;
		uint32_t Pad0;
	};
	static_assert(sizeof(SimTriangleGPU) == 16);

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

	struct alignas(16) SimParticleStateGPU
	{
		float4 Pos;
		float4 PrevSubPos;
		float4 Vel;
		float4 LastFramePos;
		float4 TargetPos;
		float4 PrevTargetPos;
		float4 TargetNormal;
	};
	static_assert(sizeof(SimParticleStateGPU) == 112);

	struct alignas(16) OutputVertexGPU
	{
		float4 PosLocal;
		float4 PrevPosLocal;
		float4 NormalLocal;
		float4 BitangentLocal;
		float4 TangentLocal;
	};
	static_assert(sizeof(OutputVertexGPU) == 80);

	struct alignas(16) TaperedCapsuleGPU
	{
		float4 P0Radius0;
		float4 P1Radius1;
	};
	static_assert(sizeof(TaperedCapsuleGPU) == 32);

	struct alignas(16) SimFrameCB
	{
		float4 DeltaRootLocal[3];
		float4 GravityLocal;
		float4 WindLocal;
		float4 SolverParams0;
		float4 SolverParams1;
		float4 CollideParams;
		float4 FloorAndTime;
		uint32_t Counts[4];
		uint32_t Flags[4];
		float4 FusedParams;
		uint32_t BatchCounts[4];
		uint32_t BoneSlice[4];
		TaperedCapsuleGPU Capsules[kMaxBodyCapsules];
		float4 WaterParams;
		float4 EnvPlanes[kMaxEnvPlanes];
		float4 ClothForcePosRadius[kMaxForceFields];
		float4 ClothForceDirStrength[kMaxForceFields];
		TaperedCapsuleGPU ClothPetticoatCapsules[2]{};
		float4 ClothPetticoatParams{ 0.0f, 0.0f, 0.0f, 0.0f };
		float4 ClothBodyCenter{ 0.0f, 0.0f, 0.0f, 0.0f };
		float4 ClothSelfColParams{ 0.0f, 0.0f, 0.0f, 0.0f };
		uint32_t ClothSelfColCounts[4]{ 0u, 0u, 1u, 0u };
		uint32_t OutputSlice[4]{ 0u, 0u, 0u, 0u };
	};
	static_assert(sizeof(SimFrameCB) == 1632);
	static_assert(sizeof(SimFrameCB) % 16 == 0);

	// =========================================================================
	// Config & Enums
	// =========================================================================
	enum class PinMode : uint8_t
	{
		AutoBones = 0,
		Mask = 1,
		MaskAndBones = 2,
		TopZ = 3,
		PinBones = 4,
		SmpXml = 5
	};

	enum class LayerCouplingMode : uint8_t
	{
		AutoUnifiedProxy = 0,
		SignedSeparation = 1,
		Independent = 2
	};

	enum class SelfCollisionMode : uint8_t
	{
		Off = 0,
		PointPoint = 1,
		PointTriangle = 2
	};

	enum class ColliderGroup : uint8_t
	{
		Torso = 0,
		Leg = 1,
		Arm = 2,
		Head = 3,
		Gear = 4
	};

	enum class OffsetFrame : uint8_t
	{
		ActorRoot = 0,
		Pelvis = 1,
		Torso = 2
	};

	struct MaterialPreset
	{
		std::string name = "wool_cape";
		float stretchCompliance = 0.00001f;
		float bendCompliance = 0.008f;
		float damping = 0.8f;
		float inertiaScale = 0.85f;
		float dragCoeff = 2.4f;
		float liftCoeff = 1.8f;
		float animDrive = 0.0f;
		float friction = 0.25f;
		float gravityScale = 1.0f;
		float windScale = 1.0f;
		float maxDistScale = 1.80f;
		float tetherSlack = 0.08f;
		float backstopStrength = 0.0f;
		bool doubleShellCoupling = true;
		LayerCouplingMode layerCouplingMode = LayerCouplingMode::AutoUnifiedProxy;
		float petticoatStrength = 0.0f;
		float petticoatFullness = 1.0f;
	};

	struct UvMaskTexture
	{
		uint32_t width = 0;
		uint32_t height = 0;
		std::vector<uint8_t> rgba;

		bool IsValid() const { return width > 0 && height > 0 && rgba.size() >= static_cast<size_t>(width) * height * 4; }

		float4 Sample(float a_u, float a_v) const
		{
			if (!IsValid())
				return { 1.0f, 0.5f, 0.5f, 1.0f };

			float u = a_u - std::floor(a_u);
			float v = a_v - std::floor(a_v);
			if (u < 0.0f) u += 1.0f;
			if (v < 0.0f) v += 1.0f;

			const float fx = u * static_cast<float>(width) - 0.5f;
			const float fy = v * static_cast<float>(height) - 0.5f;
			const int x0 = static_cast<int>(std::floor(fx));
			const int y0 = static_cast<int>(std::floor(fy));
			const float tx = fx - static_cast<float>(x0);
			const float ty = fy - static_cast<float>(y0);

			auto wrapCoord = [](int c, uint32_t dim) -> uint32_t {
				const int d = static_cast<int>(dim);
				int r = c % d;
				if (r < 0) r += d;
				return static_cast<uint32_t>(r);
			};

			const uint32_t ix0 = wrapCoord(x0, width);
			const uint32_t ix1 = wrapCoord(x0 + 1, width);
			const uint32_t iy0 = wrapCoord(y0, height);
			const uint32_t iy1 = wrapCoord(y0 + 1, height);

			auto fetch = [&](uint32_t x, uint32_t y) -> float4 {
				const size_t base = (static_cast<size_t>(y) * width + x) * 4;
				constexpr float kInv255 = 1.0f / 255.0f;
				return {
					rgba[base + 0] * kInv255,
					rgba[base + 1] * kInv255,
					rgba[base + 2] * kInv255,
					rgba[base + 3] * kInv255
				};
			};

			const float4 c00 = fetch(ix0, iy0);
			const float4 c10 = fetch(ix1, iy0);
			const float4 c01 = fetch(ix0, iy1);
			const float4 c11 = fetch(ix1, iy1);

			const float w00 = (1.0f - tx) * (1.0f - ty);
			const float w10 = tx * (1.0f - ty);
			const float w01 = (1.0f - tx) * ty;
			const float w11 = tx * ty;

			return {
				c00.x * w00 + c10.x * w10 + c01.x * w01 + c11.x * w11,
				c00.y * w00 + c10.y * w10 + c01.y * w01 + c11.y * w11,
				c00.z * w00 + c10.z * w10 + c01.z * w01 + c11.z * w11,
				c00.w * w00 + c10.w * w10 + c01.w * w01 + c11.w * w11
			};
		}
	};

	struct CapsuleSpecDef
	{
		std::string label;
		std::string boneA;
		std::string boneB;
		float radiusA = 5.0f;
		float radiusB = 5.0f;
		float3 offsetA{};
		float3 offsetB{};
		ColliderGroup group = ColliderGroup::Torso;
		bool requireAttached = false;
		bool autoFitAttachment = false;
	};

	struct ColliderRigDef
	{
		std::string name;
		float floorOffset = 3.5f;
		std::vector<CapsuleSpecDef> capsules;
	};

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

	struct ColorBatch
	{
		uint32_t offset = 0;
		uint32_t count = 0;
	};

	struct CookConfig
	{
		MaterialPreset material{};
		UvMaskTexture maskTexture{};
		bool hasMask = false;
		UvMaskTexture selfColMaskTexture{};
		bool hasSelfColMask = false;
		float selfColSeamFade = 4.0f;
		std::vector<std::string> extraClothBones;
		std::vector<std::string> pinBones;
		std::vector<std::string> smpDynamicBones;
		PinMode pinMode = PinMode::AutoBones;
		LayerCouplingMode layerCouplingMode = LayerCouplingMode::AutoUnifiedProxy;
		bool requireClothBones = false;
		bool doubleShellCoupling = true;
		bool enableProxyMesh = true;
		uint32_t proxyTargetParticles = 640;
		float freeWeightThreshold = 0.05f;
		float pinBoneThreshold = 0.20f;
		uint32_t minClusterSize = 12;
		float maxDistanceGeodesicScale = 1.50f;
		float tetherGeodesicScale = 1.08f;
		float backstopDepthScale = 1.0f;
	};

	struct ShellInspectInfo
	{
		uint32_t id = 0;
		uint32_t triCount = 0;
		float area = 0.0f;
		float zMin = 0.0f;
		float zMax = 0.0f;
		float outwardScore = 0.0f;
		float2 uvMin{ 0.0f, 0.0f };
		float2 uvMax{ 0.0f, 0.0f };
		float uvOverlapPct = 0.0f;
		bool isLikelyLining = false;
	};

	struct CookedOfflineResult
	{
		bool ok = false;
		std::string error;

		uint32_t renderVertexCount = 0;
		uint32_t activeRenderVertexCount = 0;
		uint32_t weldedVertexCount = 0;
		uint32_t activeSimCount = 0;
		uint32_t freeSimCount = 0;
		uint32_t pinnedSimCount = 0;
		uint32_t originalSimCount = 0;
		uint32_t triangleCount = 0;
		uint32_t clothTriangleCount = 0;
		uint32_t boneCount = 0;
		bool usedUvMask = false;
		bool usedProxyMesh = false;
		bool usedSelfColMask = false;
		float selfColCellSize = 4.0f;
		float selfColMaskActivePct = 0.0f;

		uint32_t stretchConstraintCount = 0;
		uint32_t thicknessConstraintCount = 0;
		uint32_t bendConstraintCount = 0;
		uint32_t shellCount = 1;
		uint32_t collapsedSlaveShellCount = 0;
		uint32_t signedLayerConstraintCount = 0;
		PetticoatProfile petticoat{};

		std::vector<SimRestParticleGPU> simParticles;
		std::vector<RenderRestVertexGPU> renderVerts;
		std::vector<uint32_t> activeRenderIndices;
		std::vector<EdgeConstraintGPU> stretchConstraints;
		std::vector<ColorBatch> stretchBatches;
		std::vector<EdgeConstraintGPU> bendConstraints;
		std::vector<ColorBatch> bendBatches;
		std::vector<SimTriangleGPU> clothTriangles;
		std::vector<uint32_t> flatRenderAdjTris;
		std::vector<uint32_t> flatProxyAdjTris;
		std::vector<SignedLayerConstraintGPU> signedLayerConstraints;
		std::vector<float4> selfColData;  // x = selfColWeight (0..1), y = adaptiveRadiusCap, z = shellId, w = seamFactor

		// Diagnostic / inspect / metrics metadata
		std::vector<float2> renderUVs;
		std::vector<uint32_t> renderTriangles;
		std::vector<uint32_t> renderVertShell;
		std::vector<float> renderFreeWeights;
		std::vector<ShellInspectInfo> shells;
		std::vector<uint32_t> driverOfShell;
		std::vector<uint8_t> shellIsBackLining;
	};

	// =========================================================================
	// String & Math Helpers
	// =========================================================================
	namespace detail
	{
		inline std::string ToLowerCopy(std::string_view str)
		{
			std::string out(str);
			std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
				return static_cast<char>(std::tolower(c));
			});
			return out;
		}

		inline bool EqualsIC(std::string_view a, std::string_view b)
		{
			return Nif::NifFile::EqualsIC(a, b);
		}

		inline bool ContainsIC(std::string_view hay, std::string_view needle)
		{
			return Nif::NifFile::ContainsIC(hay, needle);
		}

		inline std::string_view StripSmpAutoRenamePrefix(std::string_view boneName)
		{
			constexpr std::string_view kPrefix = "hdtSSEPhysics_AutoRename_";
			if (boneName.size() > kPrefix.size() &&
				EqualsIC(boneName.substr(0, kPrefix.size()), kPrefix)) {
				const size_t spacePos = boneName.find(' ', kPrefix.size());
				if (spacePos != std::string_view::npos && spacePos + 1 < boneName.size())
					return boneName.substr(spacePos + 1);
			}
			return boneName;
		}

		inline bool IsExcludedBodyPhysicsBone(std::string_view name)
		{
			return ContainsIC(name, "breast") ||
			       ContainsIC(name, "butt") ||
			       ContainsIC(name, "belly") ||
			       ContainsIC(name, "vagina") ||
			       ContainsIC(name, "pussy") ||
			       ContainsIC(name, "genital") ||
			       ContainsIC(name, "labia") ||
			       ContainsIC(name, "anus") ||
			       ContainsIC(name, "nipple") ||
			       ContainsIC(name, "penis") ||
			       ContainsIC(name, "clit");
		}

		inline bool IsClothPhysicsBoneName(std::string_view name, const std::vector<std::string>& extra)
		{
			if (IsExcludedBodyPhysicsBone(name))
				return false;
			if (ContainsIC(name, "skirt") ||
				ContainsIC(name, "cape") ||
				ContainsIC(name, "cloak") ||
				ContainsIC(name, "robe") ||
				ContainsIC(name, "cloth") ||
				ContainsIC(name, "tassel") ||
				ContainsIC(name, "ribbon") ||
				ContainsIC(name, "scarf")) {
				return true;
			}
			for (const auto& pat : extra) {
				if (!pat.empty() && ContainsIC(name, pat))
					return true;
			}
			return false;
		}

		inline bool MatchesAnyExactBone(std::string_view boneName, const std::vector<std::string>& names)
		{
			const std::string_view clean = StripSmpAutoRenamePrefix(boneName);
			for (const auto& n : names) {
				if (EqualsIC(clean, n))
					return true;
			}
			return false;
		}

		inline float Dot3(const float3& a, const float3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
		inline float3 Cross3(const float3& a, const float3& b)
		{
			return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
		}
		inline float3 Sub3(const float3& a, const float3& b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
		inline float3 Add3(const float3& a, const float3& b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
		inline float3 Scale3(const float3& a, float s) { return { a.x * s, a.y * s, a.z * s }; }
		inline float LenSq3(const float3& v) { return Dot3(v, v); }
		inline float Dist3(const float3& a, const float3& b) { return std::sqrt(LenSq3(Sub3(a, b))); }
		inline float3 SafeNormalize(const float3& v, const float3& fallback)
		{
			const float l2 = LenSq3(v);
			if (l2 <= 1e-10f)
				return fallback;
			const float inv = 1.0f / std::sqrt(l2);
			return { v.x * inv, v.y * inv, v.z * inv };
		}
		inline float Smoothstep(float e0, float e1, float x)
		{
			const float t = std::clamp((x - e0) / std::max(e1 - e0, 1e-5f), 0.0f, 1.0f);
			return t * t * (3.0f - 2.0f * t);
		}

		inline float ClosestPointOnTriangle(const float3& p, const float3& a, const float3& b, const float3& c, float& outU, float& outV, float3& outPt)
		{
			const float3 ab = Sub3(b, a);
			const float3 ac = Sub3(c, a);
			const float3 ap = Sub3(p, a);
			const float d1 = Dot3(ab, ap);
			const float d2 = Dot3(ac, ap);
			if (d1 <= 0.0f && d2 <= 0.0f) { outU = 0.0f; outV = 0.0f; outPt = a; return LenSq3(ap); }
			const float3 bp = Sub3(p, b);
			const float d3 = Dot3(ab, bp);
			const float d4 = Dot3(ac, bp);
			if (d3 >= 0.0f && d4 <= d3) { outU = 1.0f; outV = 0.0f; outPt = b; return LenSq3(bp); }
			const float vc = d1 * d4 - d3 * d2;
			if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
				outU = d1 / (d1 - d3); outV = 0.0f;
				outPt = Add3(a, Scale3(ab, outU));
				return LenSq3(Sub3(p, outPt));
			}
			const float3 cp = Sub3(p, c);
			const float d5 = Dot3(ab, cp);
			const float d6 = Dot3(ac, cp);
			if (d6 >= 0.0f && d5 <= d6) { outU = 0.0f; outV = 1.0f; outPt = c; return LenSq3(cp); }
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

		struct WeldKey
		{
			int32_t x, y, z;
			bool operator==(const WeldKey&) const = default;
		};
		struct WeldKeyHash
		{
			size_t operator()(const WeldKey& k) const noexcept
			{
				uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ull;
				h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ull;
				h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ull;
				return static_cast<size_t>(h ^ (h >> 33));
			}
		};
		inline uint64_t MakeEdgeKey(uint32_t v0, uint32_t v1)
		{
			const uint32_t lo = std::min(v0, v1);
			const uint32_t hi = std::max(v0, v1);
			return (static_cast<uint64_t>(lo) << 32) | hi;
		}
	}

	// =========================================================================
	// JSON & SMP XML Loaders (exact match to ClothConfig.cpp & ClothSmpInterop.cpp)
	// =========================================================================
	inline LayerCouplingMode ParseLayerCouplingMode(std::string_view s)
	{
		const std::string l = detail::ToLowerCopy(s);
		if (l == "signed" || l == "signed_separation" || l == "signedseparation")
			return LayerCouplingMode::SignedSeparation;
		if (l == "independent")
			return LayerCouplingMode::Independent;
		return LayerCouplingMode::AutoUnifiedProxy;
	}

	inline PinMode ParsePinMode(std::string_view s)
	{
		const std::string l = detail::ToLowerCopy(s);
		if (l == "mask") return PinMode::Mask;
		if (l == "mask_and_bones" || l == "maskandbones") return PinMode::MaskAndBones;
		if (l == "top_z" || l == "topz") return PinMode::TopZ;
		if (l == "pin_bones" || l == "pinbones") return PinMode::PinBones;
		if (l == "smp" || l == "smp_xml" || l == "smpxml") return PinMode::SmpXml;
		return PinMode::AutoBones;
	}

	inline void ApplyMaterialJsonFields(const nlohmann::json& j, MaterialPreset& dst)
	{
		auto readFloat = [&](const char* k, float& target, float lo, float hi) {
			if (j.contains(k) && j[k].is_number())
				target = std::clamp(j[k].get<float>(), lo, hi);
		};
		readFloat("stretchCompliance", dst.stretchCompliance, 0.0f, 0.01f);
		readFloat("bendCompliance", dst.bendCompliance, 0.0f, 0.1f);
		readFloat("damping", dst.damping, 0.0f, 10.0f);
		readFloat("inertiaScale", dst.inertiaScale, 0.0f, 1.0f);
		readFloat("dragCoeff", dst.dragCoeff, 0.0f, 12.0f);
		readFloat("liftCoeff", dst.liftCoeff, 0.0f, 10.0f);
		readFloat("animDrive", dst.animDrive, 0.0f, 30.0f);
		readFloat("friction", dst.friction, 0.0f, 0.95f);
		readFloat("gravityScale", dst.gravityScale, 0.0f, 3.0f);
		readFloat("windScale", dst.windScale, 0.0f, 4.0f);
		readFloat("maxDistScale", dst.maxDistScale, 0.1f, 4.0f);
		readFloat("tetherSlack", dst.tetherSlack, 0.0f, 0.5f);
		readFloat("backstopStrength", dst.backstopStrength, 0.0f, 1.0f);
		readFloat("petticoatStrength", dst.petticoatStrength, 0.0f, 1.0f);
		readFloat("petticoatFullness", dst.petticoatFullness, 0.5f, 1.5f);
		if (j.contains("doubleShellCoupling") && j["doubleShellCoupling"].is_boolean())
			dst.doubleShellCoupling = j["doubleShellCoupling"].get<bool>();
		if (j.contains("layerCouplingMode") && j["layerCouplingMode"].is_string())
			dst.layerCouplingMode = ParseLayerCouplingMode(j["layerCouplingMode"].get<std::string>());
	}

	inline std::unordered_map<std::string, MaterialPreset> LoadMaterialsJson(const std::filesystem::path& path)
	{
		std::unordered_map<std::string, MaterialPreset> out;
		out["wool_cape"] = MaterialPreset{};

		std::ifstream in(path);
		if (!in.is_open())
			return out;
		try {
			nlohmann::json root = nlohmann::json::parse(in, nullptr, true, true);
			auto loadOne = [&](const std::string& keyName, const nlohmann::json& obj) {
				if (!obj.is_object()) return;
				std::string name = obj.value("name", keyName);
				if (name.empty()) return;
				MaterialPreset m{};
				m.name = name;
				ApplyMaterialJsonFields(obj, m);
				out[detail::ToLowerCopy(name)] = std::move(m);
			};
			if (root.contains("materials") && root["materials"].is_object()) {
				for (auto it = root["materials"].begin(); it != root["materials"].end(); ++it)
					loadOne(it.key(), it.value());
			} else if (root.is_object()) {
				loadOne(path.stem().string(), root);
			}
		} catch (...) {
		}
		return out;
	}

	inline std::unordered_map<std::string, ColliderRigDef> LoadHumanoidRigsJson(const std::filesystem::path& path)
	{
		std::unordered_map<std::string, ColliderRigDef> out;
		std::ifstream in(path);
		if (!in.is_open())
			return out;

		auto parseGroup = [](std::string_view s) {
			const std::string l = detail::ToLowerCopy(s);
			if (l == "leg" || l == "legs") return ColliderGroup::Leg;
			if (l == "arm" || l == "arms") return ColliderGroup::Arm;
			if (l == "head") return ColliderGroup::Head;
			if (l == "gear" || l == "weapon" || l == "shield" || l == "quiver") return ColliderGroup::Gear;
			return ColliderGroup::Torso;
		};
		auto readVec3 = [](const nlohmann::json& j, const char* k) -> float3 {
			if (!j.contains(k) || !j[k].is_array() || j[k].size() < 3)
				return {};
			return { j[k][0].get<float>(), j[k][1].get<float>(), j[k][2].get<float>() };
		};

		try {
			nlohmann::json root = nlohmann::json::parse(in, nullptr, true, true);
			auto loadRig = [&](const std::string& keyName, const nlohmann::json& obj) {
				if (!obj.is_object() || !obj.contains("capsules") || !obj["capsules"].is_array())
					return;
				ColliderRigDef rig{};
				rig.name = obj.value("name", keyName);
				rig.floorOffset = std::clamp(obj.value("floorOffset", 3.5f), 0.0f, 20.0f);
				for (const auto& c : obj["capsules"]) {
					if (!c.is_object() || !c.contains("boneA"))
						continue;
					CapsuleSpecDef cap{};
					cap.label = c.value("label", c.value("name", ""));
					cap.boneA = c.value("boneA", "");
					cap.boneB = c.value("boneB", "");
					cap.radiusA = std::clamp(c.value("radiusA", 5.0f), 0.5f, 30.0f);
					cap.radiusB = std::clamp(c.value("radiusB", cap.radiusA), 0.5f, 30.0f);
					cap.offsetA = readVec3(c, "offsetA");
					cap.offsetB = readVec3(c, "offsetB");
					cap.group = parseGroup(c.value("group", "torso"));
					cap.requireAttached = c.value("requireAttached", false);
					cap.autoFitAttachment = c.value("autoFitAttachment", false);
					if (!cap.boneA.empty())
						rig.capsules.push_back(std::move(cap));
				}
				if (!rig.capsules.empty())
					out[detail::ToLowerCopy(rig.name)] = std::move(rig);
			};
			if (root.contains("rigs") && root["rigs"].is_object()) {
				for (auto it = root["rigs"].begin(); it != root["rigs"].end(); ++it)
					loadRig(it.key(), it.value());
			}
		} catch (...) {
		}
		return out;
	}

	struct SmpXmlProfile
	{
		std::vector<std::string> dynamicClothBones;
		std::vector<std::string> kinematicPinBones;
		MaterialPreset material{};
		float freeWeightThreshold = 0.05f;
		bool hasBodyPhysicsBones = false;
		bool hasVirtualGround = false;
	};

	inline bool LoadSmpXmlFile(const std::filesystem::path& path, SmpXmlProfile& out)
	{
		out = SmpXmlProfile{};
		std::ifstream in(path, std::ios::binary);
		if (!in.is_open())
			return false;
		std::ostringstream ss;
		ss << in.rdbuf();
		const std::string raw = ss.str();

		// Strip XML comments
		std::string xml;
		xml.reserve(raw.size());
		size_t p = 0;
		while (p < raw.size()) {
			const size_t s = raw.find("<!--", p);
			if (s == std::string::npos) { xml.append(raw.substr(p)); break; }
			xml.append(raw.substr(p, s - p));
			const size_t e = raw.find("-->", s + 4);
			if (e == std::string::npos) break;
			p = e + 3;
		}

		auto extractAttr = [](std::string_view tag, std::string_view attr, std::string& val) -> bool {
			const std::string needle = std::string(attr) + "=";
			size_t pos = 0;
			while (pos < tag.size()) {
				const size_t f = tag.find(needle, pos);
				if (f == std::string_view::npos) return false;
				if (f > 0 && !std::isspace(static_cast<unsigned char>(tag[f - 1]))) { pos = f + 1; continue; }
				size_t q = f + needle.size();
				while (q < tag.size() && std::isspace(static_cast<unsigned char>(tag[q]))) ++q;
				if (q >= tag.size() || (tag[q] != '"' && tag[q] != '\'')) return false;
				const char quote = tag[q++];
				const size_t eq = tag.find(quote, q);
				if (eq == std::string_view::npos) return false;
				val.assign(tag.substr(q, eq - q));
				return true;
			}
			return false;
		};

		auto parseFloatTag = [](std::string_view block, std::string_view tagName, float& val) -> bool {
			const std::string o = "<" + std::string(tagName) + ">";
			const std::string c = "</" + std::string(tagName) + ">";
			const size_t s = block.find(o);
			if (s == std::string_view::npos) return false;
			const size_t e = block.find(c, s + o.size());
			if (e == std::string_view::npos) return false;
			try {
				val = std::stof(std::string(block.substr(s + o.size(), e - (s + o.size()))));
				return std::isfinite(val);
			} catch (...) { return false; }
		};

		auto parseVec3Tag = [&](std::string_view block, std::string_view tagName, float3& v) -> bool {
			const std::string o = "<" + std::string(tagName);
			const size_t s = block.find(o);
			if (s == std::string_view::npos) return false;
			const size_t e = block.find('>', s);
			if (e == std::string_view::npos) return false;
			const std::string_view t = block.substr(s, e - s + 1);
			std::string sx, sy, sz;
			try {
				if (extractAttr(t, "x", sx)) v.x = std::stof(sx);
				if (extractAttr(t, "y", sy)) v.y = std::stof(sy);
				if (extractAttr(t, "z", sz)) v.z = std::stof(sz);
				return true;
			} catch (...) { return false; }
		};

		struct BoneDef
		{
			float mass = 0.0f;
			float inertiaAvg = 5.0f;
			float linearDamping = 0.5f;
			float angularDamping = 0.5f;
			float friction = 0.25f;
			float gravityFactor = 1.0f;
		} curDef;

		auto applyBoneParams = [&](std::string_view block, BoneDef& dst) {
			float v = 0.0f;
			if (parseFloatTag(block, "mass", v)) dst.mass = v;
			float3 iv{};
			if (parseVec3Tag(block, "inertia", iv)) {
				const float avg = (std::abs(iv.x) + std::abs(iv.y) + std::abs(iv.z)) / 3.0f;
				if (avg > 0.001f) dst.inertiaAvg = avg;
			}
			if (parseFloatTag(block, "linearDamping", v)) dst.linearDamping = v;
			if (parseFloatTag(block, "angularDamping", v)) dst.angularDamping = v;
			if (parseFloatTag(block, "friction", v)) dst.friction = v;
			if (parseFloatTag(block, "gravity-factor", v)) dst.gravityFactor = v;
		};

		std::unordered_set<std::string> seenDyn, seenKin;
		double sumMass = 0, sumInertia = 0, sumLinDamp = 0, sumAngDamp = 0, sumFriction = 0, sumGravity = 0;
		uint32_t dynCnt = 0;
		double sumAngRange = 0, sumAngStiff = 0, sumLinStiff = 0, sumWtThresh = 0;
		uint32_t conCnt = 0, linCnt = 0, wtCnt = 0;

		size_t pos = 0;
		while (pos < xml.size()) {
			const size_t lt = xml.find('<', pos);
			if (lt == std::string::npos) break;
			const size_t gt = xml.find('>', lt + 1);
			if (gt == std::string::npos) break;
			const std::string_view tag = std::string_view(xml).substr(lt, gt - lt + 1);
			pos = gt + 1;
			if (tag.starts_with("<?") || tag.starts_with("</")) continue;
			const bool selfClosing = tag.size() >= 2 && tag[tag.size() - 2] == '/';
			auto findBlockEnd = [&](std::string_view tagName) -> std::string_view {
				if (selfClosing) return {};
				const std::string closeTok = "</" + std::string(tagName) + ">";
				const size_t ep = xml.find(closeTok, pos);
				if (ep == std::string::npos) return {};
				const std::string_view body = std::string_view(xml).substr(pos, ep - pos);
				pos = ep + closeTok.size();
				return body;
			};

			if (tag.starts_with("<bone-default>") || tag.starts_with("<bone-default ")) {
				applyBoneParams(findBlockEnd("bone-default"), curDef);
			} else if (tag.starts_with("<bone ")) {
				std::string boneName;
				extractAttr(tag, "name", boneName);
				BoneDef bp = curDef;
				if (!selfClosing) applyBoneParams(findBlockEnd("bone"), bp);
				if (boneName.empty()) continue;
				const bool isBody = detail::IsExcludedBodyPhysicsBone(boneName);
				if (bp.mass > 0.0f && (isBody || bp.gravityFactor < 0.15f)) {
					out.hasBodyPhysicsBones = true;
					continue;
				}
				const std::string low = detail::ToLowerCopy(boneName);
				if (isBody) {
					if (seenKin.insert(low).second) out.kinematicPinBones.push_back(boneName);
					continue;
				}
				if (bp.mass > 0.0f) {
					if (seenDyn.insert(low).second) out.dynamicClothBones.push_back(boneName);
					sumMass += std::clamp(bp.mass, 0.01f, 50.0f);
					sumInertia += std::clamp(bp.inertiaAvg, 0.05f, 500.0f);
					sumLinDamp += std::clamp(bp.linearDamping, 0.0f, 0.995f);
					sumAngDamp += std::clamp(bp.angularDamping, 0.0f, 0.995f);
					sumFriction += std::clamp(bp.friction, 0.0f, 1.0f);
					sumGravity += std::clamp(bp.gravityFactor, 0.20f, 1.80f);
					++dynCnt;
				} else {
					if (seenKin.insert(low).second) out.kinematicPinBones.push_back(boneName);
				}
			} else if (tag.starts_with("<generic-constraint-default>") || tag.starts_with("<generic-constraint-default ") ||
			           tag.starts_with("<generic-constraint ")) {
				const bool isDef = tag.starts_with("<generic-constraint-default");
				const std::string_view body = findBlockEnd(isDef ? "generic-constraint-default" : "generic-constraint");
				float3 lo{}, hi{}, aStiff{}, lStiff{};
				const bool hasLo = parseVec3Tag(body, "angularLowerLimit", lo);
				const bool hasHi = parseVec3Tag(body, "angularUpperLimit", hi);
				parseVec3Tag(body, "angularStiffness", aStiff);
				if (parseVec3Tag(body, "linearStiffness", lStiff)) {
					sumLinStiff += (std::abs(lStiff.x) + std::abs(lStiff.y) + std::abs(lStiff.z)) / 3.0f;
					++linCnt;
				}
				if (hasLo && hasHi) {
					const float avgR = (std::max(0.0f, hi.x - lo.x) + std::max(0.0f, hi.y - lo.y) + std::max(0.0f, hi.z - lo.z)) / 3.0f;
					if (avgR > 0.01f && avgR < 3.0f) {
						sumAngRange += avgR;
						sumAngStiff += (std::abs(aStiff.x) + std::abs(aStiff.y) + std::abs(aStiff.z)) / 3.0f;
						++conCnt;
					}
				}
			} else if (tag.starts_with("<per-triangle-shape ") || tag.starts_with("<per-vertex-shape ")) {
				const bool isTri = tag.starts_with("<per-triangle-shape ");
				std::string sname;
				extractAttr(tag, "name", sname);
				if (detail::ContainsIC(sname, "ground")) out.hasVirtualGround = true;
				const std::string_view body = findBlockEnd(isTri ? "per-triangle-shape" : "per-vertex-shape");
				if (detail::ContainsIC(body, "<tag>ground</tag>")) out.hasVirtualGround = true;
				size_t wp = 0;
				while (wp < body.size()) {
					const size_t wo = body.find("<weight-threshold", wp);
					if (wo == std::string_view::npos) break;
					const size_t wg = body.find('>', wo);
					const size_t wc = body.find("</weight-threshold>", wg == std::string_view::npos ? wo : wg);
					if (wg == std::string_view::npos || wc == std::string_view::npos) break;
					try {
						const float v = std::stof(std::string(body.substr(wg + 1, wc - wg - 1)));
						if (v > 0.02f && v < 0.85f) { sumWtThresh += v; ++wtCnt; }
					} catch (...) {}
					wp = wc + 19;
				}
			}
		}

		out.freeWeightThreshold = wtCnt > 0 ? std::clamp(static_cast<float>(sumWtThresh / wtCnt), 0.05f, 0.35f) : 0.05f;
		MaterialPreset& mat = out.material;
		mat.name = "smp_" + detail::ToLowerCopy(path.stem().string());
		const float avgMass = dynCnt > 0 ? static_cast<float>(sumMass / dynCnt) : 1.0f;
		const float avgInertia = dynCnt > 0 ? static_cast<float>(sumInertia / dynCnt) : 10.0f;
		const float avgLinDamp = dynCnt > 0 ? std::clamp(static_cast<float>(sumLinDamp / dynCnt), 0.0f, 0.995f) : 0.72f;
		const float avgAngDamp = dynCnt > 0 ? std::clamp(static_cast<float>(sumAngDamp / dynCnt), 0.0f, 0.995f) : 0.72f;
		const float avgFriction = dynCnt > 0 ? std::clamp(static_cast<float>(sumFriction / dynCnt), 0.0f, 1.0f) : 0.35f;
		const float avgGrav = dynCnt > 0 ? std::clamp(static_cast<float>(sumGravity / dynCnt), 0.45f, 1.40f) : 1.0f;
		const float avgRange = conCnt > 0 ? static_cast<float>(sumAngRange / conCnt) : 0.55f;
		const float avgAngStiff = conCnt > 0 ? static_cast<float>(sumAngStiff / conCnt) : 0.0f;
		const float avgLinStiff = linCnt > 0 ? static_cast<float>(sumLinStiff / linCnt) : 0.0f;

		const float dampFactor = std::clamp(0.6f * avgLinDamp + 0.4f * avgAngDamp, 0.0f, 1.0f);
		const float inertiaFactor = std::clamp((std::log10(std::max(avgInertia, 1.0f)) - 0.3f) / 1.9f, 0.0f, 1.0f);
		const float massFactor = std::clamp((std::log10(std::max(avgMass, 0.1f)) + 0.5f) / 1.5f, 0.0f, 1.0f);
		const float rangeStiff = std::clamp(1.0f - (avgRange - 0.12f) / 1.15f, 0.0f, 1.0f);
		const float springStiff = std::clamp((avgAngStiff * 0.015f) + (avgLinStiff * 0.0005f), 0.0f, 1.0f);

		float heaviness = std::clamp(0.45f * dampFactor + 0.35f * inertiaFactor + 0.20f * massFactor, 0.0f, 1.0f);
		float stiffness = std::clamp(0.55f * rangeStiff + 0.25f * inertiaFactor + 0.20f * springStiff, 0.0f, 1.0f);

		const std::string lowerPath = detail::ToLowerCopy(path.string());
		const bool heavyCue = detail::ContainsIC(lowerPath, "leather") || detail::ContainsIC(lowerPath, "armor") ||
		                      detail::ContainsIC(lowerPath, "cloak") || detail::ContainsIC(lowerPath, "cape") ||
		                      detail::ContainsIC(lowerPath, "coat") || detail::ContainsIC(lowerPath, "wool");
		const bool lightCue = detail::ContainsIC(lowerPath, "silk") || detail::ContainsIC(lowerPath, "veil") ||
		                      detail::ContainsIC(lowerPath, "ribbon") || detail::ContainsIC(lowerPath, "lace");
		if (heavyCue && !lightCue) {
			heaviness = std::clamp(heaviness + 0.18f, 0.0f, 1.0f);
			stiffness = std::clamp(stiffness + 0.15f, 0.0f, 1.0f);
		} else if (lightCue && !heavyCue) {
			heaviness = std::clamp(heaviness - 0.18f, 0.0f, 1.0f);
			stiffness = std::clamp(stiffness - 0.12f, 0.0f, 1.0f);
		}

		mat.damping = std::lerp(1.15f, 4.20f, heaviness);
		mat.dragCoeff = std::lerp(1.30f, 0.55f, heaviness);
		mat.liftCoeff = std::lerp(0.85f, 0.25f, heaviness);
		mat.windScale = std::lerp(0.65f, 0.22f, heaviness);
		mat.inertiaScale = std::lerp(0.75f, 0.45f, heaviness);
		mat.bendCompliance = std::lerp(0.011f, 0.0012f, stiffness);
		mat.animDrive = std::clamp(std::lerp(0.4f, 6.5f, stiffness * stiffness) + std::clamp(avgAngStiff * 0.06f, 0.0f, 4.0f), 0.0f, 12.0f);
		mat.maxDistScale = std::lerp(1.45f, 0.85f, stiffness);
		mat.friction = std::clamp(std::max(avgFriction, std::lerp(0.15f, 0.55f, heaviness)), 0.10f, 0.85f);
		mat.gravityScale = avgGrav;
		return !out.dynamicClothBones.empty();
	}

	// =========================================================================
	// Collider Rig Evaluation (mirrors ClothColliderRig.cpp)
	// =========================================================================
	struct ColliderRigState
	{
		std::array<TaperedCapsuleGPU, kMaxBodyCapsules> capsules{};
		std::array<std::string, kMaxBodyCapsules> labels{};
		std::array<ColliderGroup, kMaxBodyCapsules> groups{};
		uint32_t capsuleCount = 0;
		uint32_t bodyCoreCapsuleCount = 0;
		float4 bodyCenterLocal{ 0.0f, 0.0f, 0.0f, 0.0f };
		float floorLocalZ = -100.0f;
	};

	inline OffsetFrame ClassifyOffsetFrame(std::string_view boneName)
	{
		if (boneName.empty())
			return OffsetFrame::ActorRoot;
		if (detail::ContainsIC(boneName, "pelvis") || detail::ContainsIC(boneName, "thigh") ||
			detail::ContainsIC(boneName, "calf") || detail::ContainsIC(boneName, "foot") ||
			detail::ContainsIC(boneName, "toe") || detail::ContainsIC(boneName, "butt"))
			return OffsetFrame::Pelvis;
		if (detail::ContainsIC(boneName, "spine") || detail::ContainsIC(boneName, "neck") ||
			detail::ContainsIC(boneName, "clavicle") || detail::ContainsIC(boneName, "upperarm") ||
			detail::ContainsIC(boneName, "forearm") || detail::ContainsIC(boneName, "hand") ||
			detail::ContainsIC(boneName, "finger") || detail::ContainsIC(boneName, "breast") ||
			detail::ContainsIC(boneName, "head"))
			return OffsetFrame::Torso;
		return OffsetFrame::ActorRoot;
	}

	inline void EvaluateColliderRigOffline(
		const ColliderRigDef& rig,
		const std::unordered_map<std::string, Nif::Transform>& boneLocalByLowerName,
		float radiusScale,
		ColliderRigState& outState)
	{
		outState = ColliderRigState{};
		auto findBone = [&](std::string_view name) -> const Nif::Transform* {
			if (name.empty()) return nullptr;
			auto it = boneLocalByLowerName.find(detail::ToLowerCopy(name));
			return it != boneLocalByLowerName.end() ? &it->second : nullptr;
		};

		struct LocalBasis
		{
			float3 right{ 1.0f, 0.0f, 0.0f };
			float3 front{ 0.0f, 1.0f, 0.0f };
			float3 up{ 0.0f, 0.0f, 1.0f };
		};
		auto tryNorm = [](float3& v) -> bool {
			const float l2 = detail::LenSq3(v);
			if (l2 < 1e-4f) return false;
			const float inv = 1.0f / std::sqrt(l2);
			v = detail::Scale3(v, inv);
			return true;
		};

		const auto* pelvis = findBone("NPC Pelvis [Pelv]");
		const auto* spine = findBone("NPC Spine [Spn0]");
		const auto* spine1 = findBone("NPC Spine1 [Spn1]");
		const auto* neck = findBone("NPC Neck [Neck]");
		const auto* lUar = findBone("NPC L UpperArm [LUar]");
		const auto* rUar = findBone("NPC R UpperArm [RUar]");
		const auto* lThigh = findBone("NPC L Thigh [LThg]");
		const auto* rThigh = findBone("NPC R Thigh [RThg]");
		const auto* lFoot = findBone("NPC L Foot [Lft ]");
		const auto* rFoot = findBone("NPC R Foot [Rft ]");

		LocalBasis actorBasis{};
		LocalBasis pelvisBasis{};
		if (lThigh && rThigh && pelvis && spine1) {
			float3 right = detail::Sub3(rThigh->translate, lThigh->translate);
			if (tryNorm(right)) {
				float3 upRaw = detail::Sub3(spine1->translate, pelvis->translate);
				float3 up = detail::Sub3(upRaw, detail::Scale3(right, detail::Dot3(upRaw, right)));
				if (tryNorm(up)) {
					float3 front = detail::Cross3(up, right);
					if (tryNorm(front)) {
						pelvisBasis = { right, front, up };
					}
				}
			}
		}
		LocalBasis torsoBasis{};
		if (neck && spine && lUar && rUar) {
			float3 up = detail::Sub3(neck->translate, spine->translate);
			if (tryNorm(up)) {
				float3 rightRaw = detail::Sub3(rUar->translate, lUar->translate);
				float3 right = detail::Sub3(rightRaw, detail::Scale3(up, detail::Dot3(rightRaw, up)));
				if (tryNorm(right)) {
					float3 front = detail::Cross3(up, right);
					if (tryNorm(front)) {
						torsoBasis = { right, front, up };
					}
				}
			}
		}

		struct ResolvedCap
		{
			const CapsuleSpecDef* spec = nullptr;
			const Nif::Transform* bA = nullptr;
			const Nif::Transform* bB = nullptr;
		};
		std::vector<ResolvedCap> resolved;
		for (const auto& spec : rig.capsules) {
			if (spec.requireAttached)
				continue;
			const auto* bA = findBone(spec.boneA);
			if (!bA) continue;
			const auto* bB = spec.boneB.empty() ? nullptr : findBone(spec.boneB);
			if (!spec.boneB.empty() && !bB) continue;
			resolved.push_back({ &spec, bA, bB });
		}
		std::stable_sort(resolved.begin(), resolved.end(), [](const ResolvedCap& a, const ResolvedCap& b) {
			return static_cast<uint8_t>(a.spec->group) < static_cast<uint8_t>(b.spec->group);
		});

		const float scale = std::clamp(radiusScale, 0.5f, 1.8f);
		auto pickBasis = [&](OffsetFrame f) -> const LocalBasis& {
			if (f == OffsetFrame::Pelvis) return pelvisBasis;
			if (f == OffsetFrame::Torso) return torsoBasis;
			return actorBasis;
		};
		auto toLocal = [&](const Nif::Transform* b, const float3& off, OffsetFrame frame) -> float3 {
			const LocalBasis& bs = pickBasis(frame);
			return detail::Add3(b->translate,
				detail::Add3(detail::Scale3(bs.right, off.x),
					detail::Add3(detail::Scale3(bs.front, off.y), detail::Scale3(bs.up, off.z))));
		};

		for (const auto& rc : resolved) {
			if (outState.capsuleCount >= kMaxBodyCapsules)
				break;
			const float3 p0 = toLocal(rc.bA, rc.spec->offsetA, ClassifyOffsetFrame(rc.spec->boneA));
			const float3 p1 = rc.bB ? toLocal(rc.bB, rc.spec->offsetB, ClassifyOffsetFrame(rc.spec->boneB)) : p0;
			const float r0 = std::max(rc.spec->radiusA * scale, 0.25f);
			const float r1 = std::max(rc.spec->radiusB * scale, 0.25f);
			const uint32_t idx = outState.capsuleCount++;
			outState.capsules[idx].P0Radius0 = { p0.x, p0.y, p0.z, r0 };
			outState.capsules[idx].P1Radius1 = { p1.x, p1.y, p1.z, r1 };
			outState.labels[idx] = rc.spec->label.empty() ? rc.spec->boneA : rc.spec->label;
			outState.groups[idx] = rc.spec->group;
			if (rc.spec->group == ColliderGroup::Torso)
				++outState.bodyCoreCapsuleCount;
		}

		if (pelvis) {
			outState.bodyCenterLocal = { pelvis->translate.x, pelvis->translate.y, pelvis->translate.z, 1.0f };
		}
		float minFootZ = FLT_MAX;
		if (lFoot) minFootZ = std::min(minFootZ, lFoot->translate.z);
		if (rFoot) minFootZ = std::min(minFootZ, rFoot->translate.z);
		if (minFootZ < FLT_MAX)
			outState.floorLocalZ = minFootZ - std::max(rig.floorOffset, 0.0f);
	}

	// =========================================================================
	// Graph Coloring (mirrors ClothTopology.cpp)
	// =========================================================================
	inline std::vector<EdgeConstraintGPU> ColorConstraints(
		const std::vector<EdgeConstraintGPU>& input,
		uint32_t vertexCount,
		std::vector<ColorBatch>& outBatches)
	{
		outBatches.clear();
		if (input.empty())
			return {};

		std::vector<uint64_t> usedMask(vertexCount, 0ull);
		std::vector<std::vector<EdgeConstraintGPU>> buckets;

		for (const auto& c : input) {
			if (c.V0 >= vertexCount || c.V1 >= vertexCount || c.V0 == c.V1)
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
		ordered.reserve(input.size());
		for (const auto& bucket : buckets) {
			if (bucket.empty()) continue;
			ColorBatch b{};
			b.offset = static_cast<uint32_t>(ordered.size());
			b.count = static_cast<uint32_t>(bucket.size());
			ordered.insert(ordered.end(), bucket.begin(), bucket.end());
			outBatches.push_back(b);
		}
		return ordered;
	}

	// =========================================================================
	// Offline Topology Cooker + Inspector (exact mirror of ClothTopology.cpp)
	// =========================================================================
	inline bool DecodeShapeVertices(
		const Nif::ShapeData& shape,
		const CookConfig& config,
		std::vector<RenderRestVertexGPU>& outRenderVerts,
		std::vector<float2>& outUVs,
		std::vector<uint32_t>& outTriangles,
		std::vector<bool>& outBoneIsCloth,
		std::vector<bool>& outBoneIsPin,
		std::vector<float>& outBoneClothWeights,
		std::vector<float>& outBonePinWeights,
		std::vector<float4>& outMaskSamples,
		bool& outUseMask,
		bool& outAnyClothBone,
		bool& outAnyPinBone,
		std::string& outErr)
	{
		const uint32_t boneCount = static_cast<uint32_t>(shape.bones.size());
		const uint32_t vertCount = shape.vertexCount;
		const uint32_t stride = shape.vertexSize;
		if (vertCount == 0 || stride < 12 || shape.rawVertexData.size() < static_cast<size_t>(vertCount) * stride) {
			outErr = "Invalid vertex buffer in shape '" + shape.name + "'";
			return false;
		}
		if (shape.triangles.empty()) {
			outErr = "No triangles in shape '" + shape.name + "'";
			return false;
		}

		const uint64_t vdesc = shape.vertexDesc;
		const bool hasUV = Nif::VertexDescHasFlag(vdesc, Nif::VF_UV);
		const bool hasNormal = Nif::VertexDescHasFlag(vdesc, Nif::VF_NORMAL);
		const bool hasTangent = Nif::VertexDescHasFlag(vdesc, Nif::VF_TANGENT);
		const bool hasSkinning = Nif::VertexDescHasFlag(vdesc, Nif::VF_SKINNED);
		const uint32_t uvOffset = Nif::VertexDescAttrOffset(vdesc, Nif::VA_TEXCOORD0);
		const uint32_t normalOffset = Nif::VertexDescAttrOffset(vdesc, Nif::VA_NORMAL);
		const uint32_t binormalOffset = Nif::VertexDescAttrOffset(vdesc, Nif::VA_BINORMAL);
		const uint32_t skinOffset = Nif::VertexDescAttrOffset(vdesc, Nif::VA_SKINNING);
		const bool halfPositions = (uvOffset == 8);

		outUseMask = config.hasMask && config.maskTexture.IsValid() && hasUV && uvOffset + 4 <= stride;
		outAnyClothBone = false;
		outAnyPinBone = false;

		outBoneIsCloth.assign(boneCount, false);
		outBoneIsPin.assign(boneCount, false);
		for (uint32_t b = 0; b < boneCount; ++b) {
			const std::string_view clean = detail::StripSmpAutoRenamePrefix(shape.bones[b].name);
			if (config.pinMode == PinMode::SmpXml) {
				if (detail::MatchesAnyExactBone(clean, config.smpDynamicBones)) {
					outBoneIsCloth[b] = true;
					outAnyClothBone = true;
				}
			} else if (detail::IsClothPhysicsBoneName(clean, config.extraClothBones)) {
				outBoneIsCloth[b] = true;
				outAnyClothBone = true;
			}
			for (const auto& pat : config.pinBones) {
				if (!pat.empty() && detail::ContainsIC(clean, pat)) {
					outBoneIsPin[b] = true;
					outAnyPinBone = true;
					break;
				}
			}
		}

		// Also build NiSkinData fallback per-vertex weights in case rawVertexData lacks skinning
		std::vector<std::array<uint32_t, 4>> fallbackBoneIdx;
		std::vector<std::array<float, 4>> fallbackBoneWts;
		if (!hasSkinning || skinOffset + 12 > stride) {
			fallbackBoneIdx.assign(vertCount, { 0, 0, 0, 0 });
			fallbackBoneWts.assign(vertCount, { 1.0f, 0.0f, 0.0f, 0.0f });
			std::vector<uint8_t> slotCnt(vertCount, 0);
			for (uint32_t b = 0; b < boneCount; ++b) {
				for (const auto& [vi, w] : shape.bones[b].vertexWeights) {
					if (vi >= vertCount || w <= 0.0f) continue;
					uint8_t& sc = slotCnt[vi];
					if (sc < 4) {
						fallbackBoneIdx[vi][sc] = b;
						fallbackBoneWts[vi][sc] = w;
						++sc;
					}
				}
			}
		}

		const bool usePartitionBoneRemap = (boneCount > 80);
		outRenderVerts.resize(vertCount);
		outUVs.resize(vertCount);
		outBoneClothWeights.resize(vertCount);
		outBonePinWeights.resize(vertCount);
		outMaskSamples.resize(vertCount);

		for (uint32_t vi = 0; vi < vertCount; ++vi) {
			const uint8_t* vptr = shape.rawVertexData.data() + static_cast<size_t>(vi) * stride;

			float pos[4]{};
			if (halfPositions) {
				uint16_t h[4]{};
				std::memcpy(h, vptr, sizeof(h));
				for (int c = 0; c < 4; ++c) pos[c] = Nif::HalfToFloat(h[c]);
			} else {
				std::memcpy(pos, vptr, sizeof(pos));
			}

			float2 uv{ 0.0f, 0.0f };
			if (hasUV && uvOffset + 4 <= stride) {
				uint16_t huv[2]{};
				std::memcpy(huv, vptr + uvOffset, sizeof(huv));
				uv.x = Nif::HalfToFloat(huv[0]);
				uv.y = Nif::HalfToFloat(huv[1]);
			}
			outUVs[vi] = uv;

			float3 normalBind{ 0.0f, 0.0f, 1.0f };
			float3 bitangentBind{ 0.0f, 1.0f, 0.0f };
			float3 tangentBind{ 1.0f, 0.0f, 0.0f };
			if (hasNormal && normalOffset + 4 <= stride) {
				const uint8_t* n = vptr + normalOffset;
				normalBind = detail::SafeNormalize({ n[0] / 127.5f - 1.0f, n[1] / 127.5f - 1.0f, n[2] / 127.5f - 1.0f }, { 0.0f, 0.0f, 1.0f });
				if (hasTangent && binormalOffset + 4 <= stride) {
					const uint8_t* b = vptr + binormalOffset;
					bitangentBind = detail::SafeNormalize({ b[0] / 127.5f - 1.0f, b[1] / 127.5f - 1.0f, b[2] / 127.5f - 1.0f }, { 0.0f, 1.0f, 0.0f });
					tangentBind = detail::SafeNormalize({ pos[3], n[3] / 127.5f - 1.0f, b[3] / 127.5f - 1.0f }, { 1.0f, 0.0f, 0.0f });
				}
			}

			float weights[4]{};
			uint32_t indices[4]{};
			float weightSum = 0.0f;

			if (hasSkinning && skinOffset + 12 <= stride && boneCount > 0) {
				uint16_t hw[4]{};
				std::memcpy(hw, vptr + skinOffset, sizeof(hw));
				const uint8_t* bi = vptr + skinOffset + 8;
				const uint32_t partIdx = (vi < shape.vertexPartition.size()) ? shape.vertexPartition[vi] : 0u;
				const auto* part = (partIdx < shape.partitions.size()) ? &shape.partitions[partIdx] : nullptr;

				for (int k = 0; k < 4; ++k) {
					weights[k] = std::max(0.0f, Nif::HalfToFloat(hw[k]));
					uint32_t idx = bi[k];
					if (usePartitionBoneRemap && part && idx < part->bones.size())
						idx = part->bones[idx];
					idx = std::min(idx, boneCount - 1u);
					indices[k] = idx;
					weightSum += weights[k];
				}
			} else if (!fallbackBoneWts.empty()) {
				for (int k = 0; k < 4; ++k) {
					weights[k] = fallbackBoneWts[vi][k];
					indices[k] = fallbackBoneIdx[vi][k];
					weightSum += weights[k];
				}
			}

			if (weightSum > 1e-6f) {
				const float inv = 1.0f / weightSum;
				for (int k = 0; k < 4; ++k) weights[k] *= inv;
			} else {
				weights[0] = 1.0f;
				weights[1] = weights[2] = weights[3] = 0.0f;
			}

			float boneClothWeight = 0.0f;
			float bonePinWeight = 0.0f;
			for (int k = 0; k < 4; ++k) {
				if (weights[k] > 0.0f && indices[k] < boneCount) {
					if (outBoneIsCloth[indices[k]]) boneClothWeight += weights[k];
					if (outBoneIsPin[indices[k]]) bonePinWeight += weights[k];
				}
			}
			boneClothWeight = std::clamp(boneClothWeight, 0.0f, 1.0f);
			bonePinWeight = std::clamp(bonePinWeight, 0.0f, 1.0f);
			outBoneClothWeights[vi] = boneClothWeight;
			outBonePinWeights[vi] = bonePinWeight;

			float4 maskSample{ 1.0f, 1.0f, 0.5f, 1.0f };
			if (outUseMask)
				maskSample = config.maskTexture.Sample(uv.x, uv.y);
			outMaskSamples[vi] = maskSample;

			float freeWeight = boneClothWeight;
			switch (config.pinMode) {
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
				const float pt = std::clamp(config.pinBoneThreshold, 0.01f, 0.99f);
				const float unpinned = std::clamp(1.0f - bonePinWeight / pt, 0.0f, 1.0f);
				freeWeight = outUseMask ? (unpinned * maskSample.x) : unpinned;
				break;
			}
			case PinMode::SmpXml:
			case PinMode::AutoBones:
			default:
				freeWeight = outUseMask ? (boneClothWeight * maskSample.x) : boneClothWeight;
				break;
			}
			freeWeight = std::clamp(freeWeight, 0.0f, 1.0f);

			RenderRestVertexGPU rv{};
			rv.PosBind = { pos[0], pos[1], pos[2], 0.0f };
			rv.NormalBind = { normalBind.x, normalBind.y, normalBind.z, tangentBind.x };
			rv.BitangentBind = { bitangentBind.x, bitangentBind.y, bitangentBind.z, tangentBind.y };
			rv.TangentExtra = { tangentBind.z, freeWeight, 0.0f, 0.0f };
			rv.BoneWeights = { weights[0], weights[1], weights[2], weights[3] };
			for (int k = 0; k < 4; ++k) rv.BoneIndices[k] = indices[k];
			rv.ActiveSimIdx = kInvalidSimIndex;
			outRenderVerts[vi] = rv;
		}

		outTriangles.reserve(shape.triangles.size() * 3u);
		for (const auto& t : shape.triangles) {
			if (t[0] < vertCount && t[1] < vertCount && t[2] < vertCount) {
				outTriangles.push_back(t[0]);
				outTriangles.push_back(t[1]);
				outTriangles.push_back(t[2]);
			}
		}
		return !outTriangles.empty();
	}

	inline void ComputeShellInspectMetadata(
		const std::vector<RenderRestVertexGPU>& renderVerts,
		const std::vector<float2>& uvs,
		const std::vector<uint32_t>& triangles,
		const std::vector<uint32_t>& triShell,
		uint32_t numShells,
		std::vector<ShellInspectInfo>& outShells)
	{
		outShells.assign(numShells, ShellInspectInfo{});
		if (numShells == 0) return;

		double sx = 0.0, sy = 0.0;
		for (const auto& rv : renderVerts) {
			sx += rv.PosBind.x;
			sy += rv.PosBind.y;
		}
		const float cx = renderVerts.empty() ? 0.0f : static_cast<float>(sx / renderVerts.size());
		const float cy = renderVerts.empty() ? 0.0f : static_cast<float>(sy / renderVerts.size());

		for (uint32_t s = 0; s < numShells; ++s) {
			outShells[s].id = s;
			outShells[s].zMin = FLT_MAX;
			outShells[s].zMax = -FLT_MAX;
			outShells[s].uvMin = { FLT_MAX, FLT_MAX };
			outShells[s].uvMax = { -FLT_MAX, -FLT_MAX };
		}

		// 128x128 UV coverage bitmask per shell for cross-shell UV overlap %
		constexpr int kUvGrid = 128;
		std::vector<std::vector<uint8_t>> uvCov(numShells, std::vector<uint8_t>(kUvGrid * kUvGrid, 0u));

		const uint32_t triCount = static_cast<uint32_t>(triangles.size() / 3u);
		for (uint32_t t = 0; t < triCount; ++t) {
			const uint32_t sid = triShell[t];
			if (sid >= numShells) continue;
			auto& sh = outShells[sid];
			const uint32_t i0 = triangles[t * 3 + 0];
			const uint32_t i1 = triangles[t * 3 + 1];
			const uint32_t i2 = triangles[t * 3 + 2];
			const float3 p0{ renderVerts[i0].PosBind.x, renderVerts[i0].PosBind.y, renderVerts[i0].PosBind.z };
			const float3 p1{ renderVerts[i1].PosBind.x, renderVerts[i1].PosBind.y, renderVerts[i1].PosBind.z };
			const float3 p2{ renderVerts[i2].PosBind.x, renderVerts[i2].PosBind.y, renderVerts[i2].PosBind.z };
			const float3 cr = detail::Cross3(detail::Sub3(p1, p0), detail::Sub3(p2, p0));
			const float area = 0.5f * std::sqrt(detail::LenSq3(cr));
			const float3 fn = detail::SafeNormalize(cr, { 0.0f, -1.0f, 0.0f });
			const float3 c = detail::Scale3(detail::Add3(detail::Add3(p0, p1), p2), 1.0f / 3.0f);
			const float3 rad = detail::SafeNormalize({ c.x - cx, c.y - cy, 0.0f }, { 0.0f, -1.0f, 0.0f });

			sh.triCount++;
			sh.area += area;
			sh.zMin = std::min({ sh.zMin, p0.z, p1.z, p2.z });
			sh.zMax = std::max({ sh.zMax, p0.z, p1.z, p2.z });
			sh.outwardScore += detail::Dot3(fn, rad) * area;

			const float2 uv0 = uvs[i0], uv1 = uvs[i1], uv2 = uvs[i2];
			sh.uvMin.x = std::min({ sh.uvMin.x, uv0.x, uv1.x, uv2.x });
			sh.uvMin.y = std::min({ sh.uvMin.y, uv0.y, uv1.y, uv2.y });
			sh.uvMax.x = std::max({ sh.uvMax.x, uv0.x, uv1.x, uv2.x });
			sh.uvMax.y = std::max({ sh.uvMax.y, uv0.y, uv1.y, uv2.y });

			// Rasterize UV triangle in wrapped [0,1) space
			auto wrap01 = [](float x) {
				float r = x - std::floor(x);
				return r < 0.0f ? r + 1.0f : r;
			};
			const float u0 = wrap01(uv0.x), v0 = wrap01(uv0.y);
			const float u1 = wrap01(uv1.x), v1 = wrap01(uv1.y);
			const float u2 = wrap01(uv2.x), v2 = wrap01(uv2.y);
			const int minX = std::clamp(static_cast<int>(std::floor(std::min({ u0, u1, u2 }) * kUvGrid)), 0, kUvGrid - 1);
			const int maxX = std::clamp(static_cast<int>(std::ceil(std::max({ u0, u1, u2 }) * kUvGrid)), 0, kUvGrid - 1);
			const int minY = std::clamp(static_cast<int>(std::floor(std::min({ v0, v1, v2 }) * kUvGrid)), 0, kUvGrid - 1);
			const int maxY = std::clamp(static_cast<int>(std::ceil(std::max({ v0, v1, v2 }) * kUvGrid)), 0, kUvGrid - 1);
			// Skip wrap-around straddling triangles in UV grid check
			if (maxX - minX < kUvGrid / 2 && maxY - minY < kUvGrid / 2) {
				const float denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
				if (std::abs(denom) > 1e-8f) {
					const float invD = 1.0f / denom;
					for (int gy = minY; gy <= maxY; ++gy) {
						const float py = (gy + 0.5f) / kUvGrid;
						for (int gx = minX; gx <= maxX; ++gx) {
							const float px = (gx + 0.5f) / kUvGrid;
							const float a = ((v1 - v2) * (px - u2) + (u2 - u1) * (py - v2)) * invD;
							const float b = ((v2 - v0) * (px - u2) + (u0 - u2) * (py - v2)) * invD;
							const float cB = 1.0f - a - b;
							if (a >= -0.02f && b >= -0.02f && cB >= -0.02f) {
								uvCov[sid][gy * kUvGrid + gx] = 1u;
							}
						}
					}
				}
			}
		}

		for (uint32_t s = 0; s < numShells; ++s) {
			auto& sh = outShells[s];
			if (sh.area > 1e-6f) sh.outwardScore /= sh.area;
			if (sh.triCount == 0) {
				sh.zMin = sh.zMax = 0.0f;
				sh.uvMin = sh.uvMax = { 0.0f, 0.0f };
			}
			uint32_t myCov = 0, overlapCov = 0;
			for (int i = 0; i < kUvGrid * kUvGrid; ++i) {
				if (!uvCov[s][i]) continue;
				++myCov;
				for (uint32_t t = 0; t < numShells; ++t) {
					if (t != s && uvCov[t][i]) { ++overlapCov; break; }
				}
			}
			sh.uvOverlapPct = myCov > 0 ? (100.0f * static_cast<float>(overlapCov) / static_cast<float>(myCov)) : 0.0f;
			sh.isLikelyLining = (sh.outwardScore < -0.15f);
		}
	}

	inline CookedOfflineResult CookShapeOffline(const Nif::ShapeData& shape, const CookConfig& config)
	{
		CookedOfflineResult res{};
		std::vector<RenderRestVertexGPU> renderVerts;
		std::vector<float2> uvs;
		std::vector<uint32_t> renderTriangles;
		std::vector<bool> boneIsCloth, boneIsPin;
		std::vector<float> boneClothWts, bonePinWts;
		std::vector<float4> maskSamples;
		bool useMask = false, anyClothBone = false, anyPinBone = false;

		if (!DecodeShapeVertices(shape, config, renderVerts, uvs, renderTriangles, boneIsCloth, boneIsPin, boneClothWts, bonePinWts, maskSamples, useMask, anyClothBone, anyPinBone, res.error))
			return res;

		const uint32_t renderVertexCount = static_cast<uint32_t>(renderVerts.size());
		const uint32_t totalTriCount = static_cast<uint32_t>(renderTriangles.size() / 3u);
		const uint32_t boneCount = static_cast<uint32_t>(shape.bones.size());

		if ((config.pinMode == PinMode::AutoBones || config.pinMode == PinMode::SmpXml) && !anyClothBone) {
			res.error = "No dynamic cloth bones matched on shape '" + shape.name + "'";
			return res;
		}
		if (config.pinMode == PinMode::Mask && !useMask) {
			res.error = "PinMode::Mask requested but no valid UV mask loaded";
			return res;
		}
		if (config.pinMode == PinMode::MaskAndBones && (!anyClothBone || !useMask)) {
			res.error = "PinMode::MaskAndBones requires both cloth bones and UV mask";
			return res;
		}

		// 2. Weld coincident positions
		const bool useSelfColMask = config.hasSelfColMask && config.selfColMaskTexture.IsValid() && uvs.size() == renderVertexCount;
		std::vector<float> renderSelfColWeights(renderVertexCount, 1.0f);
		if (useSelfColMask) {
			for (uint32_t vi = 0; vi < renderVertexCount; ++vi) {
				renderSelfColWeights[vi] = std::clamp(config.selfColMaskTexture.Sample(uvs[vi].x, uvs[vi].y).x, 0.0f, 1.0f);
			}
		}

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
		};
		std::vector<uint32_t> renderToWelded(renderVertexCount, 0u);
		std::vector<WeldedAccum> weldedVerts;
		std::unordered_map<detail::WeldKey, uint32_t, detail::WeldKeyHash> weldMap;
		weldMap.reserve(renderVertexCount);

		for (uint32_t vi = 0; vi < renderVertexCount; ++vi) {
			const auto& rv = renderVerts[vi];
			const float3 p{ rv.PosBind.x, rv.PosBind.y, rv.PosBind.z };
			const float3 n{ rv.NormalBind.x, rv.NormalBind.y, rv.NormalBind.z };
			const float freeWt = rv.TangentExtra.y;
			const detail::WeldKey key{
				static_cast<int32_t>(std::lround(p.x * 100.0f)),
				static_cast<int32_t>(std::lround(p.y * 100.0f)),
				static_cast<int32_t>(std::lround(p.z * 100.0f))
			};
			auto [it, inserted] = weldMap.try_emplace(key, static_cast<uint32_t>(weldedVerts.size()));
			if (inserted) {
				WeldedAccum w{};
				w.pos = p;
				w.normalSum = n;
				w.maxFreeWeight = freeWt;
				w.maxClothBoneWeight = boneClothWts[vi];
				w.maxPinBoneWeight = bonePinWts[vi];
				w.backstopSum = maskSamples[vi].y;
				w.stiffnessSum = maskSamples[vi].z;
				w.windSum = maskSamples[vi].w;
				w.selfColSum = renderSelfColWeights[vi];
				w.repRenderVert = vi;
				w.count = 1;
				weldedVerts.push_back(w);
			} else {
				auto& w = weldedVerts[it->second];
				w.normalSum = detail::Add3(w.normalSum, n);
				w.maxFreeWeight = std::max(w.maxFreeWeight, freeWt);
				w.maxClothBoneWeight = std::max(w.maxClothBoneWeight, boneClothWts[vi]);
				w.maxPinBoneWeight = std::max(w.maxPinBoneWeight, bonePinWts[vi]);
				w.backstopSum += maskSamples[vi].y;
				w.stiffnessSum += maskSamples[vi].z;
				w.windSum += maskSamples[vi].w;
				w.selfColSum += renderSelfColWeights[vi];
				++w.count;
			}
			renderToWelded[vi] = it->second;
		}
		const uint32_t weldedCount = static_cast<uint32_t>(weldedVerts.size());

		// 3. Connected-component clustering
		std::vector<std::vector<uint32_t>> weldedAdj(weldedCount);
		auto addAdj = [&](uint32_t a, uint32_t b) {
			if (a != b) { weldedAdj[a].push_back(b); weldedAdj[b].push_back(a); }
		};
		for (uint32_t t = 0; t < totalTriCount; ++t) {
			const uint32_t w0 = renderToWelded[renderTriangles[t * 3 + 0]];
			const uint32_t w1 = renderToWelded[renderTriangles[t * 3 + 1]];
			const uint32_t w2 = renderToWelded[renderTriangles[t * 3 + 2]];
			addAdj(w0, w1); addAdj(w1, w2); addAdj(w2, w0);
		}
		for (auto& adj : weldedAdj) {
			std::sort(adj.begin(), adj.end());
			adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
		}

		constexpr float kSeedClothWeightThreshold = 0.25f;
		const float freeThresh = std::clamp(config.freeWeightThreshold, 0.01f, 0.95f);
		const float pinThresh = std::clamp(config.pinBoneThreshold, 0.01f, 0.99f);
		const uint32_t minClusterSize = std::max(config.minClusterSize, 3u);

		std::vector<uint8_t> isFreeWelded(weldedCount, 0);
		std::vector<uint8_t> visited(weldedCount, 0);
		std::vector<uint32_t> bfsQueue;
		bfsQueue.reserve(weldedCount);

		if (config.pinMode == PinMode::PinBones) {
			auto isUnpinnedCandidate = [&](uint32_t w) {
				if (weldedVerts[w].maxPinBoneWeight >= pinThresh) return false;
				return !useMask || weldedVerts[w].maxFreeWeight >= freeThresh;
			};
			if (config.requireClothBones) {
				for (uint32_t w = 0; w < weldedCount; ++w) {
					if (visited[w] || weldedVerts[w].maxClothBoneWeight < freeThresh || !isUnpinnedCandidate(w)) continue;
					bfsQueue.clear(); bfsQueue.push_back(w); visited[w] = 1;
					uint32_t strongSeeds = 0;
					for (size_t qi = 0; qi < bfsQueue.size(); ++qi) {
						const uint32_t cur = bfsQueue[qi];
						if (weldedVerts[cur].maxClothBoneWeight >= std::max(kSeedClothWeightThreshold, freeThresh)) ++strongSeeds;
						for (uint32_t nb : weldedAdj[cur]) {
							if (!visited[nb] && isUnpinnedCandidate(nb)) { visited[nb] = 1; bfsQueue.push_back(nb); }
						}
					}
					if (bfsQueue.size() >= minClusterSize && strongSeeds >= 4)
						for (uint32_t v : bfsQueue) isFreeWelded[v] = 1;
				}
			} else {
				for (uint32_t w = 0; w < weldedCount; ++w) {
					if (visited[w] || !isUnpinnedCandidate(w)) continue;
					bfsQueue.clear(); bfsQueue.push_back(w); visited[w] = 1;
					for (size_t qi = 0; qi < bfsQueue.size(); ++qi) {
						for (uint32_t nb : weldedAdj[bfsQueue[qi]]) {
							if (!visited[nb] && isUnpinnedCandidate(nb)) { visited[nb] = 1; bfsQueue.push_back(nb); }
						}
					}
					if (bfsQueue.size() >= minClusterSize)
						for (uint32_t v : bfsQueue) isFreeWelded[v] = 1;
				}
			}
		} else {
			for (uint32_t w = 0; w < weldedCount; ++w) {
				if (visited[w] || weldedVerts[w].maxFreeWeight < freeThresh) continue;
				bfsQueue.clear(); bfsQueue.push_back(w); visited[w] = 1;
				uint32_t strongSeeds = 0;
				for (size_t qi = 0; qi < bfsQueue.size(); ++qi) {
					const uint32_t cur = bfsQueue[qi];
					if (weldedVerts[cur].maxFreeWeight >= std::max(kSeedClothWeightThreshold, freeThresh)) ++strongSeeds;
					for (uint32_t nb : weldedAdj[cur]) {
						if (!visited[nb] && weldedVerts[nb].maxFreeWeight >= freeThresh) { visited[nb] = 1; bfsQueue.push_back(nb); }
					}
				}
				const uint32_t reqSeeds = (config.pinMode == PinMode::Mask || config.pinMode == PinMode::SmpXml) ? 4u : 8u;
				if (bfsQueue.size() >= minClusterSize && strongSeeds >= reqSeeds)
					for (uint32_t v : bfsQueue) isFreeWelded[v] = 1;
			}
		}

		// 4. Active sim subset + pinned 1-ring boundary
		std::vector<uint8_t> isActiveWelded(weldedCount, 0);
		std::vector<uint32_t> pinnedSeeds;
		if (config.pinMode != PinMode::TopZ) {
			for (uint32_t w = 0; w < weldedCount; ++w) {
				if (!isFreeWelded[w]) continue;
				isActiveWelded[w] = 1;
				for (uint32_t nb : weldedAdj[w]) {
					if (!isFreeWelded[nb] && !isActiveWelded[nb]) {
						isActiveWelded[nb] = 1;
						pinnedSeeds.push_back(nb);
					}
				}
			}
		} else {
			for (uint32_t w = 0; w < weldedCount; ++w)
				if (isFreeWelded[w]) isActiveWelded[w] = 1;
		}
		if (pinnedSeeds.empty()) {
			float maxZ = -FLT_MAX;
			for (uint32_t w = 0; w < weldedCount; ++w)
				if (isFreeWelded[w]) maxZ = std::max(maxZ, weldedVerts[w].pos.z);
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
			if (!isActiveWelded[w]) continue;
			weldedToActive[w] = static_cast<uint32_t>(activeToWelded.size());
			activeToWelded.push_back(w);
			if (isFreeWelded[w]) ++freeSimCount;
		}
		const uint32_t originalSimCount = static_cast<uint32_t>(activeToWelded.size());
		if (freeSimCount == 0 || originalSimCount == 0) {
			res.error = "No free cloth vertices survived clustering";
			return res;
		}

		// 4a. Triangle shell segmentation
		std::vector<std::array<uint32_t, 3>> origActiveTris;
		std::vector<float3> origTriNormals;
		std::vector<float> origTriAreas;
		std::vector<std::vector<uint32_t>> renderVertOrigTris(renderVertexCount);
		origActiveTris.reserve(totalTriCount);

		for (uint32_t t = 0; t < totalTriCount; ++t) {
			const uint32_t r0 = renderTriangles[t * 3 + 0];
			const uint32_t r1 = renderTriangles[t * 3 + 1];
			const uint32_t r2 = renderTriangles[t * 3 + 2];
			const uint32_t a0 = weldedToActive[renderToWelded[r0]];
			const uint32_t a1 = weldedToActive[renderToWelded[r1]];
			const uint32_t a2 = weldedToActive[renderToWelded[r2]];
			if (a0 == kInvalidSimIndex || a1 == kInvalidSimIndex || a2 == kInvalidSimIndex) continue;
			if (a0 == a1 || a1 == a2 || a2 == a0) continue;
			const float3& p0 = weldedVerts[activeToWelded[a0]].pos;
			const float3& p1 = weldedVerts[activeToWelded[a1]].pos;
			const float3& p2 = weldedVerts[activeToWelded[a2]].pos;
			const float3 cr = detail::Cross3(detail::Sub3(p1, p0), detail::Sub3(p2, p0));
			const float area2 = std::sqrt(detail::LenSq3(cr));
			const uint32_t tid = static_cast<uint32_t>(origActiveTris.size());
			origActiveTris.push_back({ a0, a1, a2 });
			origTriNormals.push_back(detail::SafeNormalize(cr, { 0.0f, -1.0f, 0.0f }));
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
			origEdgeTris[detail::MakeEdgeKey(tr[0], tr[1])].push_back(t);
			origEdgeTris[detail::MakeEdgeKey(tr[1], tr[2])].push_back(t);
			origEdgeTris[detail::MakeEdgeKey(tr[2], tr[0])].push_back(t);
		}

		std::vector<uint32_t> origTriShell(origActiveTriCount, kInvalidSimIndex);
		uint32_t numShells = 0;
		{
			std::vector<uint32_t> tq;
			tq.reserve(origActiveTriCount);
			for (uint32_t seed = 0; seed < origActiveTriCount; ++seed) {
				if (origTriShell[seed] != kInvalidSimIndex) continue;
				const uint32_t sid = numShells++;
				origTriShell[seed] = sid;
				tq.clear(); tq.push_back(seed);
				for (size_t qi = 0; qi < tq.size(); ++qi) {
					const uint32_t cur = tq[qi];
					const auto& tr = origActiveTris[cur];
					const float3& curN = origTriNormals[cur];
					const uint32_t edges[3][2] = { { tr[0], tr[1] }, { tr[1], tr[2] }, { tr[2], tr[0] } };
					for (const auto& e : edges) {
						if (!isFreeWelded[activeToWelded[e[0]]] && !isFreeWelded[activeToWelded[e[1]]]) continue;
						auto eit = origEdgeTris.find(detail::MakeEdgeKey(e[0], e[1]));
						if (eit == origEdgeTris.end()) continue;
						for (uint32_t nb : eit->second) {
							if (origTriShell[nb] != kInvalidSimIndex) continue;
							if (detail::Dot3(curN, origTriNormals[nb]) >= -0.15f) {
								origTriShell[nb] = sid;
								tq.push_back(nb);
							}
						}
					}
				}
			}
		}

		std::vector<uint32_t> renderVertShell(renderVertexCount, kInvalidSimIndex);
		for (uint32_t vi = 0; vi < renderVertexCount; ++vi) {
			const auto& inc = renderVertOrigTris[vi];
			if (inc.empty()) continue;
			const float3 nBind{ renderVerts[vi].NormalBind.x, renderVerts[vi].NormalBind.y, renderVerts[vi].NormalBind.z };
			float bestDot = -FLT_MAX;
			uint32_t bestShell = origTriShell[inc.front()];
			for (uint32_t tid : inc) {
				const float d = detail::Dot3(origTriNormals[tid], nBind);
				if (d > bestDot) { bestDot = d; bestShell = origTriShell[tid]; }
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
				if (isFreeWelded[w]) { sx += weldedVerts[w].pos.x; sy += weldedVerts[w].pos.y; ++cnt; }
			}
			if (cnt > 0) { meshCx = static_cast<float>(sx / cnt); meshCy = static_cast<float>(sy / cnt); }
		}

		if (numShells > 1) {
			std::vector<std::vector<uint32_t>> shellFreeSeen(numShells);
			for (uint32_t s = 0; s < numShells; ++s) shells[s].boneSig.assign(boneCount, 0.0f);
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
				const float3 c = detail::Scale3(detail::Add3(detail::Add3(p0, p1), p2), 1.0f / 3.0f);
				sh.zMin = std::min({ sh.zMin, p0.z, p1.z, p2.z });
				sh.zMax = std::max({ sh.zMax, p0.z, p1.z, p2.z });
				const float3 rad = detail::SafeNormalize({ c.x - meshCx, c.y - meshCy, 0.0f }, { 0.0f, -1.0f, 0.0f });
				sh.outwardScore += detail::Dot3(origTriNormals[t], rad) * area;
				for (int k = 0; k < 3; ++k)
					if (isFreeWelded[activeToWelded[tr[k]]]) shellFreeSeen[sid].push_back(tr[k]);
			}
			for (uint32_t s = 0; s < numShells; ++s) {
				auto& sh = shells[s];
				if (sh.totalArea > 1e-6f) sh.outwardScore /= sh.totalArea;
				auto& fv = shellFreeSeen[s];
				std::sort(fv.begin(), fv.end());
				fv.erase(std::unique(fv.begin(), fv.end()), fv.end());
				sh.freeVerts = std::move(fv);
				for (uint32_t a : sh.freeVerts) {
					const auto& rep = renderVerts[weldedVerts[activeToWelded[a]].repRenderVert];
					for (int k = 0; k < 4; ++k) {
						const uint32_t bi = rep.BoneIndices[k];
						if (bi < boneCount)
							sh.boneSig[bi] += (k == 0 ? rep.BoneWeights.x : k == 1 ? rep.BoneWeights.y : k == 2 ? rep.BoneWeights.z : rep.BoneWeights.w);
					}
				}
				float n2 = 0.0f;
				for (float v : sh.boneSig) n2 += v * v;
				if (n2 > 1e-8f) {
					const float invN = 1.0f / std::sqrt(n2);
					for (float& v : sh.boneSig) v *= invN;
				}
			}
		} else if (numShells == 1) {
			shells[0].triCount = origActiveTriCount;
			for (float a : origTriAreas) shells[0].totalArea += a;
		}

		// Compute shell inspect metadata on active triangles
		{
			std::vector<uint32_t> activeTriFlat;
			std::vector<uint32_t> activeTriShell;
			activeTriFlat.reserve(origActiveTriCount * 3u);
			activeTriShell.reserve(origActiveTriCount);
			for (uint32_t t = 0; t < totalTriCount; ++t) {
				const uint32_t r0 = renderTriangles[t * 3 + 0];
				const uint32_t r1 = renderTriangles[t * 3 + 1];
				const uint32_t r2 = renderTriangles[t * 3 + 2];
				const uint32_t a0 = weldedToActive[renderToWelded[r0]];
				const uint32_t a1 = weldedToActive[renderToWelded[r1]];
				const uint32_t a2 = weldedToActive[renderToWelded[r2]];
				if (a0 == kInvalidSimIndex || a1 == kInvalidSimIndex || a2 == kInvalidSimIndex || a0 == a1 || a1 == a2 || a2 == a0)
					continue;
				const uint32_t tid = static_cast<uint32_t>(activeTriShell.size());
				activeTriFlat.push_back(r0);
				activeTriFlat.push_back(r1);
				activeTriFlat.push_back(r2);
				activeTriShell.push_back(origTriShell[tid]);
			}
			ComputeShellInspectMetadata(renderVerts, uvs, activeTriFlat, activeTriShell, numShells, res.shells);
		}

		auto buildShellSpatialGrid = [&](const std::vector<std::array<uint32_t, 3>>& tris, const auto& getPos, float cellSize, float cellPad) {
			std::unordered_map<detail::WeldKey, std::vector<uint32_t>, detail::WeldKeyHash> grid;
			for (uint32_t ti = 0; ti < tris.size(); ++ti) {
				const auto& tr = tris[ti];
				const float3 r0 = getPos(tr[0]), r1 = getPos(tr[1]), r2 = getPos(tr[2]);
				const int32_t minX = static_cast<int32_t>(std::floor((std::min({ r0.x, r1.x, r2.x }) - cellPad) / cellSize));
				const int32_t maxX = static_cast<int32_t>(std::floor((std::max({ r0.x, r1.x, r2.x }) + cellPad) / cellSize));
				const int32_t minY = static_cast<int32_t>(std::floor((std::min({ r0.y, r1.y, r2.y }) - cellPad) / cellSize));
				const int32_t maxY = static_cast<int32_t>(std::floor((std::max({ r0.y, r1.y, r2.y }) + cellPad) / cellSize));
				const int32_t minZ = static_cast<int32_t>(std::floor((std::min({ r0.z, r1.z, r2.z }) - cellPad) / cellSize));
				const int32_t maxZ = static_cast<int32_t>(std::floor((std::max({ r0.z, r1.z, r2.z }) + cellPad) / cellSize));
				for (int32_t gx = minX; gx <= maxX; ++gx)
					for (int32_t gy = minY; gy <= maxY; ++gy)
						for (int32_t gz = minZ; gz <= maxZ; ++gz)
							grid[{ gx, gy, gz }].push_back(ti);
			}
			return grid;
		};

		// 4a-2. AutoUnifiedProxy slave shell collapsing
		std::vector<uint32_t> driverOf(numShells);
		std::iota(driverOf.begin(), driverOf.end(), 0u);
		std::vector<uint8_t> shellIsBackLining(numShells, 0u);
		uint32_t collapsedSlaveCount = 0;

		if (numShells > 1 && config.layerCouplingMode == LayerCouplingMode::AutoUnifiedProxy) {
			constexpr float kShellCellSize = 6.0f;
			constexpr float kShellCellPad = 3.0f;
			constexpr float kMaxLayerDistSq = 8.5f * 8.5f;

			auto getOrigPos = [&](uint32_t a) -> float3 { return weldedVerts[activeToWelded[a]].pos; };
			auto origGrid = buildShellSpatialGrid(origActiveTris, getOrigPos, kShellCellSize, kShellCellPad);

			std::vector<std::unordered_map<uint32_t, float3>> shellVertNorms(numShells);
			for (uint32_t t = 0; t < origActiveTriCount; ++t) {
				const uint32_t sid = origTriShell[t];
				const auto& tr = origActiveTris[t];
				const float3 wn = detail::Scale3(origTriNormals[t], origTriAreas[t]);
				for (int k = 0; k < 3; ++k)
					shellVertNorms[sid][tr[k]] = detail::Add3(shellVertNorms[sid][tr[k]], wn);
			}

			struct CoverageStats { uint32_t hits = 0; float distSum = 0.0f; float ndotSum = 0.0f; };
			std::vector<std::vector<CoverageStats>> cov(numShells, std::vector<CoverageStats>(numShells));
			std::vector<uint32_t> sampleCounts(numShells, 0u);

			for (uint32_t s = 0; s < numShells; ++s) {
				const auto& fv = shells[s].freeVerts;
				if (fv.empty()) continue;
				const size_t nFree = fv.size();
				const size_t sampleStride = std::max<size_t>(1, nFree / 256);
				uint32_t numSamples = 0;
				for (size_t si = 0; si < nFree; si += sampleStride) {
					const uint32_t a = fv[si];
					const float3 p = getOrigPos(a);
					float3 ns{ 0.0f, -1.0f, 0.0f };
					if (auto nit = shellVertNorms[s].find(a); nit != shellVertNorms[s].end())
						ns = detail::SafeNormalize(nit->second, ns);
					++numSamples;

					std::unordered_map<uint32_t, std::pair<float, float>> bestPerTarget;
					const int32_t cx = static_cast<int32_t>(std::floor(p.x / kShellCellSize));
					const int32_t cy = static_cast<int32_t>(std::floor(p.y / kShellCellSize));
					const int32_t cz = static_cast<int32_t>(std::floor(p.z / kShellCellSize));
					for (int32_t dx = -1; dx <= 1; ++dx)
						for (int32_t dy = -1; dy <= 1; ++dy)
							for (int32_t dz = -1; dz <= 1; ++dz) {
								if (auto git = origGrid.find({ cx + dx, cy + dy, cz + dz }); git != origGrid.end()) {
									for (uint32_t ti : git->second) {
										const uint32_t ts = origTriShell[ti];
										if (ts == s || ts >= numShells) continue;
										const auto& tr = origActiveTris[ti];
										float u = 0, v = 0; float3 cp{};
										const float d2 = detail::ClosestPointOnTriangle(p, getOrigPos(tr[0]), getOrigPos(tr[1]), getOrigPos(tr[2]), u, v, cp);
										if (d2 > kMaxLayerDistSq) continue;
										auto it = bestPerTarget.find(ts);
										if (it == bestPerTarget.end() || d2 < it->second.first)
											bestPerTarget[ts] = { d2, detail::Dot3(ns, origTriNormals[ti]) };
									}
								}
							}
					for (const auto& [ts, info] : bestPerTarget) {
						auto& cs = cov[s][ts];
						cs.hits++; cs.distSum += std::sqrt(info.first); cs.ndotSum += info.second;
					}
				}
				sampleCounts[s] = numSamples;
			}

			auto boneCosSim = [&](uint32_t a, uint32_t b) -> float {
				const auto& va = shells[a].boneSig;
				const auto& vb = shells[b].boneSig;
				if (va.empty() || vb.empty()) return 1.0f;
				float dot = 0, na = 0, nb = 0;
				for (size_t i = 0; i < va.size(); ++i) { dot += va[i] * vb[i]; na += va[i] * va[i]; nb += vb[i] * vb[i]; }
				if (na < 1e-6f || nb < 1e-6f) return 1.0f;
				return dot / std::sqrt(na * nb);
			};

			for (uint32_t s = 0; s < numShells; ++s) {
				if (sampleCounts[s] == 0) continue;
				const auto& ss = shells[s];
				uint32_t bestDriver = s;
				float bestOverlap = 0.0f;
				bool bestBackLining = false;
				for (uint32_t t = 0; t < numShells; ++t) {
					if (t == s || sampleCounts[t] == 0) continue;
					const auto& cs = cov[s][t];
					if (cs.hits == 0) continue;
					const auto& st = shells[t];
					const float overlapST = static_cast<float>(cs.hits) / static_cast<float>(sampleCounts[s]);
					const float overlapTS = static_cast<float>(cov[t][s].hits) / static_cast<float>(sampleCounts[t]);
					const float avgDist = cs.distSum / static_cast<float>(cs.hits);
					const float avgNdot = cs.ndotSum / static_cast<float>(cs.hits);
					const float bCos = boneCosSim(s, t);
					bool qualifies = false, backLining = false;
					if (avgNdot < -0.25f && overlapST >= 0.40f && avgDist <= 5.0f) {
						const bool tOutranks = (st.outwardScore > ss.outwardScore + 0.05f) ||
						                       (std::abs(st.outwardScore - ss.outwardScore) <= 0.05f &&
						                           (st.totalArea > ss.totalArea || (st.totalArea == ss.totalArea && t < s)));
						if (tOutranks) { qualifies = true; backLining = true; }
					} else if (avgNdot > 0.25f && overlapST >= 0.50f && avgDist <= 8.5f && (bCos >= 0.40f || avgDist <= 3.5f)) {
						const bool tOutranks = (overlapST > overlapTS + 0.08f) ||
						                       (std::abs(overlapST - overlapTS) <= 0.08f &&
						                           (st.totalArea > ss.totalArea || (st.totalArea == ss.totalArea && t < s)));
						if (tOutranks) { qualifies = true; backLining = false; }
					} else if (ss.triCount < 120 && overlapST >= 0.55f && avgDist <= 6.0f && st.totalArea > ss.totalArea * 2.0f) {
						qualifies = true; backLining = (avgNdot < -0.25f);
					}
					if (qualifies && overlapST > bestOverlap) {
						bestOverlap = overlapST; bestDriver = t; bestBackLining = backLining;
					}
				}
				if (bestDriver != s) {
					driverOf[s] = bestDriver;
					shellIsBackLining[s] = bestBackLining ? 1u : 0u;
				}
			}

			for (uint32_t s = 0; s < numShells; ++s) {
				uint32_t cur = driverOf[s], steps = 0;
				while (cur != driverOf[cur] && steps < numShells) { cur = driverOf[cur]; ++steps; }
				if (cur != s && driverOf[cur] == cur) driverOf[s] = cur;
				else if (cur == s) { driverOf[s] = s; shellIsBackLining[s] = 0u; }
			}
			for (uint32_t s = 0; s < numShells; ++s)
				if (driverOf[s] != s) ++collapsedSlaveCount;
		}

		// 4b. Driver subset & proxy decimation
		constexpr uint32_t kProxyTriggerThreshold = 896u;
		bool useProxyMesh = false;
		uint32_t activeSimCount = originalSimCount;
		std::vector<SimRestParticleGPU> simParticles;
		std::vector<float> particleComplianceScale;
		std::vector<float> simRawSelfColWeight;
		std::vector<float> simSeamFactor;
		std::vector<float> simAdaptiveCap;
		std::vector<SimTriangleGPU> clothTriangles;
		std::vector<uint32_t> proxyTriShell;
		std::vector<std::vector<uint32_t>> renderVertIncidentTris(renderVertexCount);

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
					geoDist[a] = 0.0f; tetherAnchor[a] = a; pq.push({ 0.0f, a }); ++seedCount;
				}
			}
			if (seedCount == 0) {
				float maxZ = -FLT_MAX;
				for (uint32_t a = 0; a < a_vertCount; ++a) maxZ = std::max(maxZ, a_pos[a].z);
				for (uint32_t a = 0; a < a_vertCount; ++a) {
					if (a_pos[a].z >= maxZ - 3.0f) { geoDist[a] = 0.0f; tetherAnchor[a] = a; pq.push({ 0.0f, a }); }
				}
			}
			while (!pq.empty()) {
				const auto [d, u] = pq.top(); pq.pop();
				if (d > geoDist[u]) continue;
				for (uint32_t v : a_adj[u]) {
					const float nd = d + detail::Dist3(a_pos[u], a_pos[v]);
					if (nd < geoDist[v]) { geoDist[v] = nd; tetherAnchor[v] = tetherAnchor[u]; pq.push({ nd, v }); }
				}
			}
			for (uint32_t a = 0; a < a_vertCount; ++a) {
				if (geoDist[a] == FLT_MAX) { geoDist[a] = 0.0f; tetherAnchor[a] = a; }
			}

			simParticles.assign(a_vertCount, SimRestParticleGPU{});
			particleComplianceScale.assign(a_vertCount, 1.0f);
			simRawSelfColWeight.assign(a_vertCount, 1.0f);
			simSeamFactor.assign(a_vertCount, 0.0f);
			simAdaptiveCap.assign(a_vertCount, 1.5f);
			const float scSeamFade = std::max(config.selfColSeamFade, 0.0f);
			std::vector<float> edgeLens;
			freeSimCount = 0;
			for (uint32_t a = 0; a < a_vertCount; ++a) {
				const bool isFree = (a_isFree[a] != 0) && (geoDist[a] > 0.0f);
				const float gd = geoDist[a];
				const float maskBackstop = useMask ? a_backstop[a] : 1.0f;
				const float maskStiff = useMask ? a_stiff[a] : 0.5f;
				const float maskWind = useMask ? a_wind[a] : 1.0f;
				const float rawSc = useSelfColMask ? std::clamp(a_selfCol[a], 0.0f, 1.0f) : 1.0f;
				simRawSelfColWeight[a] = rawSc;
				simSeamFactor[a] = isFree ? ((scSeamFade > 0.01f) ? detail::Smoothstep(0.0f, scSeamFade, gd) : 1.0f) : 0.0f;
				edgeLens.clear();
				for (uint32_t nb : a_adj[a]) {
					edgeLens.push_back(detail::Dist3(a_pos[a], a_pos[nb]));
				}
				float medEdge = 2.5f;
				if (!edgeLens.empty()) {
					const size_t mid = edgeLens.size() / 2;
					std::nth_element(edgeLens.begin(), edgeLens.begin() + static_cast<ptrdiff_t>(mid), edgeLens.end());
					medEdge = edgeLens[mid];
				}
				simAdaptiveCap[a] = std::clamp(0.55f * medEdge, 0.50f, 3.5f);
				const float maskMaxDistMult = useMask ? std::clamp(a_freeWt[a], 0.1f, 1.0f) : 1.0f;
				const float pinFeather = (config.pinMode == PinMode::PinBones) ? (0.30f + 0.70f * std::clamp(1.0f - a_pinWt[a] / pinThresh, 0.0f, 1.0f)) :
				                         (config.pinMode == PinMode::SmpXml) ? (0.25f + 0.75f * std::clamp(a_clothWt[a], 0.0f, 1.0f)) : 1.0f;
				particleComplianceScale[a] = useMask ? std::clamp(std::pow(0.25f, (maskStiff - 0.5f) * 2.0f), 0.15f, 3.0f) : 1.0f;
				const float invMass = isFree ? ((0.15f + 0.85f * detail::Smoothstep(0.0f, 5.0f, gd)) * pinFeather) : 0.0f;
				const float maxDist = isFree ? (gd * config.maxDistanceGeodesicScale * maskMaxDistMult * pinFeather) : 0.0f;
				const float tetherLen = isFree ? (gd * config.tetherGeodesicScale) : 0.0f;
				const float backstop = isFree ? (gd * 0.20f * config.backstopDepthScale * maskBackstop) : 0.0f;
				const float3 avgN = detail::SafeNormalize(a_norm[a], { 0.0f, -1.0f, 0.0f });

				SimRestParticleGPU sp{};
				sp.PosBind = { a_pos[a].x, a_pos[a].y, a_pos[a].z, invMass };
				sp.NormalBind = { avgN.x, avgN.y, avgN.z, maxDist };
				sp.TetherData = { tetherLen, backstop, isFree ? detail::Smoothstep(0.0f, 3.0f, gd) : 0.0f, std::clamp(maskWind, 0.0f, 2.0f) };
				sp.BoneWeights = a_boneWts[a];
				for (int k = 0; k < 4; ++k) sp.BoneIndices[k] = a_boneIdx[a][k];
				sp.TetherAnchor = isFree ? tetherAnchor[a] : kInvalidSimIndex;
				simParticles[a] = sp;
				if (isFree) ++freeSimCount;
			}
			return freeSimCount > 0;
		};

		const bool useDriverOnlySubset = (collapsedSlaveCount > 0);
		std::vector<uint32_t> subsetOrigTriIndices;
		subsetOrigTriIndices.reserve(origActiveTriCount);
		for (uint32_t t = 0; t < origActiveTriCount; ++t) {
			if (!useDriverOnlySubset || driverOf[origTriShell[t]] == origTriShell[t])
				subsetOrigTriIndices.push_back(t);
		}
		if (useDriverOnlySubset && subsetOrigTriIndices.empty()) {
			subsetOrigTriIndices.resize(origActiveTriCount);
			std::iota(subsetOrigTriIndices.begin(), subsetOrigTriIndices.end(), 0u);
			std::iota(driverOf.begin(), driverOf.end(), 0u);
			std::fill(shellIsBackLining.begin(), shellIsBackLining.end(), 0u);
			collapsedSlaveCount = 0;
		}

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
		const bool shouldDecimate = config.enableProxyMesh && subsetVertCount > kProxyTriggerThreshold;

		if (!shouldDecimate && collapsedSlaveCount > 0) {
			std::vector<float3> prxPos(subsetVertCount), prxNorm(subsetVertCount);
			std::vector<uint8_t> prxFree(subsetVertCount, 0);
			std::vector<float> prxBack(subsetVertCount, 1.0f), prxStiff(subsetVertCount, 0.5f), prxWind(subsetVertCount, 1.0f), prxSelfCol(subsetVertCount, 1.0f);
			std::vector<float> prxFreeWt(subsetVertCount, 1.0f), prxClothWt(subsetVertCount, 0.0f), prxPinWt(subsetVertCount, 0.0f);
			std::vector<float4> prxBoneWts(subsetVertCount);
			std::vector<std::array<uint32_t, 4>> prxBoneIdx(subsetVertCount);
			std::vector<std::vector<uint32_t>> prxAdj(subsetVertCount);
			std::vector<SimTriangleGPU> prxTris;
			std::vector<uint32_t> prxShells;
			for (uint32_t sa = 0; sa < subsetVertCount; ++sa) {
				const uint32_t w = activeToWelded[subsetToOrigActive[sa]];
				const auto& wa = weldedVerts[w];
				const auto& rep = renderVerts[wa.repRenderVert];
				const float invCnt = wa.count > 0 ? (1.0f / static_cast<float>(wa.count)) : 1.0f;
				prxPos[sa] = wa.pos;
				prxNorm[sa] = detail::SafeNormalize(wa.normalSum, { rep.NormalBind.x, rep.NormalBind.y, rep.NormalBind.z });
				prxFree[sa] = isFreeWelded[w];
				prxBack[sa] = useMask ? (wa.backstopSum * invCnt) : 1.0f;
				prxStiff[sa] = useMask ? (wa.stiffnessSum * invCnt) : 0.5f;
				prxWind[sa] = useMask ? (wa.windSum * invCnt) : 1.0f;
				prxSelfCol[sa] = useSelfColMask ? (wa.selfColSum * invCnt) : 1.0f;
				prxFreeWt[sa] = wa.maxFreeWeight; prxClothWt[sa] = wa.maxClothBoneWeight; prxPinWt[sa] = wa.maxPinBoneWeight;
				prxBoneWts[sa] = rep.BoneWeights;
				for (int k = 0; k < 4; ++k) prxBoneIdx[sa][k] = rep.BoneIndices[k];
			}
			for (uint32_t ot : subsetOrigTriIndices) {
				const auto& tr = origActiveTris[ot];
				const uint32_t s0 = origActiveToSubset[tr[0]], s1 = origActiveToSubset[tr[1]], s2 = origActiveToSubset[tr[2]];
				prxTris.push_back({ s0, s1, s2, 0u });
				prxShells.push_back(origTriShell[ot]);
				prxAdj[s0].push_back(s1); prxAdj[s0].push_back(s2);
				prxAdj[s1].push_back(s0); prxAdj[s1].push_back(s2);
				prxAdj[s2].push_back(s0); prxAdj[s2].push_back(s1);
			}
			for (auto& adj : prxAdj) { std::sort(adj.begin(), adj.end()); adj.erase(std::unique(adj.begin(), adj.end()), adj.end()); }
			if (!prxTris.empty() && computeTethersAndParticles(subsetVertCount, prxPos, prxNorm, prxFree, prxBack, prxStiff, prxWind, prxSelfCol, prxFreeWt, prxClothWt, prxPinWt, prxBoneWts, prxBoneIdx, prxAdj)) {
				useProxyMesh = true; activeSimCount = subsetVertCount;
				clothTriangles = std::move(prxTris); proxyTriShell = std::move(prxShells);
			}
		}

		if (!useProxyMesh && shouldDecimate) {
			struct PVert {
				float3 pos{}, norm{};
				float backstop = 1.0f, stiff = 0.5f, wind = 1.0f, selfCol = 1.0f, freeWt = 1.0f, clothWt = 0.0f, pinWt = 0.0f;
				float4 boneWeights{};
				std::array<uint32_t, 4> boneIdx{};
				bool pinned = false, boundary = false, alive = true;
				uint32_t version = 0;
				std::vector<uint32_t> tris;
			};
			struct PTri { uint32_t v[3]{}; float3 normal{}; uint32_t shellId = 0; bool alive = true; };

			std::vector<PVert> pVerts(subsetVertCount);
			for (uint32_t sa = 0; sa < subsetVertCount; ++sa) {
				const uint32_t w = activeToWelded[subsetToOrigActive[sa]];
				const auto& wa = weldedVerts[w];
				const auto& rep = renderVerts[wa.repRenderVert];
				const float invCnt = wa.count > 0 ? (1.0f / static_cast<float>(wa.count)) : 1.0f;
				auto& pv = pVerts[sa];
				pv.pos = wa.pos;
				pv.norm = detail::SafeNormalize(wa.normalSum, { rep.NormalBind.x, rep.NormalBind.y, rep.NormalBind.z });
				pv.backstop = useMask ? (wa.backstopSum * invCnt) : 1.0f;
				pv.stiff = useMask ? (wa.stiffnessSum * invCnt) : 0.5f;
				pv.wind = useMask ? (wa.windSum * invCnt) : 1.0f;
				pv.selfCol = useSelfColMask ? (wa.selfColSum * invCnt) : 1.0f;
				pv.freeWt = wa.maxFreeWeight; pv.clothWt = wa.maxClothBoneWeight; pv.pinWt = wa.maxPinBoneWeight;
				pv.boneWeights = rep.BoneWeights;
				for (int k = 0; k < 4; ++k) pv.boneIdx[k] = rep.BoneIndices[k];
				pv.pinned = (isFreeWelded[w] == 0);
			}

			std::vector<PTri> pTris;
			std::unordered_map<uint64_t, uint32_t> edgeTriCnt;
			pTris.reserve(subsetOrigTriIndices.size());
			for (uint32_t ot : subsetOrigTriIndices) {
				const auto& tr = origActiveTris[ot];
				const uint32_t a0 = origActiveToSubset[tr[0]], a1 = origActiveToSubset[tr[1]], a2 = origActiveToSubset[tr[2]];
				if (a0 == kInvalidSimIndex || a1 == kInvalidSimIndex || a2 == kInvalidSimIndex || a0 == a1 || a1 == a2 || a2 == a0) continue;
				const float3 n = detail::SafeNormalize(detail::Cross3(detail::Sub3(pVerts[a1].pos, pVerts[a0].pos), detail::Sub3(pVerts[a2].pos, pVerts[a0].pos)), { 0.0f, 0.0f, 1.0f });
				const uint32_t tid = static_cast<uint32_t>(pTris.size());
				pTris.push_back({ { a0, a1, a2 }, n, origTriShell[ot], true });
				pVerts[a0].tris.push_back(tid); pVerts[a1].tris.push_back(tid); pVerts[a2].tris.push_back(tid);
				++edgeTriCnt[detail::MakeEdgeKey(a0, a1)];
				++edgeTriCnt[detail::MakeEdgeKey(a1, a2)];
				++edgeTriCnt[detail::MakeEdgeKey(a2, a0)];
			}
			for (const auto& [ek, cnt] : edgeTriCnt) {
				if (cnt == 1) {
					pVerts[static_cast<uint32_t>(ek >> 32)].boundary = true;
					pVerts[static_cast<uint32_t>(ek & 0xFFFFFFFFu)].boundary = true;
				}
			}

			struct CollapseCandidate {
				float cost = 0.0f; uint32_t src = 0, dst = 0, verSrc = 0, verDst = 0;
				bool operator>(const CollapseCandidate& o) const { return cost > o.cost; }
			};
			std::priority_queue<CollapseCandidate, std::vector<CollapseCandidate>, std::greater<CollapseCandidate>> pq;
			auto evalEdge = [&](uint32_t u, uint32_t v, CollapseCandidate& out) -> bool {
				if (u == v || !pVerts[u].alive || !pVerts[v].alive || (pVerts[u].pinned && pVerts[v].pinned)) return false;
				uint32_t src = u, dst = v;
				if (pVerts[u].pinned) { src = v; dst = u; }
				else if (pVerts[v].pinned) { src = u; dst = v; }
				else if (pVerts[u].boundary && !pVerts[v].boundary) { src = v; dst = u; }
				else if (!pVerts[u].boundary && pVerts[v].boundary) { src = u; dst = v; }
				else if (pVerts[u].tris.size() > pVerts[v].tris.size()) { src = v; dst = u; }
				const float lenSq = detail::LenSq3(detail::Sub3(pVerts[src].pos, pVerts[dst].pos));
				const float bndPen = (pVerts[src].boundary || pVerts[dst].boundary) ? 4.0f : 1.0f;
				const float normPen = 1.0f + 4.0f * (1.0f - std::max(0.0f, detail::Dot3(pVerts[src].norm, pVerts[dst].norm)));
				const float seamPen = (pVerts[src].pinned || pVerts[dst].pinned) ? 2.5f : 1.0f;
				out = { lenSq * bndPen * normPen * seamPen, src, dst, pVerts[src].version, pVerts[dst].version };
				return true;
			};
			for (const auto& [ek, cnt] : edgeTriCnt) {
				CollapseCandidate c{};
				if (evalEdge(static_cast<uint32_t>(ek >> 32), static_cast<uint32_t>(ek & 0xFFFFFFFFu), c)) pq.push(c);
			}

			const uint32_t targetVerts = std::clamp(config.proxyTargetParticles, 256u, 960u);
			uint32_t aliveVerts = subsetVertCount;
			while (aliveVerts > targetVerts && !pq.empty()) {
				const auto cand = pq.top(); pq.pop();
				auto& vSrc = pVerts[cand.src]; auto& vDst = pVerts[cand.dst];
				if (!vSrc.alive || !vDst.alive || vSrc.pinned || vSrc.version != cand.verSrc || vDst.version != cand.verDst) continue;
				const bool moveDst = (!vDst.pinned && !vDst.boundary && !vSrc.boundary);
				const float3 newPos = moveDst ? detail::Scale3(detail::Add3(vSrc.pos, vDst.pos), 0.5f) : vDst.pos;
				uint32_t sharedTris = 0; bool reject = false;
				if (vSrc.tris.size() + vDst.tris.size() > 20) continue;
				for (uint32_t tid : vSrc.tris) {
					const auto& tr = pTris[tid];
					if (!tr.alive) continue;
					if (tr.v[0] == cand.dst || tr.v[1] == cand.dst || tr.v[2] == cand.dst) { ++sharedTris; continue; }
					uint32_t nv[3] = { tr.v[0], tr.v[1], tr.v[2] };
					for (int k = 0; k < 3; ++k) if (nv[k] == cand.src) nv[k] = cand.dst;
					const float3 q0 = (nv[0] == cand.dst) ? newPos : pVerts[nv[0]].pos;
					const float3 q1 = (nv[1] == cand.dst) ? newPos : pVerts[nv[1]].pos;
					const float3 q2 = (nv[2] == cand.dst) ? newPos : pVerts[nv[2]].pos;
					const float3 cr = detail::Cross3(detail::Sub3(q1, q0), detail::Sub3(q2, q0));
					if (detail::LenSq3(cr) < 1e-8f || detail::Dot3(detail::SafeNormalize(cr, tr.normal), tr.normal) < 0.35f) { reject = true; break; }
				}
				if (reject || sharedTris == 0 || sharedTris > 2) continue;
				if (moveDst) {
					for (uint32_t tid : vDst.tris) {
						const auto& tr = pTris[tid];
						if (!tr.alive || tr.v[0] == cand.src || tr.v[1] == cand.src || tr.v[2] == cand.src) continue;
						const float3 q0 = (tr.v[0] == cand.dst) ? newPos : pVerts[tr.v[0]].pos;
						const float3 q1 = (tr.v[1] == cand.dst) ? newPos : pVerts[tr.v[1]].pos;
						const float3 q2 = (tr.v[2] == cand.dst) ? newPos : pVerts[tr.v[2]].pos;
						const float3 cr = detail::Cross3(detail::Sub3(q1, q0), detail::Sub3(q2, q0));
						if (detail::LenSq3(cr) < 1e-8f || detail::Dot3(detail::SafeNormalize(cr, tr.normal), tr.normal) < 0.35f) { reject = true; break; }
					}
					if (reject) continue;
				}
				if (moveDst) {
					vDst.pos = newPos;
					vDst.norm = detail::SafeNormalize(detail::Add3(vDst.norm, vSrc.norm), vDst.norm);
					vDst.backstop = 0.5f * (vDst.backstop + vSrc.backstop);
					vDst.stiff = 0.5f * (vDst.stiff + vSrc.stiff);
					vDst.wind = 0.5f * (vDst.wind + vSrc.wind);
					vDst.selfCol = 0.5f * (vDst.selfCol + vSrc.selfCol);
					vDst.freeWt = std::max(vDst.freeWt, vSrc.freeWt);
					vDst.clothWt = std::max(vDst.clothWt, vSrc.clothWt);
					vDst.pinWt = std::max(vDst.pinWt, vSrc.pinWt);
				}
				vDst.boundary = vDst.boundary || vSrc.boundary;
				vSrc.alive = false; ++vDst.version; --aliveVerts;
				for (uint32_t tid : vSrc.tris) {
					auto& tr = pTris[tid];
					if (!tr.alive) continue;
					bool hasDst = false;
					for (int k = 0; k < 3; ++k) { if (tr.v[k] == cand.src) tr.v[k] = cand.dst; if (tr.v[k] == cand.dst) hasDst = true; }
					if (tr.v[0] == tr.v[1] || tr.v[1] == tr.v[2] || tr.v[2] == tr.v[0]) tr.alive = false;
					else if (hasDst) {
						tr.normal = detail::SafeNormalize(detail::Cross3(detail::Sub3(pVerts[tr.v[1]].pos, pVerts[tr.v[0]].pos), detail::Sub3(pVerts[tr.v[2]].pos, pVerts[tr.v[0]].pos)), tr.normal);
						vDst.tris.push_back(tid);
					}
				}
				std::vector<uint32_t> aliveDstTris;
				for (uint32_t tid : vDst.tris) {
					if (pTris[tid].alive && std::find(aliveDstTris.begin(), aliveDstTris.end(), tid) == aliveDstTris.end()) {
						pTris[tid].normal = detail::SafeNormalize(detail::Cross3(detail::Sub3(pVerts[pTris[tid].v[1]].pos, pVerts[pTris[tid].v[0]].pos), detail::Sub3(pVerts[pTris[tid].v[2]].pos, pVerts[pTris[tid].v[0]].pos)), pTris[tid].normal);
						aliveDstTris.push_back(tid);
					}
				}
				vDst.tris = std::move(aliveDstTris);
				std::vector<uint32_t> nbs;
				for (uint32_t tid : vDst.tris)
					for (int k = 0; k < 3; ++k)
						if (pTris[tid].v[k] != cand.dst && std::find(nbs.begin(), nbs.end(), pTris[tid].v[k]) == nbs.end()) nbs.push_back(pTris[tid].v[k]);
				for (uint32_t nb : nbs) { CollapseCandidate nc{}; if (evalEdge(cand.dst, nb, nc)) pq.push(nc); }
			}

			std::vector<uint32_t> oldToNew(subsetVertCount, kInvalidSimIndex);
			std::vector<float3> prxPos, prxNorm;
			std::vector<uint8_t> prxFree;
			std::vector<float> prxBack, prxStiff, prxWind, prxSelfCol, prxFreeWt, prxClothWt, prxPinWt;
			std::vector<float4> prxBoneWts;
			std::vector<std::array<uint32_t, 4>> prxBoneIdx;
			std::vector<SimTriangleGPU> prxTris;
			std::vector<uint32_t> prxShells;
			for (const auto& tr : pTris) {
				if (!tr.alive) continue;
				uint32_t nv[3]{};
				for (int k = 0; k < 3; ++k) {
					const uint32_t ov = tr.v[k];
					if (oldToNew[ov] == kInvalidSimIndex) {
						oldToNew[ov] = static_cast<uint32_t>(prxPos.size());
						const auto& pv = pVerts[ov];
						prxPos.push_back(pv.pos); prxNorm.push_back(pv.norm); prxFree.push_back(pv.pinned ? 0u : 1u);
						prxBack.push_back(pv.backstop); prxStiff.push_back(pv.stiff); prxWind.push_back(pv.wind); prxSelfCol.push_back(pv.selfCol);
						prxFreeWt.push_back(pv.freeWt); prxClothWt.push_back(pv.clothWt); prxPinWt.push_back(pv.pinWt);
						prxBoneWts.push_back(pv.boneWeights); prxBoneIdx.push_back(pv.boneIdx);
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
				for (auto& adj : prxAdj) { std::sort(adj.begin(), adj.end()); adj.erase(std::unique(adj.begin(), adj.end()), adj.end()); }
				if (computeTethersAndParticles(prxCount, prxPos, prxNorm, prxFree, prxBack, prxStiff, prxWind, prxSelfCol, prxFreeWt, prxClothWt, prxPinWt, prxBoneWts, prxBoneIdx, prxAdj)) {
					useProxyMesh = true; activeSimCount = prxCount;
					clothTriangles = std::move(prxTris); proxyTriShell = std::move(prxShells);
				}
			}
		}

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
				dirNorm[a] = detail::SafeNormalize(wa.normalSum, { rep.NormalBind.x, rep.NormalBind.y, rep.NormalBind.z });
				dirFree[a] = isFreeWelded[w];
				dirBack[a] = useMask ? (wa.backstopSum * invCnt) : 1.0f;
				dirStiff[a] = useMask ? (wa.stiffnessSum * invCnt) : 0.5f;
				dirWind[a] = useMask ? (wa.windSum * invCnt) : 1.0f;
				dirSelfCol[a] = useSelfColMask ? (wa.selfColSum * invCnt) : 1.0f;
				dirFreeWt[a] = wa.maxFreeWeight; dirClothWt[a] = wa.maxClothBoneWeight; dirPinWt[a] = wa.maxPinBoneWeight;
				dirBoneWts[a] = rep.BoneWeights;
				for (int k = 0; k < 4; ++k) dirBoneIdx[a][k] = rep.BoneIndices[k];
				for (uint32_t wv : weldedAdj[w]) {
					const uint32_t v = weldedToActive[wv];
					if (v != kInvalidSimIndex) dirAdj[a].push_back(v);
				}
			}
			if (!computeTethersAndParticles(activeSimCount, dirPos, dirNorm, dirFree, dirBack, dirStiff, dirWind, dirSelfCol, dirFreeWt, dirClothWt, dirPinWt, dirBoneWts, dirBoneIdx, dirAdj)) {
				res.error = "No free sim particles on direct mesh";
				return res;
			}
			clothTriangles.reserve(origActiveTriCount);
			proxyTriShell.reserve(origActiveTriCount);
			for (uint32_t t = 0; t < origActiveTriCount; ++t) {
				clothTriangles.push_back({ origActiveTris[t][0], origActiveTris[t][1], origActiveTris[t][2], 0u });
				proxyTriShell.push_back(origTriShell[t]);
			}
			for (uint32_t vi = 0; vi < renderVertexCount; ++vi)
				renderVertIncidentTris[vi] = renderVertOrigTris[vi];
		}

		// 7. Stretch + bend edges
		struct EdgeInfo { uint32_t oppV0 = kInvalidSimIndex, oppV1 = kInvalidSimIndex, triCount = 0; };
		std::unordered_map<uint64_t, EdgeInfo> edgeMap;
		for (const auto& tr : clothTriangles) {
			auto reg = [&](uint32_t e0, uint32_t e1, uint32_t opp) {
				auto& info = edgeMap[detail::MakeEdgeKey(e0, e1)];
				if (info.triCount == 0) info.oppV0 = opp;
				else if (info.triCount == 1 && opp != info.oppV0) info.oppV1 = opp;
				++info.triCount;
			};
			reg(tr.V0, tr.V1, tr.V2); reg(tr.V1, tr.V2, tr.V0); reg(tr.V2, tr.V0, tr.V1);
		}

		std::vector<EdgeConstraintGPU> rawStretch, rawBend;
		std::unordered_map<uint64_t, bool> bendDedup;
		for (const auto& [key, info] : edgeMap) {
			const uint32_t v0 = static_cast<uint32_t>(key >> 32);
			const uint32_t v1 = static_cast<uint32_t>(key & 0xFFFFFFFFu);
			if (simParticles[v0].PosBind.w > 0.0f || simParticles[v1].PosBind.w > 0.0f) {
				const float3 p0{ simParticles[v0].PosBind.x, simParticles[v0].PosBind.y, simParticles[v0].PosBind.z };
				const float3 p1{ simParticles[v1].PosBind.x, simParticles[v1].PosBind.y, simParticles[v1].PosBind.z };
				const float restLen = detail::Dist3(p0, p1);
				if (restLen > 1e-4f)
					rawStretch.push_back({ v0, v1, restLen, 0.5f * (particleComplianceScale[v0] + particleComplianceScale[v1]) });
			}
			if (info.oppV0 != kInvalidSimIndex && info.oppV1 != kInvalidSimIndex) {
				const uint32_t b0 = info.oppV0, b1 = info.oppV1;
				if ((simParticles[b0].PosBind.w > 0.0f || simParticles[b1].PosBind.w > 0.0f) && b0 != b1) {
					const uint64_t bkey = detail::MakeEdgeKey(b0, b1);
					if (!edgeMap.contains(bkey) && bendDedup.try_emplace(bkey, true).second) {
						const float3 p0{ simParticles[b0].PosBind.x, simParticles[b0].PosBind.y, simParticles[b0].PosBind.z };
						const float3 p1{ simParticles[b1].PosBind.x, simParticles[b1].PosBind.y, simParticles[b1].PosBind.z };
						const float restLen = detail::Dist3(p0, p1);
						if (restLen > 1e-4f)
							rawBend.push_back({ b0, b1, restLen, 0.5f * (particleComplianceScale[b0] + particleComplianceScale[b1]) });
					}
				}
			}
		}

		// Resolution-independent bending normalization (reference edge length = 3.5u ~ 640-particle proxy)
		if (!rawStretch.empty()) {
			std::vector<float> edgeLens;
			edgeLens.reserve(rawStretch.size());
			for (const auto& sc : rawStretch)
				edgeLens.push_back(sc.RestLength);
			const size_t mid = edgeLens.size() / 2;
			std::nth_element(edgeLens.begin(), edgeLens.begin() + static_cast<ptrdiff_t>(mid), edgeLens.end());
			const float medEdgeLen = std::max(edgeLens[mid], 0.25f);
			const float ratio = 3.5f / medEdgeLen;
			const float bendResScale = std::clamp(ratio * ratio, 0.25f, 36.0f);
			for (auto& bc : rawBend)
				bc.ComplianceScale *= bendResScale;
		}

		// 8. Double-shell thickness links OR 2-pass shell-consistent SignedSeparation
		uint32_t thicknessLinks = 0, signedLayerCount = 0;
		std::vector<SignedLayerConstraintGPU> signedLayerConstraints(activeSimCount);
		const bool skipLegacyThickness = (config.layerCouplingMode == LayerCouplingMode::AutoUnifiedProxy && collapsedSlaveCount > 0) ||
		                                 (config.layerCouplingMode == LayerCouplingMode::SignedSeparation && numShells > 1);

		if (config.layerCouplingMode == LayerCouplingMode::SignedSeparation && numShells > 1 && !clothTriangles.empty() && proxyTriShell.size() == clothTriangles.size()) {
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
				simTriNormals[ti] = detail::SafeNormalize(detail::Cross3(detail::Sub3(p1, p0), detail::Sub3(p2, p0)), { 0.0f, -1.0f, 0.0f });
			}
			auto getSimPos = [&](uint32_t a) -> float3 { return { simParticles[a].PosBind.x, simParticles[a].PosBind.y, simParticles[a].PosBind.z }; };
			constexpr float kSepCellSize = 6.0f, kSepCellPad = 3.0f;
			auto simGrid = buildShellSpatialGrid(simTris, getSimPos, kSepCellSize, kSepCellPad);

			struct Cand { uint32_t i, si, bestTri, bestSj; float bestU, bestV, bestSignedH; };
			std::vector<Cand> candidates;
			std::unordered_map<uint64_t, float> pairSignedSum;

			for (uint32_t i = 0; i < activeSimCount; ++i) {
				if (simParticles[i].PosBind.w <= 0.0f || simParticles[i].TetherData.x < 2.5f) continue;
				const uint32_t si = simVertShell[i];
				if (si >= numShells) continue;
				const float3 pi = getSimPos(i);
				const int32_t cx = static_cast<int32_t>(std::floor(pi.x / kSepCellSize));
				const int32_t cy = static_cast<int32_t>(std::floor(pi.y / kSepCellSize));
				const int32_t cz = static_cast<int32_t>(std::floor(pi.z / kSepCellSize));
				uint32_t bestTri = kInvalidSimIndex, bestSj = kInvalidSimIndex;
				float bestD2 = 64.0f, bestU = 0.0f, bestV = 0.0f, bestSignedH = 0.0f;
				for (int32_t dx = -1; dx <= 1; ++dx)
					for (int32_t dy = -1; dy <= 1; ++dy)
						for (int32_t dz = -1; dz <= 1; ++dz) {
							auto git = simGrid.find({ cx + dx, cy + dy, cz + dz });
							if (git == simGrid.end()) continue;
							for (uint32_t ti : git->second) {
								const uint32_t sj = proxyTriShell[ti];
								if (sj == si || sj >= numShells) continue;
								const bool sjIsDriver = (shells[sj].totalArea > shells[si].totalArea) ||
								                        (shells[sj].totalArea == shells[si].totalArea && sj < si);
								if (!sjIsDriver) continue;
								const auto& tr = clothTriangles[ti];
								float u = 0, v = 0; float3 cp{};
								const float d2 = detail::ClosestPointOnTriangle(pi, getSimPos(tr.V0), getSimPos(tr.V1), getSimPos(tr.V2), u, v, cp);
								if (d2 < bestD2) {
									bestD2 = d2; bestTri = ti; bestSj = sj; bestU = u; bestV = v;
									bestSignedH = detail::Dot3(detail::Sub3(pi, cp), simTriNormals[ti]);
								}
							}
						}
				if (bestTri != kInvalidSimIndex) {
					const uint64_t pk = (static_cast<uint64_t>(si) << 32) | static_cast<uint64_t>(bestSj);
					pairSignedSum[pk] += bestSignedH;
					candidates.push_back({ i, si, bestTri, bestSj, bestU, bestV, bestSignedH });
				}
			}
			for (const auto& c : candidates) {
				const uint64_t pk = (static_cast<uint64_t>(c.si) << 32) | static_cast<uint64_t>(c.bestSj);
				const float pairSign = (pairSignedSum[pk] >= 0.0f) ? 1.0f : -1.0f;
				const float alignedH = c.bestSignedH * pairSign;
				if (alignedH < -0.75f) continue;
				const auto& tr = clothTriangles[c.bestTri];
				SignedLayerConstraintGPU lc{};
				lc.OuterIdx = c.i; lc.InnerTriV0 = tr.V0; lc.InnerTriV1 = tr.V1; lc.InnerTriV2 = tr.V2;
				lc.BaryU = std::clamp(c.bestU, 0.0f, 1.0f);
				lc.BaryV = std::clamp(c.bestV, 0.0f, 1.0f);
				lc.SignFlip = pairSign;
				lc.MinSignedSep = std::clamp(std::max(alignedH, 0.08f) * 0.60f, 0.05f, 2.0f);
				signedLayerConstraints[c.i] = lc;
				++signedLayerCount;
			}
		} else if (config.doubleShellCoupling && !skipLegacyThickness) {
			for (uint32_t i = 0; i < activeSimCount; ++i) {
				if (simParticles[i].PosBind.w <= 0.0f) continue;
				const float3 pi{ simParticles[i].PosBind.x, simParticles[i].PosBind.y, simParticles[i].PosBind.z };
				const float3 ni{ simParticles[i].NormalBind.x, simParticles[i].NormalBind.y, simParticles[i].NormalBind.z };
				uint32_t bestPartner = kInvalidSimIndex;
				float bestDist = 4.0f;
				for (uint32_t j = i + 1; j < activeSimCount; ++j) {
					if (simParticles[j].PosBind.w <= 0.0f || edgeMap.contains(detail::MakeEdgeKey(i, j))) continue;
					const float3 pj{ simParticles[j].PosBind.x, simParticles[j].PosBind.y, simParticles[j].PosBind.z };
					const float d = detail::Dist3(pi, pj);
					if (d >= bestDist || d < 1e-3f) continue;
					const float3 nj{ simParticles[j].NormalBind.x, simParticles[j].NormalBind.y, simParticles[j].NormalBind.z };
					if (detail::Dot3(ni, nj) < -0.35f) { bestDist = d; bestPartner = j; }
				}
				if (bestPartner != kInvalidSimIndex) {
					rawStretch.push_back({ i, bestPartner, bestDist, 0.02f });
					++thicknessLinks;
				}
			}
		}
		if (signedLayerConstraints.empty())
			signedLayerConstraints.push_back(SignedLayerConstraintGPU{});

		// 9. Populate render-to-sim links
		std::vector<uint32_t> flatAdjTris, flatProxyAdjTris, activeRenderIndices;
		activeRenderIndices.reserve(renderVertexCount / 2u + 16u);

		if (useProxyMesh) {
			std::vector<std::vector<uint32_t>> proxyVertTris(activeSimCount), proxyVertNbs(activeSimCount);
			std::vector<float3> triNormals(clothTriangles.size());
			std::vector<float3> smoothProxyNormals(activeSimCount, { 0.0f, 0.0f, 0.0f });
			for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti) {
				const auto& tr = clothTriangles[ti];
				const float3 r0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
				const float3 r1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
				const float3 r2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
				const float3 faceAreaN = detail::Cross3(detail::Sub3(r1, r0), detail::Sub3(r2, r0));
				triNormals[ti] = detail::SafeNormalize(faceAreaN, { 0.0f, -1.0f, 0.0f });
				proxyVertTris[tr.V0].push_back(ti); proxyVertTris[tr.V1].push_back(ti); proxyVertTris[tr.V2].push_back(ti);
				proxyVertNbs[tr.V0].push_back(tr.V1); proxyVertNbs[tr.V0].push_back(tr.V2);
				proxyVertNbs[tr.V1].push_back(tr.V0); proxyVertNbs[tr.V1].push_back(tr.V2);
				proxyVertNbs[tr.V2].push_back(tr.V0); proxyVertNbs[tr.V2].push_back(tr.V1);
				smoothProxyNormals[tr.V0] = detail::Add3(smoothProxyNormals[tr.V0], faceAreaN);
				smoothProxyNormals[tr.V1] = detail::Add3(smoothProxyNormals[tr.V1], faceAreaN);
				smoothProxyNormals[tr.V2] = detail::Add3(smoothProxyNormals[tr.V2], faceAreaN);
			}
			for (uint32_t a = 0; a < activeSimCount; ++a) {
				auto& sp = simParticles[a];
				const float3 origN{ sp.NormalBind.x, sp.NormalBind.y, sp.NormalBind.z };
				float3 sN = detail::SafeNormalize(smoothProxyNormals[a], origN);
				if (detail::Dot3(sN, origN) < 0.0f) sN = detail::Scale3(sN, -1.0f);
				sp.NormalBind.x = sN.x; sp.NormalBind.y = sN.y; sp.NormalBind.z = sN.z;
				sp.ProxyAdjOffset = static_cast<uint32_t>(flatProxyAdjTris.size());
				sp.ProxyAdjCount = static_cast<uint32_t>(proxyVertTris[a].size());
				flatProxyAdjTris.insert(flatProxyAdjTris.end(), proxyVertTris[a].begin(), proxyVertTris[a].end());

				const float3 pA{ sp.PosBind.x, sp.PosBind.y, sp.PosBind.z };
				uint32_t bestNb = kInvalidSimIndex; float bestTanLenSq = 1e-6f;
				for (uint32_t nb : proxyVertNbs[a]) {
					if (nb == a) continue;
					const float3 pB{ simParticles[nb].PosBind.x, simParticles[nb].PosBind.y, simParticles[nb].PosBind.z };
					const float3 edge = detail::Sub3(pB, pA);
					const float3 tanProj = detail::Sub3(edge, detail::Scale3(sN, detail::Dot3(edge, sN)));
					const float l2 = detail::LenSq3(tanProj);
					if (l2 > bestTanLenSq) { bestTanLenSq = l2; bestNb = nb; }
				}
				sp.RefNeighborIdx = bestNb;
			}

			constexpr float kCellSize = 6.0f, kCellPad = 3.0f;
			std::unordered_map<detail::WeldKey, std::vector<uint32_t>, detail::WeldKeyHash> triGrid;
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

			struct CachedBind { uint32_t tri = kInvalidSimIndex; float u = 0, v = 0; };
			struct SeamBindKey {
				uint32_t welded = 0, targetShell = kInvalidSimIndex; uint8_t mode = 0;
				bool operator==(const SeamBindKey&) const = default;
			};
			struct SeamBindKeyHash {
				size_t operator()(const SeamBindKey& k) const noexcept {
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
					rv.ActiveSimIdx = kInvalidSimIndex; rv.PosBind.w = 0.0f; rv.ProxyBary = { 0, 0, 0, 0 };
					continue;
				}
				const uint32_t origShell = renderVertShell[vi];
				const uint32_t targetShell = (origShell < numShells) ? driverOf[origShell] : kInvalidSimIndex;
				const bool isBackLiningSlave = (origShell < numShells && origShell != targetShell && shellIsBackLining[origShell] != 0u);
				const float3 pBind{ rv.PosBind.x, rv.PosBind.y, rv.PosBind.z };
				const float3 nBind{ rv.NormalBind.x, rv.NormalBind.y, rv.NormalBind.z };
				const float3 wAvgN = detail::SafeNormalize(weldedVerts[w].normalSum, nBind);
				const uint8_t hemiBit = (detail::Dot3(nBind, wAvgN) >= 0.0f) ? 1u : 0u;
				const SeamBindKey cacheKey{ w, targetShell, static_cast<uint8_t>(isBackLiningSlave ? 2u : hemiBit) };

				CachedBind cb{};
				if (auto cit = seamBindCache.find(cacheKey); cit != seamBindCache.end()) {
					cb = cit->second;
				} else {
					const float3 bindN = (isBackLiningSlave || hemiBit != 0u) ? nBind : detail::Scale3(wAvgN, -1.0f);
					uint32_t bestTri = kInvalidSimIndex; float bestScore = FLT_MAX, bestU = 0, bestV = 0;
					auto testTri = [&](uint32_t ti, bool enforceShell) {
						if (enforceShell && targetShell != kInvalidSimIndex && proxyTriShell.size() == clothTriangles.size() && proxyTriShell[ti] != targetShell)
							return;
						const auto& tr = clothTriangles[ti];
						const float3 r0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
						const float3 r1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
						const float3 r2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
						float u = 0, v = 0; float3 cp{};
						const float d2 = detail::ClosestPointOnTriangle(pBind, r0, r1, r2, u, v, cp);
						const float ndot = detail::Dot3(triNormals[ti], bindN);
						const float normPen = isBackLiningSlave ? (ndot > -0.1f ? 25.0f : 0.0f) : (ndot < 0.1f ? 25.0f : 0.0f);
						const float score = d2 + normPen;
						if (score < bestScore) { bestScore = score; bestTri = ti; bestU = u; bestV = v; }
					};
					const detail::WeldKey ck{
						static_cast<int32_t>(std::floor(pBind.x / kCellSize)),
						static_cast<int32_t>(std::floor(pBind.y / kCellSize)),
						static_cast<int32_t>(std::floor(pBind.z / kCellSize))
					};
					if (auto git = triGrid.find(ck); git != triGrid.end())
						for (uint32_t ti : git->second) testTri(ti, true);
					if (bestTri == kInvalidSimIndex || bestScore > 25.0f)
						for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti) testTri(ti, true);
					if (bestTri == kInvalidSimIndex)
						for (uint32_t ti = 0; ti < clothTriangles.size(); ++ti) testTri(ti, false);
					cb = { bestTri, std::clamp(bestU, 0.0f, 1.0f), std::clamp(bestV, 0.0f, 1.0f) };
					seamBindCache.emplace(cacheKey, cb);
				}

				if (cb.tri != kInvalidSimIndex) {
					rv.ActiveSimIdx = cb.tri; rv.PosBind.w = 1.0f;
					rv.ProxyBary = { cb.u, cb.v, 0.0f, 1.0f };
					activeRenderIndices.push_back(vi);
				} else {
					rv.ActiveSimIdx = kInvalidSimIndex; rv.PosBind.w = 0.0f;
				}
			}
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
				rv.ProxyBary = { 0, 0, 0, 0 };
				if (aIdx != kInvalidSimIndex && simParticles[aIdx].PosBind.w > 0.0f) {
					rv.PosBind.w = 1.0f;
					rv.TriListOffset = static_cast<uint32_t>(flatAdjTris.size());
					rv.TriListCount = static_cast<uint32_t>(renderVertIncidentTris[vi].size());
					flatAdjTris.insert(flatAdjTris.end(), renderVertIncidentTris[vi].begin(), renderVertIncidentTris[vi].end());
					activeRenderIndices.push_back(vi);
				} else {
					rv.PosBind.w = 0.0f; rv.TriListOffset = 0; rv.TriListCount = 0;
				}
			}
		}
		if (flatAdjTris.empty()) flatAdjTris.push_back(0u);
		if (flatProxyAdjTris.empty()) flatProxyAdjTris.push_back(0u);
		if (clothTriangles.empty()) clothTriangles.push_back({ 0u, 0u, 0u, 0u });

		// 10. Auto-fit 2-tier petticoat profile
		PetticoatProfile petti{};
		{
			float zMin = FLT_MAX, zMax = -FLT_MAX; uint32_t freeCnt = 0;
			for (uint32_t a = 0; a < activeSimCount; ++a) {
				if (simParticles[a].PosBind.w <= 0.0f) continue;
				zMin = std::min(zMin, simParticles[a].PosBind.z);
				zMax = std::max(zMax, simParticles[a].PosBind.z);
				++freeCnt;
			}
			const float zSpan = zMax - zMin;
			if (freeCnt >= 12u && zSpan >= 12.0f) {
				float cx = meshCx, cy = meshCy, pelvisBindZ = zMax;
				bool foundPelvis = false;
				for (const auto& b : shape.bones) {
					if (detail::ContainsIC(b.name, "pelvis")) {
						const Nif::Transform invBone = b.skinToBone.Invert();
						cx = invBone.translate.x; cy = invBone.translate.y; pelvisBindZ = invBone.translate.z;
						foundPelvis = true;
						break;
					}
				}
				if (!foundPelvis) {
					double sx = 0, sy = 0; uint32_t topCnt = 0;
					for (uint32_t a = 0; a < activeSimCount; ++a) {
						if (simParticles[a].PosBind.w > 0.0f && simParticles[a].PosBind.z >= zMax - 0.25f * zSpan) {
							sx += simParticles[a].PosBind.x; sy += simParticles[a].PosBind.y; ++topCnt;
						}
					}
					if (topCnt > 0) { cx = static_cast<float>(sx / topCnt); cy = static_cast<float>(sy / topCnt); }
				}
				std::vector<float> rAll, rTop, rMid, rHem;
				for (uint32_t a = 0; a < activeSimCount; ++a) {
					if (simParticles[a].PosBind.w <= 0.0f) continue;
					const float pz = simParticles[a].PosBind.z;
					const float r = std::hypot(simParticles[a].PosBind.x - cx, simParticles[a].PosBind.y - cy);
					rAll.push_back(r);
					if (pz >= zMax - 0.25f * zSpan) rTop.push_back(r);
					if (pz >= zMin + 0.35f * zSpan && pz <= zMin + 0.65f * zSpan) rMid.push_back(r);
					if (pz <= zMin + 0.25f * zSpan) rHem.push_back(r);
				}
				auto percentile = [](std::vector<float>& vals, float q, float fallback) -> float {
					if (vals.empty()) return fallback;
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

		// 10b. Self-collision metadata (per-particle weight/cap/shell + spatial hash cell size)
		std::vector<uint32_t> simShellId(activeSimCount, 0u);
		std::vector<uint8_t> simShellSet(activeSimCount, 0u);
		std::vector<float> triCentRadii;
		triCentRadii.reserve(clothTriangles.size());
		for (size_t ti = 0; ti < clothTriangles.size(); ++ti) {
			const auto& tr = clothTriangles[ti];
			if (tr.V0 >= activeSimCount || tr.V1 >= activeSimCount || tr.V2 >= activeSimCount) continue;
			const uint32_t sh = (ti < proxyTriShell.size()) ? proxyTriShell[ti] : 0u;
			if (!simShellSet[tr.V0]) { simShellId[tr.V0] = sh; simShellSet[tr.V0] = 1u; }
			if (!simShellSet[tr.V1]) { simShellId[tr.V1] = sh; simShellSet[tr.V1] = 1u; }
			if (!simShellSet[tr.V2]) { simShellId[tr.V2] = sh; simShellSet[tr.V2] = 1u; }
			const float3 p0{ simParticles[tr.V0].PosBind.x, simParticles[tr.V0].PosBind.y, simParticles[tr.V0].PosBind.z };
			const float3 p1{ simParticles[tr.V1].PosBind.x, simParticles[tr.V1].PosBind.y, simParticles[tr.V1].PosBind.z };
			const float3 p2{ simParticles[tr.V2].PosBind.x, simParticles[tr.V2].PosBind.y, simParticles[tr.V2].PosBind.z };
			const float3 cent = detail::Scale3(detail::Add3(detail::Add3(p0, p1), p2), 1.0f / 3.0f);
			const float centR = std::max({ detail::Dist3(cent, p0), detail::Dist3(cent, p1), detail::Dist3(cent, p2) });
			if (std::isfinite(centR)) triCentRadii.push_back(std::min(centR, 12.0f));
		}
		float p90CentR = 2.5f;
		if (!triCentRadii.empty()) {
			const size_t idx90 = std::min(triCentRadii.size() - 1, static_cast<size_t>(std::floor(0.90f * static_cast<float>(triCentRadii.size()))));
			std::nth_element(triCentRadii.begin(), triCentRadii.begin() + static_cast<ptrdiff_t>(idx90), triCentRadii.end());
			p90CentR = triCentRadii[idx90];
		}
		const float selfColCellSize = std::clamp(p90CentR + 1.0f, 2.5f, 5.5f);
		std::vector<float4> selfColData(activeSimCount, float4{ 0.0f, 1.5f, 0.0f, 0.0f });
		uint32_t activeScFreeCount = 0;
		for (uint32_t a = 0; a < activeSimCount; ++a) {
			const bool isFree = simParticles[a].PosBind.w > 0.0f;
			const float rawSc = (a < simRawSelfColWeight.size()) ? simRawSelfColWeight[a] : 1.0f;
			const float seamF = (a < simSeamFactor.size()) ? simSeamFactor[a] : (isFree ? 1.0f : 0.0f);
			const float scW = isFree ? (rawSc * seamF) : (useSelfColMask ? rawSc : 0.0f);
			const float radCap = (a < simAdaptiveCap.size()) ? simAdaptiveCap[a] : 1.5f;
			selfColData[a] = { scW, radCap, static_cast<float>(simShellId[a]), seamF };
			if (isFree && scW > 0.05f) ++activeScFreeCount;
		}
		const float selfColMaskActivePct = freeSimCount > 0 ? (100.0f * static_cast<float>(activeScFreeCount) / static_cast<float>(freeSimCount)) : 0.0f;

		// 11. Graph color & package result
		res.ok = true;
		res.renderVertexCount = renderVertexCount;
		res.activeRenderVertexCount = static_cast<uint32_t>(activeRenderIndices.size());
		res.weldedVertexCount = weldedCount;
		res.activeSimCount = activeSimCount;
		res.freeSimCount = freeSimCount;
		res.pinnedSimCount = activeSimCount - freeSimCount;
		res.originalSimCount = originalSimCount;
		res.triangleCount = totalTriCount;
		res.clothTriangleCount = static_cast<uint32_t>(clothTriangles.size());
		res.boneCount = boneCount;
		res.usedUvMask = useMask;
		res.usedProxyMesh = useProxyMesh;
		res.usedSelfColMask = useSelfColMask;
		res.selfColCellSize = selfColCellSize;
		res.selfColMaskActivePct = selfColMaskActivePct;
		res.selfColData = std::move(selfColData);
		res.thicknessConstraintCount = thicknessLinks;
		res.shellCount = numShells;
		res.collapsedSlaveShellCount = collapsedSlaveCount;
		res.signedLayerConstraintCount = signedLayerCount;
		res.petticoat = petti;

		res.stretchConstraints = ColorConstraints(rawStretch, activeSimCount, res.stretchBatches);
		res.bendConstraints = ColorConstraints(rawBend, activeSimCount, res.bendBatches);
		res.stretchConstraintCount = static_cast<uint32_t>(res.stretchConstraints.size());
		res.bendConstraintCount = static_cast<uint32_t>(res.bendConstraints.size());

		res.simParticles = std::move(simParticles);
		res.renderVerts = std::move(renderVerts);
		res.activeRenderIndices = std::move(activeRenderIndices);
		res.clothTriangles = std::move(clothTriangles);
		res.flatRenderAdjTris = std::move(flatAdjTris);
		res.flatProxyAdjTris = std::move(flatProxyAdjTris);
		res.signedLayerConstraints = std::move(signedLayerConstraints);

		res.renderUVs = std::move(uvs);
		res.renderTriangles = std::move(renderTriangles);
		res.renderVertShell = std::move(renderVertShell);
		res.renderFreeWeights.resize(renderVertexCount);
		for (uint32_t vi = 0; vi < renderVertexCount; ++vi)
			res.renderFreeWeights[vi] = res.renderVerts[vi].TangentExtra.y;
		res.driverOfShell = std::move(driverOf);
		res.shellIsBackLining = std::move(shellIsBackLining);
		return res;
	}

	// =========================================================================
	// Full-mesh Inspector (segments ALL triangles of a shape regardless of pinning)
	// =========================================================================
	struct ShapeInspectResult
	{
		bool ok = false;
		std::string error;
		std::string name;
		uint32_t vertCount = 0;
		uint32_t triCount = 0;
		float3 boundsMin{};
		float3 boundsMax{};
		std::vector<std::string> bones;
		std::string smpXmlPath;
		uint32_t smpDynamicBoneCount = 0;
		float smpDynamicVertPct = 0.0f;
		std::vector<ShellInspectInfo> shells;

		std::vector<RenderRestVertexGPU> verts;
		std::vector<float2> uvs;
		std::vector<uint32_t> triangles;
		std::vector<uint32_t> vertShellIds;
		std::vector<uint32_t> triShellIds;
		std::vector<float> smpWeights;
	};

	inline ShapeInspectResult InspectShapeOffline(
		const Nif::ShapeData& shape,
		const std::vector<std::string>& smpDynamicBones,
		std::string_view resolvedXmlPath)
	{
		ShapeInspectResult out{};
		out.name = shape.name;
		out.smpXmlPath = resolvedXmlPath.empty() ? shape.smpXmlPath : std::string(resolvedXmlPath);

		CookConfig cfg{};
		cfg.pinMode = smpDynamicBones.empty() ? PinMode::AutoBones : PinMode::SmpXml;
		cfg.smpDynamicBones = smpDynamicBones;

		std::vector<bool> boneIsCloth, boneIsPin;
		std::vector<float> boneClothWts, bonePinWts;
		std::vector<float4> maskSamples;
		bool useMask = false, anyCloth = false, anyPin = false;
		if (!DecodeShapeVertices(shape, cfg, out.verts, out.uvs, out.triangles, boneIsCloth, boneIsPin, boneClothWts, bonePinWts, maskSamples, useMask, anyCloth, anyPin, out.error))
			return out;

		out.ok = true;
		out.vertCount = static_cast<uint32_t>(out.verts.size());
		out.triCount = static_cast<uint32_t>(out.triangles.size() / 3u);
		out.smpWeights = std::move(boneClothWts);

		out.boundsMin = { FLT_MAX, FLT_MAX, FLT_MAX };
		out.boundsMax = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
		uint32_t dynVertCount = 0;
		for (uint32_t vi = 0; vi < out.vertCount; ++vi) {
			const auto& p = out.verts[vi].PosBind;
			out.boundsMin.x = std::min(out.boundsMin.x, p.x);
			out.boundsMin.y = std::min(out.boundsMin.y, p.y);
			out.boundsMin.z = std::min(out.boundsMin.z, p.z);
			out.boundsMax.x = std::max(out.boundsMax.x, p.x);
			out.boundsMax.y = std::max(out.boundsMax.y, p.y);
			out.boundsMax.z = std::max(out.boundsMax.z, p.z);
			if (out.smpWeights[vi] >= 0.05f) ++dynVertCount;
		}
		out.smpDynamicVertPct = out.vertCount > 0 ? (100.0f * static_cast<float>(dynVertCount) / static_cast<float>(out.vertCount)) : 0.0f;

		for (uint32_t b = 0; b < shape.bones.size(); ++b) {
			out.bones.push_back(shape.bones[b].name);
			if (boneIsCloth[b]) ++out.smpDynamicBoneCount;
		}

		// Weld positions for clean topological shell segmentation across UV seams
		std::vector<uint32_t> vToW(out.vertCount);
		std::unordered_map<detail::WeldKey, uint32_t, detail::WeldKeyHash> wmap;
		uint32_t wCnt = 0;
		for (uint32_t vi = 0; vi < out.vertCount; ++vi) {
			const auto& p = out.verts[vi].PosBind;
			const detail::WeldKey k{
				static_cast<int32_t>(std::lround(p.x * 100.0f)),
				static_cast<int32_t>(std::lround(p.y * 100.0f)),
				static_cast<int32_t>(std::lround(p.z * 100.0f))
			};
			auto [it, ins] = wmap.try_emplace(k, wCnt);
			if (ins) ++wCnt;
			vToW[vi] = it->second;
		}

		std::vector<float3> triNormals(out.triCount);
		std::unordered_map<uint64_t, std::vector<uint32_t>> edgeTris;
		edgeTris.reserve(out.triCount * 2u);
		std::vector<std::vector<uint32_t>> vertTris(out.vertCount);
		for (uint32_t t = 0; t < out.triCount; ++t) {
			const uint32_t i0 = out.triangles[t * 3 + 0];
			const uint32_t i1 = out.triangles[t * 3 + 1];
			const uint32_t i2 = out.triangles[t * 3 + 2];
			const float3 p0{ out.verts[i0].PosBind.x, out.verts[i0].PosBind.y, out.verts[i0].PosBind.z };
			const float3 p1{ out.verts[i1].PosBind.x, out.verts[i1].PosBind.y, out.verts[i1].PosBind.z };
			const float3 p2{ out.verts[i2].PosBind.x, out.verts[i2].PosBind.y, out.verts[i2].PosBind.z };
			triNormals[t] = detail::SafeNormalize(detail::Cross3(detail::Sub3(p1, p0), detail::Sub3(p2, p0)), { 0.0f, -1.0f, 0.0f });
			const uint32_t w0 = vToW[i0], w1 = vToW[i1], w2 = vToW[i2];
			edgeTris[detail::MakeEdgeKey(w0, w1)].push_back(t);
			edgeTris[detail::MakeEdgeKey(w1, w2)].push_back(t);
			edgeTris[detail::MakeEdgeKey(w2, w0)].push_back(t);
			vertTris[i0].push_back(t); vertTris[i1].push_back(t); vertTris[i2].push_back(t);
		}

		out.triShellIds.assign(out.triCount, kInvalidSimIndex);
		uint32_t numShells = 0;
		std::vector<uint32_t> tq;
		tq.reserve(out.triCount);
		for (uint32_t seed = 0; seed < out.triCount; ++seed) {
			if (out.triShellIds[seed] != kInvalidSimIndex) continue;
			const uint32_t sid = numShells++;
			out.triShellIds[seed] = sid;
			tq.clear(); tq.push_back(seed);
			for (size_t qi = 0; qi < tq.size(); ++qi) {
				const uint32_t cur = tq[qi];
				const uint32_t w0 = vToW[out.triangles[cur * 3 + 0]];
				const uint32_t w1 = vToW[out.triangles[cur * 3 + 1]];
				const uint32_t w2 = vToW[out.triangles[cur * 3 + 2]];
				const uint32_t edges[3][2] = { { w0, w1 }, { w1, w2 }, { w2, w0 } };
				for (const auto& e : edges) {
					auto eit = edgeTris.find(detail::MakeEdgeKey(e[0], e[1]));
					if (eit == edgeTris.end()) continue;
					for (uint32_t nb : eit->second) {
						if (out.triShellIds[nb] != kInvalidSimIndex) continue;
						if (detail::Dot3(triNormals[cur], triNormals[nb]) >= -0.15f) {
							out.triShellIds[nb] = sid;
							tq.push_back(nb);
						}
					}
				}
			}
		}

		out.vertShellIds.assign(out.vertCount, 0u);
		for (uint32_t vi = 0; vi < out.vertCount; ++vi) {
			if (vertTris[vi].empty()) continue;
			const float3 nb{ out.verts[vi].NormalBind.x, out.verts[vi].NormalBind.y, out.verts[vi].NormalBind.z };
			float bestDot = -FLT_MAX;
			uint32_t bestSid = out.triShellIds[vertTris[vi].front()];
			for (uint32_t tid : vertTris[vi]) {
				const float d = detail::Dot3(triNormals[tid], nb);
				if (d > bestDot) { bestDot = d; bestSid = out.triShellIds[tid]; }
			}
			out.vertShellIds[vi] = bestSid;
		}

		ComputeShellInspectMetadata(out.verts, out.uvs, out.triangles, out.triShellIds, numShells, out.shells);
		return out;
	}
}
