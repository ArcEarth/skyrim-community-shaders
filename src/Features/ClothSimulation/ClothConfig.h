#pragma once

#include "ClothColliderRig.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ClothSim
{
	class SmpImporter;

	enum class PinMode : uint8_t
	{
		AutoBones = 0,     // Pinning derived from cloth/skirt bone weights + connected-component clustering
		Mask = 1,          // Pinning derived solely from UV mask R channel (works on meshes with zero skirt bones!)
		MaskAndBones = 2,  // Multiply UV mask R channel with cloth bone weights
		TopZ = 3,          // Pin vertices near the highest bind-pose Z band (useful for simple capes/curtains)
		PinBones = 4,      // Vertices weighted to pinBones >= pinBoneThreshold are pinned; all other bones in the cloth component are free
		SmpXml = 5         // Exact dynamic (mass>0) vs kinematic (mass<=0) bones extracted from runtime HDT-SMP XML
	};

	enum class LayerCouplingMode : uint8_t
	{
		AutoUnifiedProxy = 0,  // Collapse overlapping/back-lining shells onto one shared driver cage (zero clipping)
		SignedSeparation = 1,  // Simulate shells independently with one-sided signed push-out constraints
		Independent = 2        // Legacy separate shell simulation
	};

	enum class SelfCollisionMode : uint8_t
	{
		Off = 0,           // Disabled (fastest)
		PointPoint = 1,    // Fast LDS sphere-sphere self-collision inside fused solver
		PointTriangle = 2  // Accurate multi-workgroup cooperative tiled point-triangle self-collision
	};

	/** @brief Material preset loaded from Data/ClothSimulation/Materials/*.json. */
	struct MaterialPreset
	{
		std::string name = "wool_cape";
		float stretchCompliance = 0.000008f;
		float bendCompliance = 0.000015f;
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
		SelfCollisionMode selfCollisionMode = SelfCollisionMode::Off;
		float selfCollisionThickness = 0.85f;
		float selfCollisionFriction = 0.25f;
		float selfCollisionStiffness = 0.50f;
	};

	/** @brief CPU-sampled 4-channel Chaos-style cloth mask texture (R=free/maxDist, G=backstop, B=stiffness, A=wind). */
	struct UvMaskTexture
	{
		uint32_t width = 0;
		uint32_t height = 0;
		std::vector<uint8_t> rgba;  // width * height * 4

		bool IsValid() const { return width > 0 && height > 0 && rgba.size() >= static_cast<size_t>(width) * height * 4; }

		/** @brief Bilinear wrap-sampled RGBA in [0, 1]. */
		float4 Sample(float a_u, float a_v) const;
	};

	/** @brief Non-destructive equipment matching rule loaded from Data/ClothSimulation/Equipment/*.json. */
	struct EquipmentRule
	{
		std::string name;
		std::vector<std::string> matchDiffuse;
		std::vector<std::string> matchShapeName;
		std::vector<std::string> excludeDiffuse;
		std::vector<std::string> excludeShapeName;
		std::vector<std::string> extraClothBones;
		std::vector<std::string> pinBones;

		std::string materialName = "wool_cape";
		std::string colliderRigName;  // Empty = use global active collider preset
		std::string maskTexturePath;  // Relative to Data/ (DDS or PNG)
		std::string selfCollisionMaskPath;  // Optional UE-style SelfCollisionSubset UV mask (R channel)
		float selfCollisionSeamFade = 4.0f;

		PinMode pinMode = PinMode::AutoBones;
		bool requireClothBones = true;
		bool doubleShellCoupling = true;

		float freeWeightThreshold = 0.05f;
		float pinBoneThreshold = 0.20f;
		uint32_t minClusterSize = 12;
		float maxDistanceGeodesicScale = 1.50f;
		float tetherGeodesicScale = 1.08f;
		float backstopDepthScale = 1.0f;

		// Optional per-rule physics multipliers (1.0 = inherit material preset unchanged)
		bool hasMaterialOverride = false;
		MaterialPreset materialOverride{};
	};

	/** @brief Resolved per-instance configuration returned when a BSGeometry matches a rule or auto-harvests. */
	struct ResolvedClothConfig
	{
		std::string ruleName;
		MaterialPreset material{};
		std::string colliderRigName;
		std::string maskPath;
		std::shared_ptr<UvMaskTexture> maskTexture;
		std::string selfCollisionMaskPath;
		std::shared_ptr<UvMaskTexture> selfCollisionMaskTexture;
		float selfCollisionSeamFade = 4.0f;
		std::vector<std::string> extraClothBones;
		std::vector<std::string> pinBones;
		std::vector<std::string> smpDynamicBones;
		std::string smpXmlPath;
		bool smpHasBodyPhysicsBones = false;
		PinMode pinMode = PinMode::AutoBones;
		LayerCouplingMode layerCouplingMode = LayerCouplingMode::AutoUnifiedProxy;
		bool requireClothBones = true;
		bool doubleShellCoupling = true;
		bool enableProxyMesh = true;
		uint32_t proxyTargetParticles = 640;
		float freeWeightThreshold = 0.05f;
		float pinBoneThreshold = 0.20f;
		uint32_t minClusterSize = 12;
		float maxDistanceGeodesicScale = 1.50f;
		float tetherGeodesicScale = 1.08f;
		float backstopDepthScale = 1.0f;
		uint64_t cookConfigHash = 0;
	};

	/** @brief Computes the topology cook-cache hash for a resolved cloth configuration. */
	uint64_t ComputeCookConfigHash(const ResolvedClothConfig& a_cfg, std::string_view a_maskPath);

	/** @brief Central registry for Data/ClothSimulation/{Materials,Colliders,Equipment} JSON configs and UV mask cache. */
	class ConfigRegistry
	{
	public:
		void Reload();

		bool ResolveForRenderPass(
			RE::BSRenderPass* a_pass,
			bool a_allowSmpImport,
			bool a_allowAutoHarvest,
			const std::string& a_defaultColliderRig,
			bool a_enableProxyMesh,
			uint32_t a_proxyTargetParticles,
			ResolvedClothConfig& a_outConfig);

		/** @brief Fast check whether a sibling BSGeometry belongs to the same split cloth outfit as a_leaderCfg. */
		bool ResolveForSiblingGeometry(
			RE::BSGeometry* a_geometry,
			const ResolvedClothConfig& a_leaderCfg,
			bool a_allowSmpImport,
			bool a_allowAutoHarvest,
			ResolvedClothConfig& a_outConfig);

		void SetSmpImporter(SmpImporter* a_importer) { smpImporter = a_importer; }

		const ColliderRigDef* GetColliderRig(std::string_view a_name) const;
		ColliderRigDef* GetMutableColliderRig(std::string_view a_name);
		const ColliderRigDef* GetBaseColliderRig(std::string_view a_name) const;
		bool SaveColliderOverrides() const;
		void ResetColliderRigOverrides(std::string_view a_name);
		const MaterialPreset* GetMaterial(std::string_view a_name) const;

		const std::vector<std::string>& GetColliderRigNames() const { return colliderRigNames; }
		const std::vector<std::string>& GetMaterialNames() const { return materialNames; }
		uint32_t GetEquipmentRuleCount() const { return static_cast<uint32_t>(equipmentRules.size()); }
		uint32_t GetLoadedMaskCount() const { return static_cast<uint32_t>(maskCache.size()); }

	private:
		void RegisterBuiltInDefaults();
		void LoadMaterialsFromDir(const std::filesystem::path& a_dir);
		void LoadCollidersFromDir(const std::filesystem::path& a_dir);
		void LoadColliderOverrides();
		void LoadEquipmentFromDir(const std::filesystem::path& a_dir);
		std::shared_ptr<UvMaskTexture> LoadOrGetMask(const std::string& a_relPath);

		SmpImporter* smpImporter = nullptr;

		std::unordered_map<std::string, MaterialPreset> materials;
		std::unordered_map<std::string, ColliderRigDef> colliderRigs;
		std::unordered_map<std::string, ColliderRigDef> baseColliderRigs;
		std::vector<EquipmentRule> equipmentRules;
		std::unordered_map<std::string, std::shared_ptr<UvMaskTexture>> maskCache;

		std::vector<std::string> colliderRigNames;
		std::vector<std::string> materialNames;
		bool loaded = false;
	};
}
