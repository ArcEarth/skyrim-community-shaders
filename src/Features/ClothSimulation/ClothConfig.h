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

	/** @brief Material preset loaded from Data/ClothSimulation/Materials/*.json. */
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
		std::shared_ptr<UvMaskTexture> maskTexture;
		std::vector<std::string> extraClothBones;
		std::vector<std::string> pinBones;
		std::vector<std::string> smpDynamicBones;
		std::string smpXmlPath;
		bool smpHasBodyPhysicsBones = false;
		PinMode pinMode = PinMode::AutoBones;
		bool requireClothBones = true;
		bool doubleShellCoupling = true;
		bool enableProxyMesh = true;
		uint32_t proxyTargetParticles = 512;
		float freeWeightThreshold = 0.05f;
		float pinBoneThreshold = 0.20f;
		uint32_t minClusterSize = 12;
		float maxDistanceGeodesicScale = 1.50f;
		float tetherGeodesicScale = 1.08f;
		float backstopDepthScale = 1.0f;
		uint64_t cookConfigHash = 0;
	};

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

		void SetSmpImporter(SmpImporter* a_importer) { smpImporter = a_importer; }

		const ColliderRigDef* GetColliderRig(std::string_view a_name) const;
		const MaterialPreset* GetMaterial(std::string_view a_name) const;

		const std::vector<std::string>& GetColliderRigNames() const { return colliderRigNames; }
		const std::vector<std::string>& GetMaterialNames() const { return materialNames; }
		uint32_t GetEquipmentRuleCount() const { return static_cast<uint32_t>(equipmentRules.size()); }
		uint32_t GetLoadedMaskCount() const { return static_cast<uint32_t>(maskCache.size()); }

	private:
		void RegisterBuiltInDefaults();
		void LoadMaterialsFromDir(const std::filesystem::path& a_dir);
		void LoadCollidersFromDir(const std::filesystem::path& a_dir);
		void LoadEquipmentFromDir(const std::filesystem::path& a_dir);
		std::shared_ptr<UvMaskTexture> LoadOrGetMask(const std::string& a_relPath);

		SmpImporter* smpImporter = nullptr;

		std::unordered_map<std::string, MaterialPreset> materials;
		std::unordered_map<std::string, ColliderRigDef> colliderRigs;
		std::vector<EquipmentRule> equipmentRules;
		std::unordered_map<std::string, std::shared_ptr<UvMaskTexture>> maskCache;

		std::vector<std::string> colliderRigNames;
		std::vector<std::string> materialNames;
		bool loaded = false;
	};
}
