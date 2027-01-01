#pragma once

#include "ClothConfig.h"

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ClothSim
{
	/** @brief Extracted physics profile produced by parsing an HDT-SMP XML file (cached as JSON on disk). */
	struct SmpXmlProfile
	{
		std::string sourceXmlPath;  // Verbatim NIF path (required for DynamicHDT.SwapPhysicsFile)
		std::string cacheJsonPath;
		std::string displayName;
		std::vector<std::string> dynamicClothBones;  // mass > 0 and not excluded body-physics bone
		std::vector<std::string> kinematicPinBones;  // mass <= 0
		bool hasBodyPhysicsBones = false;
		bool hasVirtualGround = false;
		float freeWeightThreshold = 0.05f;
		MaterialPreset material{};
	};

	/** @brief Strips leading "hdtSSEPhysics_AutoRename_<hex> " prefix added by FSMP when merging skeletons. */
	std::string_view StripSmpAutoRenamePrefix(std::string_view a_boneName);

	/** @brief Walks a geometry and up to 8 parent NiNodes looking for NiStringExtraData("HDT Skinned Mesh Physics Object"). */
	std::string FindSmpPhysicsXmlPath(const RE::BSGeometry* a_geometry);

	/** @brief Runtime HDT-SMP XML parser with persistent disk cache at Data/ClothSimulation/Cache/SMP/. */
	class SmpImporter
	{
	public:
		static constexpr const char* kCacheDirRelative = "ClothSimulation/Cache/SMP";
		static constexpr const char* kEmptyXmlRelative = "ClothSimulation\\Cache\\SMP\\empty_smp.xml";

		bool LoadOrImportSmpXml(const std::string& a_xmlRelPath, SmpXmlProfile& a_outProfile);
		std::string ResolveXmlPathFromNif(const std::string& a_nifRelPath);
		std::string ResolveXmlPathFromGeometry(const RE::BSGeometry* a_geometry);
		void EnsureEmptyXmlExists();
		void ClearDiskCache();
		void ClearMemoryCache();

		uint32_t GetCachedProfileCount() const;
		static bool MatchesAnyExactBone(std::string_view a_boneName, const std::vector<std::string>& a_names);

	private:
		bool TryLoadFromJsonCache(
			const std::filesystem::path& a_cachePath,
			uint64_t a_expectedSize,
			int64_t a_expectedMtime,
			SmpXmlProfile& a_outProfile) const;

		bool ParseSmpXmlFile(
			const std::filesystem::path& a_fullXmlPath,
			const std::string& a_sourceXmlRelPath,
			SmpXmlProfile& a_outProfile) const;

		bool WriteJsonCache(
			const std::filesystem::path& a_cachePath,
			uint64_t a_sourceSize,
			int64_t a_sourceMtime,
			const SmpXmlProfile& a_profile) const;

		mutable std::mutex mutex;
		std::unordered_map<std::string, SmpXmlProfile> memoryCache;
		std::unordered_map<std::string, std::string> nifXmlCache;
		std::unordered_set<std::string> failedPaths;
		bool emptyXmlEnsured = false;
	};

	/**
	 * @brief Coordinates disabling/restoring FSMP (hdtSMP64.dll) CPU simulation for cloth meshes taken over by CS.
	 *
	 * - On FSMP v2.x+: registers an ABI-compatible hdt::IMeshOwner via hdt::PluginInterface::addMeshOwner()
	 *   so FSMP never creates a Bullet system for claimed pure-cloth armor meshes.
	 * - On FSMP 1.x (and as belt-and-suspenders on 2.x): dispatches DynamicHDT.SwapPhysicsFile() to
	 *   an empty XML (pure cloth) and DynamicHDT.TogglePhysics(actor, bones, false) to freeze dynamic cloth bones.
	 */
	class SmpHandoffManager
	{
	public:
		SmpHandoffManager() = default;
		~SmpHandoffManager();

		void OnFsmpMessage(SKSE::MessagingInterface::Message* a_msg);
		void SetTakeoverEnabled(bool a_enabled) { takeoverEnabled = a_enabled; }
		void SetImporter(SmpImporter* a_importer) { importer = a_importer; }

		void DisableSmpForActorXml(
			RE::FormID a_actorFormId,
			const std::string& a_originalXmlPath,
			const std::vector<std::string>& a_runtimeBoneNames,
			bool a_hasBodyPhysicsBones);

		void RestoreAllSmpPhysics();
		void ResetTrackedState();

		bool IsFsmpDetected() const;
		bool IsUsingMeshOwnerApi() const { return meshOwnerRegistered; }
		uint32_t GetDisabledEntryCount() const;
		uint32_t GetFrozenBoneCount() const;

	private:
		struct DisabledEntry
		{
			RE::FormID actorFormId = 0;
			std::string originalXmlPath;
			bool swappedFile = false;
			std::vector<std::string> boneNames;
			std::unordered_set<std::string> boneNameSet;
		};

		SmpImporter* importer = nullptr;
		void* fsmpInterfaceRaw = nullptr;
		void* meshOwnerRaw = nullptr;
		bool meshOwnerRegistered = false;
		bool takeoverEnabled = true;

		mutable std::mutex mutex;
		std::unordered_map<std::string, DisabledEntry> disabledEntries;
	};
}
