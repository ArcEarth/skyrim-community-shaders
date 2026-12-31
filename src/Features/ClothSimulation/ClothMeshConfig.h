#pragma once

#include "ClothConfig.h"

#include <cstdint>
#include <string>

/**
 * @brief Per-mesh Cloth Simulation configuration, modeled after ExtendedTranslucency's MeshConfig.
 *
 * Meshes are identified by "<nif path>|<shape name>" (lower case, forward slashes, no "meshes/" prefix).
 * Overrides and named shared material presets persist to:
 *   Data/SKSE/Plugins/CommunityShaders/ClothSimulation/MeshOverrides.json
 */
namespace ClothSim::MeshConfig
{
	enum class Mode : int
	{
		Automatic,  ///< No override: follow JSON rule / SMP XML import / auto-harvest material.
		Preset,     ///< Use a named, shared MaterialPreset.
		Custom,     ///< Use parameters owned by this mesh only.
		Disabled    ///< Disable cloth simulation on this mesh completely.
	};

	struct PinSetup
	{
		bool enabled = false;
		PinMode pinMode = PinMode::PinBones;
		std::vector<std::string> pinBones;
		float pinBoneThreshold = 0.20f;
		bool requireClothBones = false;
	};

	struct MeshOverride
	{
		Mode mode = Mode::Automatic;
		std::string preset;
		MaterialPreset custom{};
		PinSetup pinSetup{};
		bool allowSiblingMerge = true;
	};

	enum class LookupKind : int
	{
		None,      ///< No override: use automatic resolved material.
		Disabled,  ///< Skip cloth simulation for this mesh.
		Params     ///< Override material with LookupResult::params.
	};

	struct LookupResult
	{
		LookupKind kind = LookupKind::None;
		MaterialPreset params{};
		PinSetup pinSetup{};
		bool allowSiblingMerge = true;
	};

	struct MeshInfo
	{
		std::string key;
		std::string nifPath;
		std::string shapeName;
		std::string owner;
		std::string item;
		std::string sourceRule;
		MaterialPreset effectiveMaterial{};
		uint32_t simParticles = 0;
		uint32_t renderVerts = 0;
		uint32_t mergedPartCount = 1;
		std::vector<std::string> mergedSiblingKeys;
		bool usedProxy = false;
		bool isPhysicsActive = false;
		bool isBodyOrHeadPart = false;
		std::vector<std::string> skeletonBones;
		float3 lastWorldCenter{ 0.0f, 0.0f, 0.0f };
		float lastWorldRadius = 0.0f;
		const void* geometry = nullptr;
	};

	/// Loads MeshOverrides.json (missing file = seeded built-in presets, empty overrides).
	void Load();
	/// Writes MeshOverrides.json. Returns false on I/O failure.
	bool Save();
	bool IsDirty();
	uint64_t GetGeneration();

	/// Fast render-thread lookup cached per BSGeometry*.
	LookupResult Lookup(RE::BSGeometry* a_geometry);

	/// Builds the canonical key and display metadata for a BSGeometry*.
	MeshInfo Describe(RE::BSGeometry* a_geometry);

	/// Records an active cloth mesh for the Scene Cloths browser.
	void RecordActiveCloth(
		RE::BSGeometry* a_geometry,
		const std::string& a_ruleName,
		const MaterialPreset& a_effectiveMaterial,
		uint32_t a_simParticles,
		bool a_usedProxy,
		uint32_t a_mergedPartCount = 1,
		const std::vector<std::string>& a_mergedSiblingKeys = {});

	/// Returns true while a brief non-physics skinned mesh capture window is active.
	bool ShouldCaptureNonPhysics();

	/// Records a non-physics skinned mesh so users can inspect its bones and enable simulation in-game.
	void RecordNonPhysicsMesh(RE::BSGeometry* a_geometry);

	/// Returns world bounding sphere of the currently highlighted mesh (works for non-physics meshes too).
	bool GetHighlightWorldBounds(float3& a_outCenter, float& a_outRadius);

	/// Per-frame housekeeping (debounced auto-save). Called from ClothSimulation::Reset().
	void OnFrame();

	/// Drops cached lookups and captured geometry pointers on game/scene reset.
	void ClearCaches();

	/// Returns hashed key of the highlighted mesh selected in the UI (0 if none / highlight disabled).
	size_t GetHighlightKeyHash();

	/// Computes canonical key hash for matching active cloth instances in DrawOverlay().
	size_t ComputeKeyHash(RE::BSGeometry* a_geometry);

	/// Draws the Scene Cloths browser, Presets table, and floating non-dimming parameter editor window.
	void DrawUI();
}
