#pragma once

#include "ClothSimulation/ClothColliderRig.h"
#include "ClothSimulation/ClothConfig.h"
#include "ClothSimulation/ClothSmpInterop.h"
#include "ClothSimulation/ClothTopology.h"
#include "OverlayFeature.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace org
{
	class Buffer;
}

namespace ClothSim
{
	struct DebugParticlesBox;
	struct FramePacket;
}

namespace SceneRenderer::Api
{
	class ShadingFieldCapture;
}

/**
 * @brief GPU-driven Chaos Cloth-inspired Substepped XPBD cloth and hair simulation feature (ORG/DCLF).
 *
 * Game-thread discovery and simulation preparation run inside DCLF's ShadingFieldCapture callback,
 * publishing per-object slice rows (`cloth-slices`, t24) and an immutable ClothSim::FramePacket.
 * GPU compute passes (ClothSimulationPasses) execute in DCLF's `shadow` epoch before shadow maps,
 * Z-prepass, G-buffer, forward, reflection, and first-person draws, writing the shared
 * ClothOutputVertices arena buffer (`cs.cloth.output-vertices`, t16).
 */
struct ClothSimulation : OverlayFeature
{
public:
	struct Settings
	{
		bool Enabled = true;
		float MaxDistance = 2048.0f;
		uint32_t MaxSimulatedInstances = 8;
		uint32_t Substeps = 6;
		float GravityScale = 1.0f;
		float WindScale = 1.0f;
		bool AutoHarvestClothBones = false;
		bool ImportSmpCloths = true;
		bool DisableSmpOnTakeover = true;
		bool OverrideMaterialPresets = false;
		float Damping = 0.8f;
		float StretchCompliance = 0.000008f;
		float BendCompliance = 0.000015f;
		float InertiaScale = 0.85f;
		float DragCoeff = 2.4f;
		float LiftCoeff = 1.8f;
		float AnimDrive = 0.0f;
		std::string ColliderRigPreset = "cbbe_3ba";
		float ColliderRadiusScale = 1.04f;
		float CollisionMargin = 1.0f;
		float SeamCollisionFade = 6.0f;
		bool CullCollidersPerCloth = true;
		bool CollideWithEquippedGear = true;
		bool CollideWithNearbyActors = true;
		bool CollideWithEnvironment = true;
		bool EnableWaterInteraction = true;
		bool EnableGameplayForces = true;
		bool EnableWetnessPhysics = true;
		bool EnableProxyMesh = true;
		uint32_t ProxyTargetParticles = 640;
		bool MergeSplitEquipmentParts = true;
		bool SubsteppedInertia = true;
		bool AntiTunnelingCollision = false;
		bool OppositeSideTrapUnwind = false;
		bool EnableSelfCollision = true;
		bool SelfCollisionPlayerOnly = false;
		int SelfCollisionOverrideMode = 0;  // 0=Off, 1=Point-Point, 2=Point-Triangle
		float SelfCollisionThickness = 0.85f;
		float SelfCollisionFriction = 0.25f;
		float SelfCollisionStiffness = 0.50f;
		float BackstopStrength = 0.0f;
		float Friction = 0.25f;
	};

	/** @brief Mirrors ClothSim::ClothSliceRow in ClothVS.hlsli (128 bytes, t24 FrameRowSet). */
	struct alignas(16) SliceRow
	{
		float4 RootToWorld[3]{};
		float4 PrevRootToWorld[3]{};
		uint32_t VertexOffset = 0;
		uint32_t VertexCount = 0;
		float BlendScale = 0.0f;
		float InterpAlpha = 1.0f;
		float PrevInterpAlpha = 0.0f;
		uint32_t Pad0 = 0;
		uint32_t Pad1 = 0;
		uint32_t Pad2 = 0;
	};
	static_assert(sizeof(SliceRow) == 128);
	static_assert(sizeof(SliceRow) % 16 == 0);

	struct TopologyCacheKey
	{
		std::vector<const void*> vbPtrs;
		uint32_t vertexCount = 0;
		uint64_t vertexHash = 0;
		uint64_t configHash = 0;
		bool operator==(const TopologyCacheKey&) const = default;
	};

	struct TopologyCacheKeyHash
	{
		size_t operator()(const TopologyCacheKey& a_k) const noexcept
		{
			size_t h = std::hash<uint64_t>{}(a_k.configHash);
			h ^= std::hash<uint64_t>{}(a_k.vertexHash ^ (static_cast<uint64_t>(a_k.vertexCount) << 32)) + 0x517cc1b727220a95ull;
			for (const void* p : a_k.vbPtrs) {
				h ^= std::hash<const void*>{}(p) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
			}
			return h;
		}
	};

	struct MemberGeometry
	{
		RE::NiPointer<RE::BSGeometry> geometry;  // holder: ClothSimulation.Instances
		uint32_t vertexOffset = 0;
		uint32_t vertexCount = 0;
		size_t meshKeyHash = 0;
		bool allowSiblingMerge = true;
		uint32_t sliceRowIndex = 0;
		uint32_t dclfSlot = UINT32_MAX;
	};

	struct ActiveInstance
	{
		std::vector<MemberGeometry> members;
		std::shared_ptr<ClothSim::CookedTopology> topology;
		ClothSim::ResolvedClothConfig config{};
		ClothSim::MaterialPreset baseMaterial{};
		ClothSim::ResolvedColliderRig resolvedColliders{};
		std::shared_ptr<org::Buffer> particleStateBuffer;
		std::shared_ptr<org::Buffer> proxyFrameBuffer;
		std::shared_ptr<std::atomic<bool>> gpuInitialized = std::make_shared<std::atomic<bool>>(false);
		uint32_t arenaOffset = UINT32_MAX;

		RE::NiTransform prevRootWorld{};
		RE::NiTransform curRootWorld{};
		float4 prevRootToWorld[3]{};
		float4 curRootToWorld[3]{};
		bool hasPrevFrame = false;
		bool simulatedThisFrame = false;
		bool boundPadded = false;
		uint32_t fullFinalizeFrames = 4u;  // Run non-compact FinalizeCS for first few frames to clear reused arena slice
		bool loggedOverLimit = false;
		float lastSeenTime = 0.0f;
		float lastCameraDist = 0.0f;
		float currentBlendScale = 1.0f;

		// Petticoat / crinoline adaptive hem lag state
		RE::NiPoint3 petticoatSmoothedHem{ 0.0f, 0.0f, 0.0f };
		bool hasPetticoatState = false;
		ClothSim::TaperedCapsuleGPU debugPetticoatCapsules[2]{};
		bool debugPetticoatActive = false;

		// Debug-only snapshot data (populated only while 3D debug overlay is enabled)
		ClothSim::ColliderRigState debugColliders{};
		RE::NiPoint3 debugWindWorld{ 0.0f, 0.0f, 0.0f };
		float debugWindGust = 0.0f;
		float debugCollisionMargin = 0.5f;
		std::shared_ptr<ClothSim::DebugParticlesBox> debugParticlesPtr;
		std::vector<ClothSim::SimParticleStateGPU> debugParticles;

		~ActiveInstance();
	};

	struct DebugHighlightBounds
	{
		size_t meshKeyHash = 0;
		RE::NiPoint3 center{};
		float radius = 0.0f;
	};

	struct DebugOverlayInstance
	{
		std::shared_ptr<const ClothSim::CookedTopology> topology;
		const void* actorKey = nullptr;
		RE::NiTransform rootWorld{};
		bool debugPetticoatActive = false;
		ClothSim::TaperedCapsuleGPU debugPetticoatCapsules[2]{};
		ClothSim::ColliderRigState debugColliders{};
		float debugCollisionMargin = 0.5f;
		RE::NiPoint3 debugWindWorld{ 0.0f, 0.0f, 0.0f };
		float debugWindGust = 0.0f;
		std::vector<ClothSim::SimParticleStateGPU> debugParticles;
		std::vector<DebugHighlightBounds> highlights;
	};

	struct DebugOverlaySnapshot
	{
		std::vector<DebugOverlayInstance> instances;
	};

	struct SliceUpdate
	{
		uint32_t slot = 0;
		SliceRow row{};
		bool isPlayer = false;
	};

	Settings settings;

	virtual inline std::string GetName() override { return "Cloth Simulation"; }
	virtual inline std::string GetDisplayName() override { return T("feature.cloth_simulation.name", "Cloth Simulation"); }
	virtual inline std::string GetShortName() override { return "ClothSimulation"; }
	virtual inline std::string_view GetShaderDefineName() override { return "CLOTH_SIM"; }
	virtual inline bool HasShaderDefine(RE::BSShader::Type a_type) override
	{
		return a_type == RE::BSShader::Type::Lighting || a_type == RE::BSShader::Type::Utility;
	}
	virtual std::string_view GetCategory() const override { return FeatureCategories::kCharacters; }

	virtual std::pair<std::string, std::vector<std::string>> GetFeatureSummary() override
	{
		return {
			T("feature.cloth_simulation.description", "GPU-driven Chaos-style XPBD mesh simulation for capes, robes, and hair."),
			{
				T("feature.cloth_simulation.key_feature_1", "Zero-readback substepped XPBD solver synced across shadows, depth, lighting, and motion vectors."),
				T("feature.cloth_simulation.key_feature_2", "Data-driven JSON materials, collider rigs, UV masks, multi-NPC LOD, and 3D collider debug overlay.")
			}
		};
	}

	virtual void DrawSettings() override;
	virtual bool HasDebugSection() const override { return true; }
	virtual void DrawDebugSection() override;
	virtual bool IsOverlayVisible() const override;
	virtual void DrawOverlay() override;
	virtual void LoadSettings(json& o_json) override;
	virtual void SaveSettings(json& o_json) override;
	virtual void RestoreDefaultSettings() override;

	virtual void PostPostLoad() override;
	virtual void SetupResources() override;
	virtual void Reset() override;
	virtual void GameReset() override;

	/** @brief Called on the game thread by the DCLF integration during ShadingFieldCapture. */
	std::shared_ptr<ClothSim::FramePacket> CaptureForDclf(
		std::span<RE::BSGeometry* const> a_objectGeometry,
		std::span<const uint32_t> a_changedObjects,
		std::span<const uint32_t> a_freedObjects,
		std::vector<SliceUpdate>& a_outSliceUpdates,
		bool& a_outClearAllSlices);

	/** @brief Reloads Data/ClothSimulation JSON configs + masks and recooks active instances. */
	void ReloadConfigsAndRecook();

	/** @brief Pushes live edits from ConfigRegistry's collider rig into cached ResolvedColliderRig instances without recooking topology. */
	void SyncLiveColliderRigParams(std::string_view a_rigName);

	/** @brief Receives SKSE messages from hdtSMP64 (FSMP v2.x IMeshOwner startup handshake). */
	void OnFsmpMessage(SKSE::MessagingInterface::Message* a_msg);

	/** @brief Writes a structured [ClothSimulation][Perf] summary to CommunityShaders.log. */
	void LogPerformanceReport() const;

	struct Hooks;

private:
	void RegisterOrTouchGeometry(RE::BSGeometry* a_geom, uint32_t a_slot);
	void ClearInstances();
	void RequestRecook(bool a_clearInstances, bool a_clearTopologyCache, bool a_clearRejected);

	ClothSim::ConfigRegistry configRegistry;
	ClothSim::SmpImporter smpImporter;
	ClothSim::SmpHandoffManager smpHandoff;

	struct InstanceBinding
	{
		std::shared_ptr<ActiveInstance> inst;
		uint32_t memberIdx = 0;
	};

	std::unordered_map<TopologyCacheKey, std::shared_ptr<ClothSim::CookedTopology>, TopologyCacheKeyHash> topologyCache;
	std::unordered_map<const RE::NiNode*, ClothSim::ResolvedColliderRig> actorColliderRigs;
	std::unordered_map<const RE::BSGeometry*, InstanceBinding> activeInstances;
	std::unordered_map<uint32_t, const RE::BSGeometry*> slotToGeometry;
	std::vector<std::shared_ptr<ActiveInstance>> uniqueInstances;
	std::unordered_set<const RE::BSGeometry*> rejectedGeometries;
	mutable std::mutex debugSnapshotMutex;
	std::shared_ptr<const DebugOverlaySnapshot> debugSnapshot;

	uint64_t instanceSetGen = 1;
	uint64_t packetSerial = 1;

	float frameDt = 0.0f;
	float simTime = 0.0f;
	float prevSimTime = 0.0f;
	bool simActiveThisFrame = false;
	bool needsFullRescan = true;
	bool pendingClearAllSlices = false;
	std::atomic<bool> pendingClearInstances{ false };
	std::atomic<bool> pendingClearTopologyCache{ false };
	std::atomic<bool> pendingClearRejected{ false };
	std::atomic<bool> pendingReloadConfigs{ false };
	std::atomic<bool> pendingClearSmpCache{ false };
	std::atomic<bool> pendingRestoreSmp{ false };

	// Debug controls & 3D overlay toggles
	bool debugBypassSim = false;
	bool debugForceTestWind = false;
	float debugTestWindSpeed = 280.0f;
	bool debugResetRequested = false;

	bool debugShowColliders = false;
	bool debugShowWorldColliders = true;
	bool debugShowCollisionMargin = true;
	bool debugShowColliderLabels = true;
	bool debugShowClothWireframe = false;
	bool debugShowTethers = false;
	bool debugShowWindVector = false;

	bool debugTrackPerformance = false;
	bool debugForceLegacySolver = false;

	uint32_t lastSimulatedCount = 0;
	uint32_t lastDrawHitCount = 0;
	uint32_t lastCapsuleCount = 0;
	uint32_t lastRawCapsuleChecks = 0;
	uint32_t lastKeptCapsuleChecks = 0;
	uint32_t lastDispatchCount = 0;
	uint32_t lastTotalActiveParticles = 0;
	uint32_t lastTotalConstraints = 0;
	uint32_t lastTotalFinalizeVerts = 0;
	uint64_t lastMeshConfigGen = 0;
	float lastBeginDrawMs = 0.0f;
	float4 lastWindDebug{};  // xy = dir, z = baseSpeed, w = gust
	bool lastWindOutdoor = false;
};
