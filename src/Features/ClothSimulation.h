#pragma once

#include "Buffer.h"
#include "ClothSimulation/ClothColliderRig.h"
#include "ClothSimulation/ClothConfig.h"
#include "ClothSimulation/ClothSmpInterop.h"
#include "ClothSimulation/ClothTopology.h"
#include "OverlayFeature.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/**
 * @brief GPU-driven Chaos Cloth-inspired Substepped XPBD cloth and hair simulation feature.
 *
 * Executes actor-local XPBD compute passes (fused LDS SkinTarget + Substepped XPBD -> compact FinalizeTBN)
 * in PreShadowMaps() so shadow maps, depth prepass, GBuffer/lighting, and per-vertex motion vectors all
 * consume the exact same deformed geometry with zero CPU readback during normal gameplay.
 *
 * Inherits OverlayFeature solely to render optional 3D debug visualizations (tapered body colliders,
 * collision margin shells, live cloth wireframe/contacts, LRA tethers, and wind vectors) while playing.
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

	/** @brief Mirrors ClothDrawCB in ClothVS.hlsli (bound at VS b8). */
	struct alignas(16) DrawCB
	{
		float4 RootToWorld[3];
		float4 PrevRootToWorld[3];
		uint32_t VertexOffset = 0;
		uint32_t VertexCount = 0;
		float BlendScale = 0.0f;
		float DebugMode = 0.0f;
	};
	static_assert(sizeof(DrawCB) == 112);

	/** @brief Mirrors ClothSimFrameCB in ClothCommon.hlsli (bound at CS b0). */
	struct alignas(16) SimFrameCB
	{
		float4 DeltaRootLocal[3];
		float4 GravityLocal;    // xyz = gravity accel in actor-local space, w = damping
		float4 WindLocal;       // xyz = wind velocity in actor-local space, w = gust
		float4 SolverParams0;   // x = frameDt, y = subDt, z = inertiaScale, w = maxInertiaStep
		float4 SolverParams1;   // x = dragCoeff, y = liftCoeff, z = animDrive, w = maxSpeed
		float4 CollideParams;   // x = maxDistScale, y = backstopStrength, z = collisionMargin, w = friction
		float4 FloorAndTime;    // x = floorLocalZ, y = simTime, z = prevSimTime, w = tetherSlack
		uint32_t Counts[4];     // x = activeSimCount, y = renderVertexCount, z = boneCount, w = capsuleCount
		uint32_t Flags[4];      // x = resetSim, y = debugBypassSim, z = overrideAllVerts, w = compactFinalize
		float4 FusedParams;     // x = stretchCompliance, y = bendCompliance, z = seamFadeDist, w = overfitFraction
		uint32_t BatchCounts[4];  // x = stretchBatchCount, y = bendBatchCount, z = activeRenderVertCount, w = substeps
		uint32_t BoneSlice[4];    // x = boneBaseFloat4Offset, y = envPlaneCount, z = selfCapsuleCount, w = forceFieldCount
		ClothSim::TaperedCapsuleGPU Capsules[ClothSim::kMaxBodyCapsules];
		float4 WaterParams;                                  // x = waterLocalZ, y = buoyancyAccel, z = waterDragRate, w = enabled
		float4 EnvPlanes[ClothSim::kMaxEnvPlanes];           // xyz = unit outward normal (actor-local), w = plane offset d
		float4 ClothForcePosRadius[ClothSim::kMaxForceFields];    // xyz = originLocal, w = radius
		float4 ClothForceDirStrength[ClothSim::kMaxForceFields];  // xyz = unit dirLocal or 0 for radial, w = strength
		ClothSim::TaperedCapsuleGPU ClothPetticoatCapsules[2]{};
		float4 ClothPetticoatParams{ 0.0f, 0.0f, 0.0f, 0.0f };  // x = softStiffness, y = solverFeatureFlags bitmask (1=SubsteppedInertia, 2=AntiTunneling, 4=TrapUnwind), z = hasSignedLayerConstraints (0/1), w = bodyCoreCapsuleCount
		float4 ClothBodyCenter{ 0.0f, 0.0f, 0.0f, 0.0f };        // xyz = pelvis centerline (actor-local), w = valid (0/1)
		float4 ClothSelfColParams{ 0.0f, 0.0f, 0.0f, 0.0f };     // x = thickness, y = friction, z = stiffness, w = cellSize
		uint32_t ClothSelfColCounts[4]{ 0u, 0u, 1u, 0u };        // x = mode (0=off, 1=point, 2=triangle), y = simTriCount, z = substepStride, w = flags
	};
	static_assert(sizeof(SimFrameCB) % 16 == 0);

	/** @brief Mirrors ClothSelfColScratch in ClothCommon.hlsli (multi-workgroup Point-Triangle self-collision). */
	struct alignas(16) SelfColScratchGPU
	{
		float4 Pos;
		float4 Vel;
	};
	static_assert(sizeof(SelfColScratchGPU) == 32);

	/** @brief Mirrors ClothSubstepCB in legacy multi-dispatch predict/solve/collide CS (bound at CS b1). */
	struct alignas(16) SubstepCB
	{
		uint32_t BatchOffset = 0;
		uint32_t BatchCount = 0;
		float BatchCompliance = 0.0f;
		float SubstepAlpha = 1.0f;
	};
	static_assert(sizeof(SubstepCB) == 16);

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
		RE::NiPointer<RE::BSGeometry> geometry;
		uint32_t vertexOffset = 0;
		uint32_t vertexCount = 0;
		size_t meshKeyHash = 0;
		bool allowSiblingMerge = true;
		std::unique_ptr<ConstantBuffer> drawCB;
	};

	struct ActiveInstance
	{
		std::vector<MemberGeometry> members;
		std::shared_ptr<ClothSim::CookedTopology> topology;
		ClothSim::ResolvedClothConfig config{};
		ClothSim::MaterialPreset baseMaterial{};
		ClothSim::ResolvedColliderRig resolvedColliders{};
		std::unique_ptr<Buffer> particleStateBuffer;
		std::unique_ptr<Buffer> proxyFrameBuffer;
		std::unique_ptr<Buffer> outputBuffer;

		RE::NiTransform prevRootWorld{};
		RE::NiTransform curRootWorld{};
		float4 prevRootToWorld[3]{};
		float4 curRootToWorld[3]{};
		bool hasPrevFrame = false;
		bool simulatedThisFrame = false;
		bool boundPadded = false;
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
		winrt::com_ptr<ID3D11Buffer> debugReadbackBuffer;
		std::vector<ClothSim::SimParticleStateGPU> debugParticles;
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
	virtual void ClearShaderCache() override;
	virtual void Reset() override;
	virtual void GameReset() override;
	virtual void OnSceneTransitionReset(bool a_opening) override;

	virtual bool WantsPreShadowMapsHook() const override { return true; }
	virtual void PreShadowMaps() override;

	/** @brief Tracks cloth geometries entering Lighting or Utility draws between SetupGeometry and RestoreGeometry. */
	void BeginDraw(RE::BSRenderPass* a_pass);
	void EndDraw();

	/** @brief Binds VS b8 and t121 for active Lighting/Utility draws when they differ from what is currently bound. */
	void SetShaderResources(ID3D11DeviceContext* a_context);

	/** @brief Reloads Data/ClothSimulation JSON configs + masks and recooks active instances. */
	void ReloadConfigsAndRecook();

	/** @brief Pushes live edits from ConfigRegistry's collider rig into cached ResolvedColliderRig instances without recooking topology. */
	void SyncLiveColliderRigParams(std::string_view a_rigName);

	/** @brief Receives SKSE messages from hdtSMP64 (FSMP v2.x IMeshOwner startup handshake). */
	void OnFsmpMessage(SKSE::MessagingInterface::Message* a_msg);

	/** @brief Writes a structured [ClothSimulation][Perf] summary of rolling GPU/CPU timings to CommunityShaders.log. */
	void LogPerformanceReport() const;

	struct Hooks;

private:
	struct PreparedFrameSim
	{
		ActiveInstance* inst = nullptr;
		SimFrameCB frameData{};
		float4 curRootRows[3]{};
		RE::NiTransform rootWorld{};
		bool resetSim = false;
		bool pausedFrozen = false;
		bool useFused = false;
		uint32_t substeps = 0;
		uint32_t selfColMode = 0;
		float stretchComp = 0.0f;
		float bendComp = 0.0f;
	};

	bool EnsureComputeShaders();
	void EnsureBoneBufferCapacity(uint32_t a_requiredFloat4s);
	void EnsureSelfColScratchCapacity(uint32_t a_requiredParticles);
	void RegisterOrTouchInstance(RE::BSRenderPass* a_pass);
	void ReadbackDebugParticles(ActiveInstance& a_instance, ID3D11DeviceContext* a_context);
	void ClearInstances();

	ClothSim::ConfigRegistry configRegistry;
	ClothSim::SmpImporter smpImporter;
	ClothSim::SmpHandoffManager smpHandoff;

	std::unique_ptr<ConstantBuffer> drawOffCB;
	std::unique_ptr<ConstantBuffer> simFrameCB;
	std::unique_ptr<ConstantBuffer> substepCB;
	std::unique_ptr<Buffer> curBonesBuffer;
	uint32_t boneBufferCapacity = 0;  // capacity in bones (3 * float4 each)
	std::unique_ptr<Buffer> selfColScratchBuffer;
	uint32_t selfColScratchCapacity = 0;  // capacity in particles
	std::vector<float4> scratchBones;
	std::vector<PreparedFrameSim> preparedSims;

	winrt::com_ptr<ID3D11ComputeShader> simulateFusedCS;
	winrt::com_ptr<ID3D11ComputeShader> selfCollideTriCS;
	winrt::com_ptr<ID3D11ComputeShader> selfCollideApplyCS;
	winrt::com_ptr<ID3D11ComputeShader> skinTargetCS;
	winrt::com_ptr<ID3D11ComputeShader> predictCS;
	winrt::com_ptr<ID3D11ComputeShader> solveConstraintsCS;
	winrt::com_ptr<ID3D11ComputeShader> collideCS;
	winrt::com_ptr<ID3D11ComputeShader> proxyNormalsCS;
	winrt::com_ptr<ID3D11ComputeShader> finalizeCS;

	struct InstanceBinding
	{
		std::shared_ptr<ActiveInstance> inst;
		uint32_t memberIdx = 0;
	};

	std::unordered_map<TopologyCacheKey, std::shared_ptr<ClothSim::CookedTopology>, TopologyCacheKeyHash> topologyCache;
	std::unordered_map<const RE::NiNode*, ClothSim::ResolvedColliderRig> actorColliderRigs;
	std::unordered_map<const RE::BSGeometry*, InstanceBinding> activeInstances;
	std::vector<std::shared_ptr<ActiveInstance>> uniqueInstances;
	std::unordered_set<const RE::BSGeometry*> rejectedGeometries;

	ID3D11Buffer* currentDrawCB = nullptr;
	ID3D11ShaderResourceView* currentDrawSRV = nullptr;

	ID3D11Buffer* boundDrawCB = nullptr;
	ID3D11ShaderResourceView* boundDrawSRV = nullptr;

	float frameDt = 0.0f;
	float simTime = 0.0f;
	float prevSimTime = 0.0f;
	bool simActiveThisFrame = false;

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

	// Performance tracker & A/B solver toggle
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
	double beginDrawAccumMs = 0.0;
	float lastBeginDrawMs = 0.0f;
	double qpcTicksToMs = 0.0;
};
