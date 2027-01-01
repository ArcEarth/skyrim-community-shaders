#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ClothSim
{
	inline constexpr uint32_t kMaxBodyCapsules = 32;
	inline constexpr uint32_t kMaxEnvPlanes = 6;
	inline constexpr uint32_t kMaxForceFields = 4;

	enum class ColliderGroup : uint8_t
	{
		Torso = 0,
		Leg = 1,
		Arm = 2,
		Head = 3,
		Gear = 4,
		External = 5
	};

	/** @brief Anatomical local basis used when applying capsule endpoint offsets. */
	enum class OffsetFrame : uint8_t
	{
		ActorRoot = 0,
		Pelvis = 1,
		Torso = 2
	};

	/** @brief Mirrors TaperedCapsuleGPU in ClothCommon.hlsli (actor-root-local space). */
	struct alignas(16) TaperedCapsuleGPU
	{
		float4 P0Radius0;  // xyz = start endpoint (actor-local), w = radius at P0
		float4 P1Radius1;  // xyz = end endpoint (actor-local), w = radius at P1
	};
	static_assert(sizeof(TaperedCapsuleGPU) == 32);

	/// @brief Authorable bone-attached tapered capsule entry (loaded from Data/ClothSimulation/Colliders/*.json).
	struct CapsuleSpecDef
	{
		std::string label;
		std::string boneA;
		std::string boneB;  // Empty -> sphere centered on boneA
		float radiusA = 5.0f;
		float radiusB = 5.0f;
		float3 offsetA{ 0.0f, 0.0f, 0.0f };  // Actor-local offset added to boneA
		float3 offsetB{ 0.0f, 0.0f, 0.0f };  // Actor-local offset added to boneB
		ColliderGroup group = ColliderGroup::Torso;
		bool requireAttached = false;      // Skip capsule unless boneA (NiNode) has visible non-culled child geometry
		bool autoFitAttachment = false;    // Fit capsule segment from grip node through attached child worldBound.center
		bool enabled = true;               // Per-capsule toggle (editable live in UI and persisted to ColliderOverrides.json)
	};

	/** @brief Named body collider preset (e.g. cbbe_3ba, vanilla_female, vanilla_male, bhunp, himbo). */
	struct ColliderRigDef
	{
		std::string name;
		float floorOffset = 3.5f;
		float groupScales[5]{ 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };  // Torso, Leg, Arm, Head, Gear radius multipliers
		std::vector<CapsuleSpecDef> capsules;
	};

	/** @brief Debug metadata parallel to ColliderRigState::capsules for 3D debug overlay rendering. */
	struct ColliderDebugMeta
	{
		std::string label;
		ColliderGroup group = ColliderGroup::Torso;
	};

	/** @brief Debug metadata for an analytical Havok environment contact plane (actor-local space). */
	struct EnvPlaneDebugMeta
	{
		float3 centerLocal{ 0.0f, 0.0f, 0.0f };
		float3 normalLocal{ 0.0f, 0.0f, 1.0f };
		std::string label;
	};

	/** @brief Debug metadata for an active explosion blast or shout/projectile force field (actor-local space). */
	struct ForceFieldDebugMeta
	{
		float3 originLocal{ 0.0f, 0.0f, 0.0f };
		float3 dirLocal{ 0.0f, 0.0f, 0.0f };
		float radius = 0.0f;
		float strength = 0.0f;
		bool isDirectional = false;
	};

	/** @brief Evaluates analytical tapered capsule colliders, external actors/mounts, env planes, forces, wetness, and water in actor-local space. */
	struct ColliderRigState
	{
		TaperedCapsuleGPU capsules[kMaxBodyCapsules]{};
		ColliderDebugMeta debugMeta[kMaxBodyCapsules]{};
		uint32_t capsuleCount = 0;
		uint32_t selfCapsuleCount = 0;
		uint32_t bodyCoreCapsuleCount = 0;
		float4 bodyCenterLocal{ 0.0f, 0.0f, 0.0f, 0.0f };  // xyz = pelvis centerline (actor-local), w = valid (0/1)
		float floorLocalZ = -100.0f;

		float4 envPlanes[kMaxEnvPlanes]{};
		EnvPlaneDebugMeta envPlaneDebug[kMaxEnvPlanes]{};
		uint32_t envPlaneCount = 0;
		float4 waterParams{ -1e5f, 0.0f, 0.0f, 0.0f };

		uint32_t forceFieldCount = 0;
		float4 forcePosRadius[kMaxForceFields]{};     // xyz = originLocal, w = radius
		float4 forceDirStrength[kMaxForceFields]{};   // xyz = unit dirLocal or 0 for radial, w = strength
		ForceFieldDebugMeta forceDebug[kMaxForceFields]{};

		float wetness = 0.0f;          // 0..1 accumulated cloth wetness
		uint8_t wetnessSource = 0;     // 0 = Dry, 1 = Rain, 2 = Soaked, 3 = Drying
		bool isSheltered = false;
	};

	/** @brief Cached bone pointers for fast per-frame capsule evaluation (zero string searches or scene-graph walks). */
	struct ResolvedCapsuleBone
	{
		RE::NiPointer<RE::NiAVObject> boneA;  // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> boneB;  // holder: ClothSimulation.Instances
		float radiusA = 5.0f;
		float radiusB = 5.0f;
		float3 offsetA{ 0.0f, 0.0f, 0.0f };
		float3 offsetB{ 0.0f, 0.0f, 0.0f };
		std::string label;
		ColliderGroup group = ColliderGroup::Torso;
		OffsetFrame frameA = OffsetFrame::ActorRoot;
		OffsetFrame frameB = OffsetFrame::ActorRoot;
		bool requireAttached = false;
		bool autoFitAttachment = false;
		bool enabled = true;
	};

	struct ResolvedColliderRig
	{
		std::string rigName;
		float floorOffset = 3.5f;
		float groupScales[5]{ 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
		std::vector<ResolvedCapsuleBone> capsules;
		RE::NiPointer<RE::NiAVObject> pelvisBone;         // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> spineBone;          // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> spine1Bone;         // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> neckBone;           // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> leftUpperArmBone;   // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> rightUpperArmBone;  // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> leftThighBone;      // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> rightThighBone;     // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> leftCalfBone;       // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> rightCalfBone;      // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> leftFoot;           // holder: ClothSimulation.Instances
		RE::NiPointer<RE::NiAVObject> rightFoot;          // holder: ClothSimulation.Instances
		bool valid = false;
	};

	/** @brief Returns the owning actor's single ground-truth 3D skeleton root (never climbs into the cell root). */
	RE::NiNode* ResolveActorSkeletonRoot(const RE::BSGeometry* a_geometry, const RE::NiSkinInstance* a_skin);

	/** @brief Returns the built-in calibrated humanoid collider rig used as fallback when no JSON preset is matched. */
	ColliderRigDef BuildDefaultHumanoidColliderRig();

	/** @brief Resolves bone names in a ColliderRigDef into cached NiAVObject pointers once per instance or rig switch. */
	void ResolveBodyColliderRig(
		const RE::BSGeometry* a_geometry,
		const RE::NiSkinInstance* a_skinInstance,
		const ColliderRigDef* a_rigDef,
		ResolvedColliderRig& a_outResolved);

	/** @brief Evaluates a pre-resolved collider rig in actor-root-local space using direct bone pointer reads. */
	void EvaluateResolvedBodyColliderRig(
		const ResolvedColliderRig& a_resolved,
		const RE::NiTransform& a_invRootWorld,
		float a_radiusScale,
		ColliderRigState& a_outState,
		bool a_includeEquippedGear = true);

	/**
	 * @brief Evaluates bone-attached tapered capsules from a ColliderRigDef for an actor skeleton.
	 *
	 * Uses the owning actor's 3D skeleton root (never climbs into the cell root) so missing armor
	 * skin-palette bones resolve accurately on the owning actor.
	 */
	void EvaluateBodyColliderRig(
		const RE::BSGeometry* a_geometry,
		const RE::NiSkinInstance* a_skinInstance,
		const RE::NiTransform& a_invRootWorld,
		const ColliderRigDef* a_rigDef,
		float a_radiusScale,
		ColliderRigState& a_outState,
		bool a_includeEquippedGear = true);
}
