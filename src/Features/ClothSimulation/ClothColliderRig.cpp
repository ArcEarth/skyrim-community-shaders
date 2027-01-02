#include "ClothColliderRig.h"

#include <RE/A/Actor.h>
#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <string_view>

namespace ClothSim
{
	namespace
	{
		bool ContainsCaseInsensitive(std::string_view a_haystack, std::string_view a_needle)
		{
			if (a_needle.empty() || a_haystack.size() < a_needle.size())
				return false;
			auto it = std::search(
				a_haystack.begin(), a_haystack.end(),
				a_needle.begin(), a_needle.end(),
				[](char a_lhs, char a_rhs) {
					return std::tolower(static_cast<unsigned char>(a_lhs)) == std::tolower(static_cast<unsigned char>(a_rhs));
				});
			return it != a_haystack.end();
		}

		OffsetFrame ClassifyOffsetFrame(std::string_view a_boneName)
		{
			if (a_boneName.empty())
				return OffsetFrame::ActorRoot;
			if (ContainsCaseInsensitive(a_boneName, "pelvis") ||
				ContainsCaseInsensitive(a_boneName, "thigh") ||
				ContainsCaseInsensitive(a_boneName, "calf") ||
				ContainsCaseInsensitive(a_boneName, "foot") ||
				ContainsCaseInsensitive(a_boneName, "toe") ||
				ContainsCaseInsensitive(a_boneName, "butt")) {
				return OffsetFrame::Pelvis;
			}
			if (ContainsCaseInsensitive(a_boneName, "spine") ||
				ContainsCaseInsensitive(a_boneName, "neck") ||
				ContainsCaseInsensitive(a_boneName, "clavicle") ||
				ContainsCaseInsensitive(a_boneName, "upperarm") ||
				ContainsCaseInsensitive(a_boneName, "forearm") ||
				ContainsCaseInsensitive(a_boneName, "hand") ||
				ContainsCaseInsensitive(a_boneName, "finger") ||
				ContainsCaseInsensitive(a_boneName, "breast") ||
				ContainsCaseInsensitive(a_boneName, "head")) {
				return OffsetFrame::Torso;
			}
			return OffsetFrame::ActorRoot;
		}

		RE::NiAVObject* FindBone(const RE::NiSkinInstance* a_skin, RE::NiNode* a_skeletonRoot, std::string_view a_name)
		{
			if (a_name.empty())
				return nullptr;

			// Prefer the coherent actor skeleton root so a 1st-person skinInstance can never mix
			// 1st-person bones with 3rd-person fallback bones inside one collider rig.
			if (a_skeletonRoot) {
				if (auto* found = a_skeletonRoot->GetObjectByName(RE::BSFixedString(a_name)))
					return found;
			}
			if (a_skin && a_skin->skinData && a_skin->bones) {
				const uint32_t count = a_skin->skinData->GetBoneCount();
				for (uint32_t i = 0; i < count; ++i) {
					if (auto* b = a_skin->bones[i]; b && !b->name.empty() && std::string_view(b->name.c_str()) == a_name)
						return b;
				}
			}
			return nullptr;
		}

		struct LocalBasis
		{
			RE::NiPoint3 right{ 1.0f, 0.0f, 0.0f };
			RE::NiPoint3 front{ 0.0f, 1.0f, 0.0f };
			RE::NiPoint3 up{ 0.0f, 0.0f, 1.0f };
		};

		float DotVec(const RE::NiPoint3& a, const RE::NiPoint3& b)
		{
			return a.x * b.x + a.y * b.y + a.z * b.z;
		}

		RE::NiPoint3 CrossVec(const RE::NiPoint3& a, const RE::NiPoint3& b)
		{
			return {
				a.y * b.z - a.z * b.y,
				a.z * b.x - a.x * b.z,
				a.x * b.y - a.y * b.x
			};
		}

		bool TryNormalize(RE::NiPoint3& v)
		{
			const float lenSq = DotVec(v, v);
			if (lenSq < 1e-4f)
				return false;
			const float inv = 1.0f / std::sqrt(lenSq);
			v.x *= inv;
			v.y *= inv;
			v.z *= inv;
			return true;
		}

		LocalBasis BuildPelvisBasis(const ResolvedColliderRig& a_resolved, const RE::NiTransform& a_invRootWorld)
		{
			LocalBasis basis{};
			if (!a_resolved.leftThighBone || !a_resolved.rightThighBone || !a_resolved.pelvisBone || !a_resolved.spine1Bone)
				return basis;

			const RE::NiPoint3 lThigh = a_invRootWorld * a_resolved.leftThighBone->world.translate;
			const RE::NiPoint3 rThigh = a_invRootWorld * a_resolved.rightThighBone->world.translate;
			const RE::NiPoint3 pelvis = a_invRootWorld * a_resolved.pelvisBone->world.translate;
			const RE::NiPoint3 spine1 = a_invRootWorld * a_resolved.spine1Bone->world.translate;

			RE::NiPoint3 right = rThigh - lThigh;
			if (!TryNormalize(right))
				return basis;

			RE::NiPoint3 upRaw = spine1 - pelvis;
			const float proj = DotVec(upRaw, right);
			RE::NiPoint3 up = upRaw - right * proj;
			if (!TryNormalize(up))
				return basis;

			RE::NiPoint3 front = CrossVec(up, right);
			if (!TryNormalize(front))
				return basis;

			basis.right = right;
			basis.front = front;
			basis.up = up;
			return basis;
		}

		LocalBasis BuildTorsoBasis(const ResolvedColliderRig& a_resolved, const RE::NiTransform& a_invRootWorld)
		{
			LocalBasis basis{};
			if (!a_resolved.neckBone || !a_resolved.spineBone || !a_resolved.leftUpperArmBone || !a_resolved.rightUpperArmBone)
				return basis;

			const RE::NiPoint3 neck = a_invRootWorld * a_resolved.neckBone->world.translate;
			const RE::NiPoint3 spine = a_invRootWorld * a_resolved.spineBone->world.translate;
			const RE::NiPoint3 lUar = a_invRootWorld * a_resolved.leftUpperArmBone->world.translate;
			const RE::NiPoint3 rUar = a_invRootWorld * a_resolved.rightUpperArmBone->world.translate;

			RE::NiPoint3 up = neck - spine;
			if (!TryNormalize(up))
				return basis;

			RE::NiPoint3 rightRaw = rUar - lUar;
			const float proj = DotVec(rightRaw, up);
			RE::NiPoint3 right = rightRaw - up * proj;
			if (!TryNormalize(right))
				return basis;

			RE::NiPoint3 front = CrossVec(up, right);
			if (!TryNormalize(front))
				return basis;

			basis.right = right;
			basis.front = front;
			basis.up = up;
			return basis;
		}
		RE::NiAVObject* FindVisibleAttachedChild(RE::NiAVObject* a_node)
		{
			auto* niNode = a_node ? a_node->AsNode() : nullptr;
			if (!niNode)
				return nullptr;
			for (const auto& child : niNode->GetChildren()) {
				if (child && !child->GetAppCulled())
					return child.get();
			}
			return nullptr;
		}
	}

	RE::NiNode* ResolveActorSkeletonRoot(const RE::BSGeometry* a_geometry, const RE::NiSkinInstance* a_skin)
	{
		auto findOwnerActor = [](const RE::NiAVObject* a_start) -> RE::Actor* {
			for (const RE::NiAVObject* cur = a_start; cur; cur = cur->parent) {
				if (auto* userData = cur->GetUserData()) {
					if (auto* actor = userData->As<RE::Actor>())
						return actor;
				}
			}
			return nullptr;
		};

		RE::Actor* ownerActor = findOwnerActor(a_geometry);
		if (!ownerActor && a_skin)
			ownerActor = findOwnerActor(a_skin->rootParent);

		if (ownerActor) {
			if (auto* actor3D = ownerActor->Get3D(false)) {
				if (auto* node = actor3D->AsNode())
					return node;
			}
		}

		// Safe fallback: only walk upward while parent shares the exact same non-null userData (never enter cell root).
		RE::NiNode* root = (a_skin && a_skin->rootParent) ? a_skin->rootParent->AsNode() : nullptr;
		if (!root)
			return nullptr;
		auto* baseUser = root->GetUserData();
		while (baseUser && root->parent && root->parent->GetUserData() == baseUser) {
			root = root->parent;
		}
		return root;
	}

	ColliderRigDef BuildDefaultHumanoidColliderRig()
	{
		ColliderRigDef rig{};
		rig.name = "cbbe_3ba";
		rig.floorOffset = 3.5f;
		// Calibrated 23-body + 5-gear capsule volumetric rig measured against CBBE 3BA femalebody_1.nif & XP32 skeleton_female.nif
		rig.capsules = {
			{ "Pelvis Core", "NPC Pelvis [Pelv]", "NPC Pelvis [Pelv]", 7.5f, 7.5f, { -4.6f, -4.4f, 0.8f }, { 4.6f, -4.4f, 0.8f }, ColliderGroup::Torso },
			{ "L Hip-Waist", "NPC Pelvis [Pelv]", "NPC Spine1 [Spn1]", 6.9f, 4.9f, { -4.4f, -3.5f, 2.8f }, { -1.8f, 4.2f, 0.0f }, ColliderGroup::Torso },
			{ "R Hip-Waist", "NPC Pelvis [Pelv]", "NPC Spine1 [Spn1]", 6.9f, 4.9f, { 4.4f, -3.5f, 2.8f }, { 1.8f, 4.2f, 0.0f }, ColliderGroup::Torso },
			{ "Abdomen", "NPC Spine [Spn0]", "NPC Spine1 [Spn1]", 5.6f, 5.3f, { 0.0f, 3.6f, 0.0f }, { 0.0f, 4.6f, 0.0f }, ColliderGroup::Torso },
			{ "L Ribcage", "NPC Spine1 [Spn1]", "NPC Spine2 [Spn2]", 4.9f, 6.2f, { -1.8f, 4.2f, 0.0f }, { -3.2f, 4.6f, 8.2f }, ColliderGroup::Torso },
			{ "R Ribcage", "NPC Spine1 [Spn1]", "NPC Spine2 [Spn2]", 4.9f, 6.2f, { 1.8f, 4.2f, 0.0f }, { 3.2f, 4.6f, 8.2f }, ColliderGroup::Torso },
			{ "L Chest", "NPC Spine2 [Spn2]", "", 4.7f, 4.7f, { -4.2f, 7.6f, 4.5f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Torso },
			{ "R Chest", "NPC Spine2 [Spn2]", "", 4.7f, 4.7f, { 4.2f, 7.6f, 4.5f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Torso },
			{ "Shoulders", "NPC L UpperArm [LUar]", "NPC R UpperArm [RUar]", 5.1f, 5.1f, { 2.4f, 2.2f, -1.2f }, { -2.4f, 2.2f, -1.2f }, ColliderGroup::Torso },
			{ "Neck Base", "NPC Spine2 [Spn2]", "NPC Neck [Neck]", 4.8f, 3.2f, { 0.0f, 3.4f, 11.5f }, { 0.0f, -0.4f, 0.5f }, ColliderGroup::Torso },
			{ "L Thigh", "NPC L Thigh [LThg]", "NPC L Calf [LClf]", 5.9f, 4.4f, { -0.6f, -1.8f, -1.5f }, { 0.0f, -1.5f, 0.0f }, ColliderGroup::Leg },
			{ "R Thigh", "NPC R Thigh [RThg]", "NPC R Calf [RClf]", 5.9f, 4.4f, { 0.6f, -1.8f, -1.5f }, { 0.0f, -1.5f, 0.0f }, ColliderGroup::Leg },
			{ "L Calf", "NPC L Calf [LClf]", "NPC L Foot [Lft ]", 4.2f, 2.9f, { 0.0f, -1.5f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Leg },
			{ "R Calf", "NPC R Calf [RClf]", "NPC R Foot [Rft ]", 4.2f, 2.9f, { 0.0f, -1.5f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Leg },
			{ "L Foot", "NPC L Foot [Lft ]", "NPC L Toe0 [LToe]", 3.0f, 2.6f, { 0.0f, -0.5f, -0.5f }, { 0.0f, 0.5f, -0.5f }, ColliderGroup::Leg },
			{ "R Foot", "NPC R Foot [Rft ]", "NPC R Toe0 [RToe]", 3.0f, 2.6f, { 0.0f, -0.5f, -0.5f }, { 0.0f, 0.5f, -0.5f }, ColliderGroup::Leg },
			{ "L Arm", "NPC L UpperArm [LUar]", "NPC L Forearm [LLar]", 3.8f, 3.0f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Arm },
			{ "R Arm", "NPC R UpperArm [RUar]", "NPC R Forearm [RLar]", 3.8f, 3.0f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Arm },
			{ "L Forearm", "NPC L Forearm [LLar]", "NPC L Hand [LHnd]", 2.9f, 2.1f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Arm },
			{ "R Forearm", "NPC R Forearm [RLar]", "NPC R Hand [RHnd]", 2.9f, 2.1f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Arm },
			{ "L Hand", "NPC L Hand [LHnd]", "NPC L Finger20 [LF20]", 2.2f, 2.0f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Arm },
			{ "R Hand", "NPC R Hand [RHnd]", "NPC R Finger20 [RF20]", 2.2f, 2.0f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Arm },
			{ "Head", "NPC Head [Head]", "", 7.2f, 7.2f, { 0.0f, 0.5f, 4.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Head },
			{ "Back Weapon", "WeaponBack", "", 4.2f, 3.0f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Gear, true, true },
			{ "Back Shield", "ShieldBack", "", 10.0f, 10.0f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Gear, true, true },
			{ "Quiver", "QUIVER", "", 4.5f, 3.8f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Gear, true, true },
			{ "Hip Sword", "WeaponSword", "", 3.2f, 2.4f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Gear, true, true },
			{ "Hip Dagger", "WeaponDagger", "", 2.6f, 2.0f, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, ColliderGroup::Gear, true, true },
		};
		return rig;
	}

	void ResolveBodyColliderRig(
		const RE::BSGeometry* a_geometry,
		const RE::NiSkinInstance* a_skinInstance,
		const ColliderRigDef* a_rigDef,
		ResolvedColliderRig& a_outResolved)
	{
		a_outResolved.capsules.clear();
		a_outResolved.pelvisBone.reset();
		a_outResolved.spineBone.reset();
		a_outResolved.spine1Bone.reset();
		a_outResolved.neckBone.reset();
		a_outResolved.leftUpperArmBone.reset();
		a_outResolved.rightUpperArmBone.reset();
		a_outResolved.leftThighBone.reset();
		a_outResolved.rightThighBone.reset();
		a_outResolved.leftCalfBone.reset();
		a_outResolved.rightCalfBone.reset();
		a_outResolved.leftFoot.reset();
		a_outResolved.rightFoot.reset();
		a_outResolved.valid = false;

		if (!a_skinInstance)
			return;

		static const ColliderRigDef kFallbackRig = BuildDefaultHumanoidColliderRig();
		const ColliderRigDef& rig = a_rigDef ? *a_rigDef : kFallbackRig;

		RE::NiNode* skeletonRoot = ResolveActorSkeletonRoot(a_geometry, a_skinInstance);

		a_outResolved.rigName = rig.name;
		a_outResolved.floorOffset = rig.floorOffset;
		std::copy_n(rig.groupScales, 5, a_outResolved.groupScales);
		a_outResolved.capsules.reserve(std::min(rig.capsules.size(), static_cast<size_t>(kMaxBodyCapsules)));

		for (const auto& spec : rig.capsules) {
			if (a_outResolved.capsules.size() >= kMaxBodyCapsules)
				break;

			auto* boneA = FindBone(a_skinInstance, skeletonRoot, spec.boneA);
			if (!boneA)
				continue;

			RE::NiAVObject* boneB = nullptr;
			if (!spec.boneB.empty()) {
				boneB = FindBone(a_skinInstance, skeletonRoot, spec.boneB);
				if (!boneB)
					continue;
			}

			ResolvedCapsuleBone entry{};
			entry.boneA.reset(boneA);
			entry.boneB.reset(boneB);
			entry.radiusA = spec.radiusA;
			entry.radiusB = spec.radiusB;
			entry.offsetA = spec.offsetA;
			entry.offsetB = spec.offsetB;
			entry.label = spec.label.empty() ? spec.boneA : spec.label;
			entry.group = spec.group;
			entry.frameA = ClassifyOffsetFrame(spec.boneA);
			entry.frameB = ClassifyOffsetFrame(spec.boneB);
			entry.requireAttached = spec.requireAttached;
			entry.autoFitAttachment = spec.autoFitAttachment;
			entry.enabled = spec.enabled;
			a_outResolved.capsules.push_back(std::move(entry));
		}

		// Keep body-core capsules (Torso, Leg) strictly first so GPU swept/side-aware collision can slice [0..bodyCoreCapsuleCount)
		std::stable_sort(a_outResolved.capsules.begin(), a_outResolved.capsules.end(), [](const ResolvedCapsuleBone& a, const ResolvedCapsuleBone& b) {
			return static_cast<uint8_t>(a.group) < static_cast<uint8_t>(b.group);
		});

		a_outResolved.pelvisBone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC Pelvis [Pelv]"));
		a_outResolved.spineBone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC Spine [Spn0]"));
		a_outResolved.spine1Bone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC Spine1 [Spn1]"));
		a_outResolved.neckBone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC Neck [Neck]"));
		a_outResolved.leftUpperArmBone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC L UpperArm [LUar]"));
		a_outResolved.rightUpperArmBone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC R UpperArm [RUar]"));
		a_outResolved.leftThighBone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC L Thigh [LThg]"));
		a_outResolved.rightThighBone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC R Thigh [RThg]"));
		a_outResolved.leftCalfBone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC L Calf [LClf]"));
		a_outResolved.rightCalfBone.reset(FindBone(a_skinInstance, skeletonRoot, "NPC R Calf [RClf]"));
		a_outResolved.leftFoot.reset(FindBone(a_skinInstance, skeletonRoot, "NPC L Foot [Lft ]"));
		a_outResolved.rightFoot.reset(FindBone(a_skinInstance, skeletonRoot, "NPC R Foot [Rft ]"));
		a_outResolved.valid = true;

		logger::info("[ClothSimulation] Resolved collider rig '{}' on '{}': {}/{} capsules (skelRoot='{}')",
			rig.name,
			(a_geometry && !a_geometry->name.empty()) ? a_geometry->name.c_str() : "",
			a_outResolved.capsules.size(), rig.capsules.size(),
			(skeletonRoot && !skeletonRoot->name.empty()) ? skeletonRoot->name.c_str() : "");
	}

	void EvaluateResolvedBodyColliderRig(
		const ResolvedColliderRig& a_resolved,
		const RE::NiTransform& a_invRootWorld,
		float a_radiusScale,
		ColliderRigState& a_outState,
		bool a_includeEquippedGear)
	{
		a_outState.capsuleCount = 0;
		a_outState.bodyCoreCapsuleCount = 0;
		a_outState.bodyCenterLocal = float4(0.0f, 0.0f, 0.0f, 0.0f);
		a_outState.floorLocalZ = -100.0f;

		if (!a_resolved.valid)
			return;

		const LocalBasis actorBasis{};
		const LocalBasis pelvisBasis = BuildPelvisBasis(a_resolved, a_invRootWorld);
		const LocalBasis torsoBasis = BuildTorsoBasis(a_resolved, a_invRootWorld);

		auto pickBasis = [&](OffsetFrame a_frame) -> const LocalBasis& {
			switch (a_frame) {
			case OffsetFrame::Pelvis:
				return pelvisBasis;
			case OffsetFrame::Torso:
				return torsoBasis;
			default:
				return actorBasis;
			}
		};

		const float scale = std::clamp(a_radiusScale, 0.5f, 1.8f);
		auto toLocal = [&](const RE::NiAVObject* a_bone, const float3& a_offset, OffsetFrame a_frame) -> RE::NiPoint3 {
			const RE::NiPoint3 base = a_invRootWorld * a_bone->world.translate;
			const LocalBasis& b = pickBasis(a_frame);
			return base + b.right * a_offset.x + b.front * a_offset.y + b.up * a_offset.z;
		};

		for (const auto& entry : a_resolved.capsules) {
			if (a_outState.capsuleCount >= kMaxBodyCapsules)
				break;
			if (!entry.enabled || !entry.boneA)
				continue;

			RE::NiPoint3 p0{};
			RE::NiPoint3 p1{};

			if (entry.requireAttached) {
				if (!a_includeEquippedGear)
					continue;
				RE::NiAVObject* visChild = FindVisibleAttachedChild(entry.boneA.get());
				if (!visChild)
					continue;

				if (entry.autoFitAttachment) {
					const RE::NiPoint3 pGrip = a_invRootWorld * entry.boneA->world.translate;
					const RE::NiPoint3 pMid = a_invRootWorld * visChild->worldBound.center;
					const RE::NiPoint3 delta = pMid - pGrip;
					const float dist = delta.Length();
					if (dist > 2.5f && dist < 80.0f) {
						p0 = pGrip + delta * 0.15f;
						p1 = pGrip + delta * 1.75f;
						const RE::NiPoint3 seg = p1 - p0;
						const float segLen = seg.Length();
						if (segLen > 65.0f)
							p1 = p0 + seg * (65.0f / segLen);
					} else {
						p0 = pMid;
						p1 = pMid;
					}
				} else {
					p0 = toLocal(entry.boneA.get(), entry.offsetA, entry.frameA);
					p1 = entry.boneB ? toLocal(entry.boneB.get(), entry.offsetB, entry.frameB) : p0;
				}
			} else {
				p0 = toLocal(entry.boneA.get(), entry.offsetA, entry.frameA);
				p1 = entry.boneB ? toLocal(entry.boneB.get(), entry.offsetB, entry.frameB) : p0;
			}

			const uint8_t grpIdx = static_cast<uint8_t>(entry.group);
			const float grpScale = (grpIdx < 5) ? std::clamp(a_resolved.groupScales[grpIdx], 0.25f, 2.5f) : 1.0f;
			const float r0 = std::max(entry.radiusA * scale * grpScale, 0.25f);
			const float r1 = std::max(entry.radiusB * scale * grpScale, 0.25f);

			const uint32_t outIdx = a_outState.capsuleCount++;
			a_outState.capsules[outIdx].P0Radius0 = float4(p0.x, p0.y, p0.z, r0);
			a_outState.capsules[outIdx].P1Radius1 = float4(p1.x, p1.y, p1.z, r1);
			a_outState.debugMeta[outIdx].label = entry.label;
			a_outState.debugMeta[outIdx].group = entry.group;
			if (entry.group == ColliderGroup::Torso)
				++a_outState.bodyCoreCapsuleCount;
		}

		if (a_resolved.pelvisBone) {
			const RE::NiPoint3 pelvisLocal = a_invRootWorld * a_resolved.pelvisBone->world.translate;
			a_outState.bodyCenterLocal = float4(pelvisLocal.x, pelvisLocal.y, pelvisLocal.z, 1.0f);
		}

		float minFootZ = FLT_MAX;
		if (a_resolved.leftFoot) {
			const RE::NiPoint3 fp = a_invRootWorld * a_resolved.leftFoot->world.translate;
			minFootZ = std::min(minFootZ, fp.z);
		}
		if (a_resolved.rightFoot) {
			const RE::NiPoint3 fp = a_invRootWorld * a_resolved.rightFoot->world.translate;
			minFootZ = std::min(minFootZ, fp.z);
		}
		if (minFootZ < FLT_MAX)
			a_outState.floorLocalZ = minFootZ - std::max(a_resolved.floorOffset, 0.0f);
		a_outState.selfCapsuleCount = a_outState.capsuleCount;
	}

	void EvaluateBodyColliderRig(
		const RE::BSGeometry* a_geometry,
		const RE::NiSkinInstance* a_skinInstance,
		const RE::NiTransform& a_invRootWorld,
		const ColliderRigDef* a_rigDef,
		float a_radiusScale,
		ColliderRigState& a_outState,
		bool a_includeEquippedGear)
	{
		ResolvedColliderRig resolved{};
		ResolveBodyColliderRig(a_geometry, a_skinInstance, a_rigDef, resolved);
		EvaluateResolvedBodyColliderRig(resolved, a_invRootWorld, a_radiusScale, a_outState, a_includeEquippedGear);
	}
}
