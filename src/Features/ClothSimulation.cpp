#include "ClothSimulation.h"

#include "ClothSimulation/ClothMeshConfig.h"
#include "ClothSimulation/ClothSimulationPasses.h"
#include "ClothSimulation/ClothWorldInteraction.h"
#include "Globals.h"
#include "I18n/I18n.h"
#include "Menu.h"
#include "Profiler.h"
#include "State.h"
#include "Utils/Game.h"
#include "Utils/Serialize.h"
#include "Wind.h"

#include "RE/P/PlayerCamera.h"

#include <DirectXPackedVector.h>
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <unordered_set>
#include <vector>

#define I18N_KEY_PREFIX "feature.cloth_simulation."

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	ClothSimulation::Settings,
	Enabled,
	MaxDistance,
	MaxSimulatedInstances,
	Substeps,
	GravityScale,
	WindScale,
	AutoHarvestClothBones,
	ImportSmpCloths,
	DisableSmpOnTakeover,
	OverrideMaterialPresets,
	Damping,
	StretchCompliance,
	BendCompliance,
	InertiaScale,
	DragCoeff,
	LiftCoeff,
	AnimDrive,
	ColliderRigPreset,
	ColliderRadiusScale,
	CollisionMargin,
	SeamCollisionFade,
	CullCollidersPerCloth,
	CollideWithEquippedGear,
	CollideWithNearbyActors,
	CollideWithEnvironment,
	EnableWaterInteraction,
	EnableGameplayForces,
	EnableWetnessPhysics,
	EnableProxyMesh,
	ProxyTargetParticles,
	MergeSplitEquipmentParts,
	SubsteppedInertia,
	AntiTunnelingCollision,
	OppositeSideTrapUnwind,
	EnableSelfCollision,
	SelfCollisionPlayerOnly,
	SelfCollisionOverrideMode,
	SelfCollisionThickness,
	SelfCollisionFriction,
	SelfCollisionStiffness,
	BackstopStrength,
	Friction)

namespace
{
	constexpr uint32_t kFusedMaxParticles = 1024;
	constexpr float kInstanceEvictSeconds = 2.5f;
	constexpr float kTeleportResetDistSq = 256.0f * 256.0f;
	constexpr float kBoundRadiusPadding = 72.0f;
	constexpr float kSkyrimGravityUnits = 686.7f;
	constexpr float kMaxInertiaStepUnits = 12.0f;
	constexpr float kMaxClothSpeedUnits = 900.0f;

	void PackNiTransform3x4(const RE::NiTransform& a_xform, float4 a_outRows[3])
	{
		const float s = a_xform.scale;
		const auto& r = a_xform.rotate.entry;
		const auto& t = a_xform.translate;
		a_outRows[0] = float4(s * r[0][0], s * r[0][1], s * r[0][2], t.x);
		a_outRows[1] = float4(s * r[1][0], s * r[1][1], s * r[1][2], t.y);
		a_outRows[2] = float4(s * r[2][0], s * r[2][1], s * r[2][2], t.z);
	}

	RE::NiPoint3 RotateVec(const RE::NiMatrix3& a_mat, const RE::NiPoint3& a_v)
	{
		const auto& m = a_mat.entry;
		return {
			m[0][0] * a_v.x + m[0][1] * a_v.y + m[0][2] * a_v.z,
			m[1][0] * a_v.x + m[1][1] * a_v.y + m[1][2] * a_v.z,
			m[2][0] * a_v.x + m[2][1] * a_v.y + m[2][2] * a_v.z
		};
	}

	const void* ResolveVertexBufferKey(RE::BSGeometry* a_geometry, uint32_t& a_outVertCount, uint64_t& a_outVertHash)
	{
		a_outVertCount = 0;
		a_outVertHash = 0;
		if (!a_geometry)
			return nullptr;
		RE::BSGraphics::TriShape* tri = nullptr;
		if (auto* skin = a_geometry->GetGeometryRuntimeData().skinInstance.get();
			skin && skin->skinPartition && skin->skinPartition->numPartitions > 0 && skin->skinPartition->partitions.data()) {
			if (auto* buffData = skin->skinPartition->partitions[0].buffData; buffData && buffData->vertexBuffer)
				tri = buffData;
		}
		if (!tri) {
			if (auto* rendererData = a_geometry->GetGeometryRuntimeData().rendererData; rendererData && rendererData->vertexBuffer)
				tri = rendererData;
		}
		if (!tri)
			return nullptr;
		if (auto* ts = a_geometry->AsTriShape())
			a_outVertCount = ts->GetTrishapeRuntimeData().vertexCount;
		if (tri->rawVertexData)
			std::memcpy(&a_outVertHash, tri->rawVertexData, sizeof(uint64_t));
		return tri->vertexBuffer;
	}
}

ClothSimulation::ActiveInstance::~ActiveInstance()
{
	if (arenaOffset != UINT32_MAX && topology) {
		ClothSimulationPasses::Get().FreeOutputSlice(arenaOffset, topology->renderVertexCount);
	}
}

struct ClothSimulation::Hooks
{
	struct Explosion_Initialize
	{
		static void thunk(RE::Explosion* a_this)
		{
			func(a_this);
			if (!a_this || !globals::features::clothSimulation.settings.EnableGameplayForces)
				return;
			const auto& rt = a_this->GetExplosionRuntimeData();
			auto* base = a_this->GetBaseObject() ? a_this->GetBaseObject()->As<RE::BGSExplosion>() : nullptr;
			const float rawRadius = std::max(rt.radius, base ? base->data.radius : 180.0f);
			const float radius = std::clamp(rawRadius, 80.0f, 900.0f);
			const float rawForce = base ? base->data.force : 0.0f;
			const float strength = std::clamp(std::max(rawForce * 16.0f, radius * 5.0f), 650.0f, 3800.0f);
			ClothSim::RecordExplosionImpulse(a_this->GetPosition(), radius, strength);
		}
		static inline REL::Relocation<decltype(thunk)> func;
	};

	static void Install()
	{
		// Game-logic hook only; rendering hooks are replaced by DCLF integration + ORG compute passes.
		stl::write_vfunc<0xA2, Explosion_Initialize>(RE::VTABLE_Explosion[0]);
		logger::info("[ClothSimulation] Installed Explosion::Initialize gameplay force hook");
	}
};

void ClothSimulation::DrawSettings()
{
	ImGui::Checkbox(T(TKEY("enabled"), "Enable Cloth Simulation"), &settings.Enabled);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("enabled_tooltip"), "Enables GPU-driven XPBD cloth simulation on compatible equipped meshes."));
	}

	if (ImGui::Checkbox(T(TKEY("auto_harvest"), "Auto-Harvest Unconfigured Cloth Bones"), &settings.AutoHarvestClothBones)) {
		RequestRecook(false, false, true);
	}
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("auto_harvest_tooltip"), "Automatically simulate unconfigured outfits with skirt/cape/cloak bones in addition to Data/ClothSimulation/Equipment rules."));
	}

	if (ImGui::Checkbox(T(TKEY("import_smp"), "Runtime Import HDT-SMP Cloths"), &settings.ImportSmpCloths)) {
		smpHandoff.SetTakeoverEnabled(settings.ImportSmpCloths && settings.DisableSmpOnTakeover);
		if (!settings.ImportSmpCloths)
			pendingRestoreSmp.store(true, std::memory_order_release);
		RequestRecook(true, false, true);
	}
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("import_smp_tooltip"), "Automatically reads HDT-SMP XML physics definitions on equipped outfits, caches extracted JSON profiles to Data/ClothSimulation/Cache/SMP/, and runs them on the GPU XPBD solver."));
	}

	if (ImGui::Checkbox(T(TKEY("disable_smp_cpu"), "Disable FSMP CPU Physics on Takeover"), &settings.DisableSmpOnTakeover)) {
		smpHandoff.SetTakeoverEnabled(settings.ImportSmpCloths && settings.DisableSmpOnTakeover);
		if (!settings.DisableSmpOnTakeover)
			pendingRestoreSmp.store(true, std::memory_order_release);
		RequestRecook(false, false, true);
	}
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("disable_smp_cpu_tooltip"), "Automatically pauses hdtSMP64.dll CPU simulation for cloth meshes taken over by CS Cloth Simulation."));
	}

	ImGui::SeparatorText(T(TKEY("performance_section"), "Performance & Multi-NPC Scaling"));
	ImGui::SliderFloat(T(TKEY("max_distance"), "Max Simulation Distance"), &settings.MaxDistance, 256.0f, 4096.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
	int maxInstances = static_cast<int>(settings.MaxSimulatedInstances);
	if (ImGui::SliderInt(T(TKEY("max_instances"), "Max Simulated Cloths"), &maxInstances, 1, 32)) {
		settings.MaxSimulatedInstances = static_cast<uint32_t>(std::clamp(maxInstances, 1, 32));
	}
	int substeps = static_cast<int>(settings.Substeps);
	if (ImGui::SliderInt(T(TKEY("substeps"), "Solver Substeps"), &substeps, 1, 12)) {
		settings.Substeps = static_cast<uint32_t>(std::clamp(substeps, 1, 12));
	}
	if (ImGui::Checkbox(T(TKEY("enable_proxy_mesh"), "Auto Proxy Mesh (High-Poly Optimization)"), &settings.EnableProxyMesh)) {
		RequestRecook(true, true, true);
	}
	if (settings.EnableProxyMesh) {
		int targetProxy = static_cast<int>(settings.ProxyTargetParticles);
		ImGui::SliderInt(T(TKEY("proxy_target_particles"), "Proxy Target Particles"), &targetProxy, 256, 960);
		settings.ProxyTargetParticles = static_cast<uint32_t>(std::clamp(targetProxy, 256, 960));
		if (ImGui::IsItemDeactivatedAfterEdit()) {
			RequestRecook(true, true, true);
		}
	}
	if (ImGui::Checkbox(T(TKEY("merge_split_parts"), "Merge Split Equipment Parts"), &settings.MergeSplitEquipmentParts)) {
		RequestRecook(true, true, true);
	}

	ImGui::SeparatorText(T(TKEY("forces_section"), "Forces & Wind"));
	ImGui::SliderFloat(T(TKEY("gravity_scale"), "Gravity Scale"), &settings.GravityScale, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderFloat(T(TKEY("wind_scale"), "Wind Scale"), &settings.WindScale, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);

	ImGui::SeparatorText(T(TKEY("collision_section"), "Body Collision"));
	const auto& rigNames = configRegistry.GetColliderRigNames();
	if (!rigNames.empty()) {
		const char* preview = settings.ColliderRigPreset.empty() ? rigNames.front().c_str() : settings.ColliderRigPreset.c_str();
		if (ImGui::BeginCombo(T(TKEY("collider_preset"), "Body Collider Preset"), preview)) {
			for (const auto& name : rigNames) {
				const bool selected = (name == settings.ColliderRigPreset);
				if (ImGui::Selectable(name.c_str(), selected)) {
					settings.ColliderRigPreset = name;
					for (auto& instPtr : uniqueInstances) {
						instPtr->config.colliderRigName = name;
						instPtr->resolvedColliders.valid = false;
					}
					actorColliderRigs.clear();
				}
				if (selected)
					ImGui::SetItemDefaultFocus();
			}
			ImGui::EndCombo();
		}
	}
	ImGui::SliderFloat(T(TKEY("collider_radius_scale"), "Body Collider Scale"), &settings.ColliderRadiusScale, 0.6f, 1.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderFloat(T(TKEY("collision_margin"), "Collision Margin"), &settings.CollisionMargin, 0.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderFloat(T(TKEY("seam_collision_fade"), "Seam Margin Fade Distance"), &settings.SeamCollisionFade, 0.0f, 20.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::Checkbox(T(TKEY("cull_colliders_per_cloth"), "Cull Colliders Per-Cloth"), &settings.CullCollidersPerCloth);
	ImGui::Checkbox(T(TKEY("collide_equipped_gear"), "Collide With Equipped Gear"), &settings.CollideWithEquippedGear);

	if (ImGui::TreeNode(T(TKEY("collider_editor_node"), "Fine-Tune Body Colliders (Per-Bone)"))) {
		ImGui::Checkbox(T(TKEY("collider_editor_show"), "Show Body Colliders"), &debugShowColliders);
		ImGui::SameLine();
		ImGui::Checkbox(T(TKEY("collider_editor_labels"), "Show Labels"), &debugShowColliderLabels);
		if (auto* rig = configRegistry.GetMutableColliderRig(settings.ColliderRigPreset)) {
			const auto* baseRig = configRegistry.GetBaseColliderRig(settings.ColliderRigPreset);
			bool rigDirty = false;
			static constexpr const char* kGroupNames[5] = { "Torso Scale", "Leg / Foot Scale", "Arm / Hand Scale", "Head Scale", "Gear Scale" };
			ImGui::TextDisabled("%s: %s (%zu capsules)", T(TKEY("collider_editor_preset"), "Editing preset"), rig->name.c_str(), rig->capsules.size());
			for (int g = 0; g < 5; ++g) {
				if (ImGui::SliderFloat(kGroupNames[g], &rig->groupScales[g], 0.50f, 1.60f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
					rigDirty = true;
			}
			ImGui::Spacing();
			static constexpr const char* kGroupTags[5] = { "Torso", "Leg", "Arm", "Head", "Gear" };
			for (size_t ci = 0; ci < rig->capsules.size(); ++ci) {
				auto& cap = rig->capsules[ci];
				const std::string capKey = cap.label.empty() ? cap.boneA : cap.label;
				ImGui::PushID(static_cast<int>(ci));
				if (ImGui::Checkbox("##en", &cap.enabled))
					rigDirty = true;
				ImGui::SameLine();
				const uint8_t grpIdx = static_cast<uint8_t>(cap.group);
				const char* grpTag = grpIdx < 5 ? kGroupTags[grpIdx] : "?";
				char nodeLabel[128];
				std::snprintf(nodeLabel, sizeof(nodeLabel), "%s  [%s]  (%.1f / %.1f)", capKey.c_str(), grpTag, cap.radiusA, cap.radiusB);
				if (ImGui::TreeNode("##cap", "%s", nodeLabel)) {
					const bool isSphere = cap.boneB.empty();
					if (ImGui::DragFloat("Radius A", &cap.radiusA, 0.05f, 0.5f, 30.0f, "%.2f")) {
						if (isSphere)
							cap.radiusB = cap.radiusA;
						rigDirty = true;
					}
					if (!isSphere && ImGui::DragFloat("Radius B", &cap.radiusB, 0.05f, 0.5f, 30.0f, "%.2f"))
						rigDirty = true;
					if (ImGui::DragFloat3("Offset A", &cap.offsetA.x, 0.05f, -30.0f, 30.0f, "%.2f"))
						rigDirty = true;
					if (!isSphere && ImGui::DragFloat3("Offset B", &cap.offsetB.x, 0.05f, -30.0f, 30.0f, "%.2f"))
						rigDirty = true;
					if (baseRig && ImGui::SmallButton("Reset Capsule")) {
						for (const auto& bc : baseRig->capsules) {
							const std::string bcKey = bc.label.empty() ? bc.boneA : bc.label;
							if (bcKey == capKey) {
								cap.enabled = bc.enabled;
								cap.radiusA = bc.radiusA;
								cap.radiusB = bc.radiusB;
								cap.offsetA = bc.offsetA;
								cap.offsetB = bc.offsetB;
								rigDirty = true;
								break;
							}
						}
					}
					ImGui::TreePop();
				}
				ImGui::PopID();
			}
			ImGui::Spacing();
			if (ImGui::Button(T(TKEY("collider_editor_save"), "Save Collider Overrides")))
				configRegistry.SaveColliderOverrides();
			ImGui::SameLine();
			if (ImGui::Button(T(TKEY("collider_editor_reset_all"), "Reset All to Default"))) {
				configRegistry.ResetColliderRigOverrides(settings.ColliderRigPreset);
				rigDirty = true;
			}
			if (rigDirty)
				SyncLiveColliderRigParams(rig->name);
		}
		ImGui::TreePop();
	}

	ImGui::Checkbox(T(TKEY("substepped_inertia"), "Substepped Inertia"), &settings.SubsteppedInertia);
	ImGui::Checkbox(T(TKEY("anti_tunneling_collision"), "Torso Anti-Tunneling (Experimental)"), &settings.AntiTunnelingCollision);
	ImGui::Checkbox(T(TKEY("opposite_side_trap_unwind"), "Opposite-Side Trap Unwind (Experimental)"), &settings.OppositeSideTrapUnwind);
	ImGui::Checkbox(T(TKEY("enable_self_collision"), "Enable Self-Collision"), &settings.EnableSelfCollision);
	if (settings.EnableSelfCollision) {
		ImGui::SameLine();
		ImGui::Checkbox(T(TKEY("self_collision_player_only"), "Player Only"), &settings.SelfCollisionPlayerOnly);
	}

	ImGui::SeparatorText(T(TKEY("world_interaction_section"), "World & Actor Interaction"));
	ImGui::Checkbox(T(TKEY("collide_nearby_actors"), "Collide With Nearby Actors & Mounts"), &settings.CollideWithNearbyActors);
	ImGui::Checkbox(T(TKEY("collide_environment"), "Collide With Environment (Havok)"), &settings.CollideWithEnvironment);
	ImGui::Checkbox(T(TKEY("enable_water_interaction"), "Enable Water Buoyancy & Drag"), &settings.EnableWaterInteraction);
	ImGui::Checkbox(T(TKEY("enable_gameplay_forces"), "React to Explosions & Shouts"), &settings.EnableGameplayForces);
	ImGui::Checkbox(T(TKEY("enable_wetness_physics"), "Wetness Physics (Rain & Water Weight)"), &settings.EnableWetnessPhysics);

	ImGui::SeparatorText(T(TKEY("solver_section"), "Material Override"));
	ImGui::Checkbox(T(TKEY("override_materials"), "Override Equipment Material Presets"), &settings.OverrideMaterialPresets);
	if (settings.OverrideMaterialPresets) {
		ImGui::SliderFloat(T(TKEY("stretch_compliance"), "Stretch Compliance"), &settings.StretchCompliance, 0.0f, 0.001f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat(T(TKEY("bend_compliance"), "Bend Compliance"), &settings.BendCompliance, 0.0f, 0.002f, "%.6f", ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic);
		ImGui::SliderFloat(T(TKEY("damping"), "Damping"), &settings.Damping, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat(T(TKEY("inertia_scale"), "Movement Inertia"), &settings.InertiaScale, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat(T(TKEY("anim_drive"), "Animation Drive"), &settings.AnimDrive, 0.0f, 30.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat(T(TKEY("drag_coeff"), "Air Drag"), &settings.DragCoeff, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat(T(TKEY("lift_coeff"), "Air Lift"), &settings.LiftCoeff, 0.0f, 6.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat(T(TKEY("backstop_strength"), "Backstop Strength"), &settings.BackstopStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat(T(TKEY("friction"), "Contact Friction"), &settings.Friction, 0.0f, 0.9f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		if (settings.EnableSelfCollision) {
			const char* scLabels[3] = { "Off", "Point-Point (Fast)", "Point-Triangle (Accurate)" };
			ImGui::Combo(T(TKEY("self_collision_override_mode"), "Self-Collision Mode"), &settings.SelfCollisionOverrideMode, scLabels, 3);
			if (settings.SelfCollisionOverrideMode != 0) {
				ImGui::SliderFloat(T(TKEY("self_collision_thickness"), "Self-Collision Thickness"), &settings.SelfCollisionThickness, 0.20f, 2.50f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				ImGui::SliderFloat(T(TKEY("self_collision_friction"), "Self-Collision Friction"), &settings.SelfCollisionFriction, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				ImGui::SliderFloat(T(TKEY("self_collision_stiffness"), "Self-Collision Stiffness"), &settings.SelfCollisionStiffness, 0.10f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			}
		}
	}

	ImGui::SeparatorText(T(TKEY("per_mesh_section"), "Per-Mesh Configuration"));
	ClothSim::MeshConfig::DrawUI();
}

void ClothSimulation::LoadSettings(json& o_json)
{
	settings = o_json;
	const Settings defaults{};
	settings.MaxDistance = Util::ClampFinite(settings.MaxDistance, defaults.MaxDistance, 256.0f, 4096.0f);
	settings.MaxSimulatedInstances = std::clamp(settings.MaxSimulatedInstances, 1u, 32u);
	settings.Substeps = std::clamp(settings.Substeps, 1u, 12u);
	settings.ProxyTargetParticles = std::clamp(settings.ProxyTargetParticles, 256u, 960u);
	settings.GravityScale = Util::ClampFinite(settings.GravityScale, defaults.GravityScale, 0.0f, 3.0f);
	settings.WindScale = Util::ClampFinite(settings.WindScale, defaults.WindScale, 0.0f, 3.0f);
	settings.Damping = Util::ClampFinite(settings.Damping, defaults.Damping, 0.0f, 8.0f);
	settings.StretchCompliance = Util::ClampFinite(settings.StretchCompliance, defaults.StretchCompliance, 0.0f, 0.001f);
	settings.BendCompliance = Util::ClampFinite(settings.BendCompliance, defaults.BendCompliance, 0.0f, 0.05f);
	if (settings.BendCompliance > 0.002f)
		settings.BendCompliance = std::clamp(settings.BendCompliance * 0.003f, 0.000002f, 0.002f);
	settings.InertiaScale = Util::ClampFinite(settings.InertiaScale, defaults.InertiaScale, 0.0f, 1.0f);
	settings.DragCoeff = Util::ClampFinite(settings.DragCoeff, defaults.DragCoeff, 0.0f, 8.0f);
	settings.LiftCoeff = Util::ClampFinite(settings.LiftCoeff, defaults.LiftCoeff, 0.0f, 6.0f);
	settings.AnimDrive = Util::ClampFinite(settings.AnimDrive, defaults.AnimDrive, 0.0f, 30.0f);
	if (settings.ColliderRigPreset.empty())
		settings.ColliderRigPreset = defaults.ColliderRigPreset;
	settings.ColliderRadiusScale = Util::ClampFinite(settings.ColliderRadiusScale, defaults.ColliderRadiusScale, 0.6f, 1.5f);
	settings.CollisionMargin = Util::ClampFinite(settings.CollisionMargin, defaults.CollisionMargin, 0.0f, 5.0f);
	settings.SeamCollisionFade = Util::ClampFinite(settings.SeamCollisionFade, defaults.SeamCollisionFade, 0.0f, 20.0f);
	settings.BackstopStrength = Util::ClampFinite(settings.BackstopStrength, defaults.BackstopStrength, 0.0f, 1.0f);
	settings.Friction = Util::ClampFinite(settings.Friction, defaults.Friction, 0.0f, 0.9f);
	settings.SelfCollisionOverrideMode = std::clamp(settings.SelfCollisionOverrideMode, 0, 2);
	settings.SelfCollisionThickness = Util::ClampFinite(settings.SelfCollisionThickness, defaults.SelfCollisionThickness, 0.1f, 3.0f);
	settings.SelfCollisionFriction = Util::ClampFinite(settings.SelfCollisionFriction, defaults.SelfCollisionFriction, 0.0f, 1.0f);
	settings.SelfCollisionStiffness = Util::ClampFinite(settings.SelfCollisionStiffness, defaults.SelfCollisionStiffness, 0.05f, 1.0f);
}

void ClothSimulation::SaveSettings(json& o_json)
{
	o_json = settings;
}

void ClothSimulation::RestoreDefaultSettings()
{
	settings = {};
}

void ClothSimulation::PostPostLoad()
{
	configRegistry.SetSmpImporter(&smpImporter);
	smpHandoff.SetImporter(&smpImporter);
	smpHandoff.SetTakeoverEnabled(settings.ImportSmpCloths && settings.DisableSmpOnTakeover);
	configRegistry.Reload();
	ClothSim::MeshConfig::Load();
	Hooks::Install();
}

void ClothSimulation::OnFsmpMessage(SKSE::MessagingInterface::Message* a_msg)
{
	smpHandoff.SetImporter(&smpImporter);
	smpHandoff.SetTakeoverEnabled(settings.ImportSmpCloths && settings.DisableSmpOnTakeover);
	smpHandoff.OnFsmpMessage(a_msg);
}

void ClothSimulation::SetupResources()
{
	ClothSimulationPasses::Get().Setup();
}

void ClothSimulation::Reset()
{
	ClothSim::MeshConfig::OnFrame();
	if (globals::state && globals::state->frameCount % 600 == 0)
		pendingClearRejected.store(true, std::memory_order_release);
}

void ClothSimulation::GameReset()
{
	smpHandoff.ResetTrackedState();
	ClothSim::ResetWorldInteractionState();
	ClothSim::MeshConfig::ClearCaches();
	ClearInstances();
	topologyCache.clear();
	rejectedGeometries.clear();
}

void ClothSimulation::ReloadConfigsAndRecook()
{
	configRegistry.Reload();
	actorColliderRigs.clear();
	ClearInstances();
	topologyCache.clear();
	rejectedGeometries.clear();
}

void ClothSimulation::SyncLiveColliderRigParams(std::string_view a_rigName)
{
	const auto* rigDef = configRegistry.GetColliderRig(a_rigName);
	if (!rigDef)
		return;

	auto applyToResolved = [&](ClothSim::ResolvedColliderRig& a_resolved) {
		if (!a_resolved.valid || a_resolved.rigName != rigDef->name)
			return;
		a_resolved.floorOffset = rigDef->floorOffset;
		std::copy_n(rigDef->groupScales, 5, a_resolved.groupScales);
		for (auto& entry : a_resolved.capsules) {
			for (const auto& spec : rigDef->capsules) {
				const std::string specKey = spec.label.empty() ? spec.boneA : spec.label;
				if (entry.label == specKey) {
					entry.enabled = spec.enabled;
					entry.radiusA = spec.radiusA;
					entry.radiusB = spec.radiusB;
					entry.offsetA = spec.offsetA;
					entry.offsetB = spec.offsetB;
					break;
				}
			}
		}
	};

	for (auto& [root, resolved] : actorColliderRigs)
		applyToResolved(resolved);
	for (auto& instPtr : uniqueInstances) {
		if (instPtr)
			applyToResolved(instPtr->resolvedColliders);
	}
}

void ClothSimulation::RequestRecook(bool a_clearInstances, bool a_clearTopologyCache, bool a_clearRejected)
{
	if (a_clearInstances)
		pendingClearInstances.store(true, std::memory_order_release);
	if (a_clearTopologyCache)
		pendingClearTopologyCache.store(true, std::memory_order_release);
	if (a_clearRejected)
		pendingClearRejected.store(true, std::memory_order_release);
}

void ClothSimulation::ClearInstances()
{
	if (!uniqueInstances.empty()) {
		logger::info("[ClothSimulation] Clearing {} active cloth instance(s) (proxy={}, merge={})",
			uniqueInstances.size(), settings.EnableProxyMesh, settings.MergeSplitEquipmentParts);
	}
	activeInstances.clear();
	slotToGeometry.clear();
	uniqueInstances.clear();
	actorColliderRigs.clear();
	needsFullRescan = true;
	pendingClearAllSlices = true;
	++instanceSetGen;
	lastSimulatedCount = 0;
	lastCapsuleCount = 0;
	lastDispatchCount = 0;
	lastTotalActiveParticles = 0;
	lastTotalConstraints = 0;
	lastTotalFinalizeVerts = 0;
	{
		std::scoped_lock lock(debugSnapshotMutex);
		debugSnapshot.reset();
	}
}

void ClothSimulation::RegisterOrTouchGeometry(RE::BSGeometry* a_geom, uint32_t a_slot)
{
	if (!a_geom || !a_geom->GetGeometryRuntimeData().skinInstance)
		return;

	const float now = simTime;
	if (auto it = activeInstances.find(a_geom); it != activeInstances.end()) {
		it->second.inst->lastSeenTime = now;
		auto& mem = it->second.inst->members[it->second.memberIdx];
		if (mem.dclfSlot != a_slot) {
			mem.dclfSlot = a_slot;
			slotToGeometry[a_slot] = a_geom;
		}
		return;
	}

	if (rejectedGeometries.contains(a_geom))
		return;

	// Skip the player's 1st-person skeleton subtree so 1st-person armor meshes are never
	// simulated or used to resolve 3rd-person body collider rigs.
	if (auto* player = RE::PlayerCharacter::GetSingleton()) {  // engine-read: game thread ShadingFieldCapture
		const RE::NiAVObject* firstPerson = player->Get3D(true);
		const RE::NiAVObject* thirdPerson = player->Get3D(false);
		if (firstPerson && firstPerson != thirdPerson) {
			for (const RE::NiAVObject* cur = a_geom; cur; cur = cur->parent) {
				if (cur == firstPerson) {
					rejectedGeometries.insert(a_geom);
					return;
				}
			}
		}
	}

	const auto meshOv = ClothSim::MeshConfig::Lookup(a_geom);
	if (meshOv.kind == ClothSim::MeshConfig::LookupKind::Disabled) {
		rejectedGeometries.insert(a_geom);
		return;
	}

	// Build a minimal synthetic BSRenderPass on the stack solely to reuse ConfigRegistry::ResolveForRenderPass
	RE::BSRenderPass fakePass{};
	fakePass.geometry = a_geom;
	fakePass.shaderProperty = static_cast<RE::BSShaderProperty*>(a_geom->GetGeometryRuntimeData().shaderProperty.get());

	ClothSim::ResolvedClothConfig resolvedCfg{};
	const bool resolvedAuto = configRegistry.ResolveForRenderPass(
		&fakePass,
		settings.ImportSmpCloths,
		settings.AutoHarvestClothBones,
		settings.ColliderRigPreset,
		settings.EnableProxyMesh,
		settings.ProxyTargetParticles,
		resolvedCfg);
	if (!resolvedAuto && !meshOv.pinSetup.enabled) {
		if (ClothSim::MeshConfig::ShouldCaptureNonPhysics())
			ClothSim::MeshConfig::RecordNonPhysicsMesh(a_geom);
		rejectedGeometries.insert(a_geom);
		return;
	}

	if (!resolvedAuto && meshOv.pinSetup.enabled) {
		resolvedCfg.ruleName = std::string("Custom Pin (") + (a_geom->name.empty() ? "mesh" : a_geom->name.c_str()) + ")";
		if (meshOv.kind == ClothSim::MeshConfig::LookupKind::Params)
			resolvedCfg.material = meshOv.params;
		else if (const auto* m = configRegistry.GetMaterial("wool_cape"))
			resolvedCfg.material = *m;
		resolvedCfg.colliderRigName = settings.ColliderRigPreset;
		resolvedCfg.enableProxyMesh = settings.EnableProxyMesh;
		resolvedCfg.proxyTargetParticles = settings.ProxyTargetParticles;
	}

	if (meshOv.pinSetup.enabled) {
		resolvedCfg.pinMode = meshOv.pinSetup.pinMode;
		resolvedCfg.pinBones = meshOv.pinSetup.pinBones;
		resolvedCfg.pinBoneThreshold = meshOv.pinSetup.pinBoneThreshold;
		resolvedCfg.requireClothBones = meshOv.pinSetup.requireClothBones;
		resolvedCfg.smpDynamicBones.clear();
		resolvedCfg.smpXmlPath.clear();
		resolvedCfg.smpHasBodyPhysicsBones = false;
	}

	if (meshOv.kind == ClothSim::MeshConfig::LookupKind::Params) {
		resolvedCfg.layerCouplingMode = meshOv.params.layerCouplingMode;
		resolvedCfg.doubleShellCoupling = meshOv.params.doubleShellCoupling;
	}
	resolvedCfg.cookConfigHash = ClothSim::ComputeCookConfigHash(resolvedCfg, resolvedCfg.maskPath);

	// Discover spatially overlapping sibling cloth parts sharing the same parent NiNode & config
	std::vector<RE::BSGeometry*> groupGeoms;
	groupGeoms.push_back(a_geom);
	if (settings.MergeSplitEquipmentParts && a_geom->parent && !meshOv.pinSetup.enabled && meshOv.allowSiblingMerge) {
		auto* leaderSkin = a_geom->GetGeometryRuntimeData().skinInstance.get();
		const RE::NiAVObject* leaderRoot = leaderSkin ? leaderSkin->rootParent : nullptr;
		const std::string leaderNif = ClothSim::MeshConfig::Describe(a_geom).nifPath;
		const bool canMergeNonSmp = !leaderNif.empty() && leaderNif != "?" && leaderNif != "(actor)" && leaderNif != "(head)";

		struct CandBounds
		{
			RE::BSGeometry* geom = nullptr;
			float minX = 0.0f, minY = 0.0f, minZ = 0.0f;
			float maxX = 0.0f, maxY = 0.0f, maxZ = 0.0f;
		};
		auto computeGeomBounds = [](RE::BSGeometry* g) -> CandBounds {
			CandBounds b{ g };
			bool hasRaw = false;
			if (auto* sk = g->GetGeometryRuntimeData().skinInstance.get();
				sk && sk->skinPartition && sk->skinPartition->numPartitions > 0 && sk->skinPartition->partitions.data()) {
				if (auto* bd = sk->skinPartition->partitions[0].buffData; bd && bd->rawVertexData && bd->vertexBuffer) {
					auto vd = bd->vertexDesc;
					const uint64_t rawDesc = std::bit_cast<uint64_t>(vd);
					uint32_t st = static_cast<uint32_t>((rawDesc & 0xFu) * sizeof(uint32_t));
					if (st == 0)
						st = vd.GetSize();
					D3D11_BUFFER_DESC vbd{};
					reinterpret_cast<ID3D11Buffer*>(bd->vertexBuffer)->GetDesc(&vbd);
					const uint32_t vc = st >= 16 ? (vbd.ByteWidth / st) : 0;
					const bool halfPos = (vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0) == 8);
					if (vc > 0) {
						b.minX = b.minY = b.minZ = FLT_MAX;
						b.maxX = b.maxY = b.maxZ = -FLT_MAX;
						const uint32_t step = std::max(1u, vc / 256u);
						for (uint32_t vi = 0; vi < vc; vi += step) {
							const uint8_t* ptr = bd->rawVertexData + static_cast<size_t>(vi) * st;
							float px, py, pz;
							if (halfPos) {
								const auto* h = reinterpret_cast<const uint16_t*>(ptr);
								px = DirectX::PackedVector::XMConvertHalfToFloat(h[0]);
								py = DirectX::PackedVector::XMConvertHalfToFloat(h[1]);
								pz = DirectX::PackedVector::XMConvertHalfToFloat(h[2]);
							} else {
								const auto* f = reinterpret_cast<const float*>(ptr);
								px = f[0];
								py = f[1];
								pz = f[2];
							}
							b.minX = std::min(b.minX, px);
							b.maxX = std::max(b.maxX, px);
							b.minY = std::min(b.minY, py);
							b.maxY = std::max(b.maxY, py);
							b.minZ = std::min(b.minZ, pz);
							b.maxZ = std::max(b.maxZ, pz);
						}
						hasRaw = true;
					}
				}
			}
			if (!hasRaw) {
				const auto& wb = g->worldBound;
				const float r = std::max(wb.radius, 1.0f);
				b.minX = wb.center.x - r;
				b.maxX = wb.center.x + r;
				b.minY = wb.center.y - r;
				b.maxY = wb.center.y + r;
				b.minZ = wb.center.z - r;
				b.maxZ = wb.center.z + r;
			}
			return b;
		};

		std::vector<CandBounds> cands;
		cands.push_back(computeGeomBounds(a_geom));

		for (auto& child : a_geom->parent->GetChildren()) {
			auto* sib = child ? child->AsGeometry() : nullptr;
			if (!sib || sib == a_geom)
				continue;
			if (activeInstances.contains(sib) || rejectedGeometries.contains(sib))
				continue;
			auto* sibSkin = sib->GetGeometryRuntimeData().skinInstance.get();
			if (!sibSkin || !sibSkin->skinData || !sibSkin->skinPartition || !sibSkin->bones)
				continue;
			if (leaderRoot && sibSkin->rootParent != leaderRoot)
				continue;
			const auto sibOv = ClothSim::MeshConfig::Lookup(sib);
			if (sibOv.kind == ClothSim::MeshConfig::LookupKind::Disabled || sibOv.pinSetup.enabled || !sibOv.allowSiblingMerge)
				continue;
			if (sibOv.kind != meshOv.kind)
				continue;
			if (sibOv.kind == ClothSim::MeshConfig::LookupKind::Params &&
				(sibOv.params.layerCouplingMode != meshOv.params.layerCouplingMode ||
					sibOv.params.doubleShellCoupling != meshOv.params.doubleShellCoupling ||
					sibOv.params.name != meshOv.params.name)) {
				continue;
			}
			if (resolvedCfg.smpXmlPath.empty() && (!canMergeNonSmp || ClothSim::MeshConfig::Describe(sib).nifPath != leaderNif))
				continue;
			ClothSim::ResolvedClothConfig sibCfg{};
			if (!configRegistry.ResolveForSiblingGeometry(sib, resolvedCfg, settings.ImportSmpCloths, settings.AutoHarvestClothBones, sibCfg))
				continue;
			cands.push_back(computeGeomBounds(sib));
		}

		if (cands.size() > 1) {
			constexpr float kPad = 6.0f;
			auto overlaps = [&](const CandBounds& a, const CandBounds& b) {
				return (a.minX - kPad <= b.maxX && a.maxX + kPad >= b.minX) &&
				       (a.minY - kPad <= b.maxY && a.maxY + kPad >= b.minY) &&
				       (a.minZ - kPad <= b.maxZ && a.maxZ + kPad >= b.minZ);
			};
			std::vector<uint8_t> inGroup(cands.size(), 0u);
			std::vector<size_t> queue;
			inGroup[0] = 1u;
			queue.push_back(0);
			for (size_t qi = 0; qi < queue.size(); ++qi) {
				const size_t cur = queue[qi];
				for (size_t j = 0; j < cands.size(); ++j) {
					if (!inGroup[j] && overlaps(cands[cur], cands[j])) {
						inGroup[j] = 1u;
						queue.push_back(j);
					}
				}
			}
			groupGeoms.clear();
			for (size_t j = 0; j < cands.size(); ++j) {
				if (inGroup[j])
					groupGeoms.push_back(cands[j].geom);
			}
			std::sort(groupGeoms.begin(), groupGeoms.end(), [](const RE::BSGeometry* a, const RE::BSGeometry* b) {
				return std::string_view(a->name.c_str()) < std::string_view(b->name.c_str());
			});
		}
	}

	TopologyCacheKey cacheKey{};
	cacheKey.configHash = resolvedCfg.cookConfigHash;
	cacheKey.vbPtrs.reserve(groupGeoms.size());
	for (RE::BSGeometry* g : groupGeoms) {
		uint32_t vc = 0;
		uint64_t vh = 0;
		const void* vb = ResolveVertexBufferKey(g, vc, vh);
		if (!vb) {
			rejectedGeometries.insert(a_geom);
			return;
		}
		cacheKey.vbPtrs.push_back(vb);
		cacheKey.vertexCount += vc;
		cacheKey.vertexHash ^= vh + 0x9e3779b97f4a7c15ull + (cacheKey.vertexHash << 6) + (cacheKey.vertexHash >> 2);
	}

	std::shared_ptr<ClothSim::CookedTopology> topology;
	if (auto tit = topologyCache.find(cacheKey); tit != topologyCache.end()) {
		topology = tit->second;
	} else {
		topology = ClothSim::BuildTopologyFromGeometries(groupGeoms, resolvedCfg);
		if (!topology) {
			rejectedGeometries.insert(a_geom);
			return;
		}
		topologyCache.emplace(cacheKey, topology);
	}

	auto& passes = ClothSimulationPasses::Get();
	const uint32_t arenaOffset = passes.AllocateOutputSlice(topology->renderVertexCount);
	if (arenaOffset == UINT32_MAX) {
		logger::warn("[ClothSimulation] Output vertex arena full ({} verts); skipping '{}'",
			ClothSimulationPasses::kArenaMaxVertices, a_geom->name.c_str());
		rejectedGeometries.insert(a_geom);
		return;
	}

	auto particleStateBuffer = passes.CreateParticleStateBuffer(topology->activeSimCount);
	if (!particleStateBuffer) {
		passes.FreeOutputSlice(arenaOffset, topology->renderVertexCount);
		rejectedGeometries.insert(a_geom);
		return;
	}

	std::shared_ptr<org::Buffer> proxyFrameBuffer;
	if (topology->usedProxyMesh) {
		proxyFrameBuffer = passes.CreateProxyFrameBuffer(topology->activeSimCount);
		if (!proxyFrameBuffer) {
			passes.FreeOutputSlice(arenaOffset, topology->renderVertexCount);
			rejectedGeometries.insert(a_geom);
			return;
		}
	}

	auto instPtr = std::make_shared<ActiveInstance>();
	auto& inst = *instPtr;
	inst.topology = std::move(topology);
	inst.baseMaterial = resolvedCfg.material;
	if (meshOv.kind == ClothSim::MeshConfig::LookupKind::Params)
		resolvedCfg.material = meshOv.params;
	inst.config = std::move(resolvedCfg);
	inst.particleStateBuffer = std::move(particleStateBuffer);
	inst.proxyFrameBuffer = std::move(proxyFrameBuffer);
	inst.gpuInitialized = std::make_shared<std::atomic<bool>>(false);
	inst.arenaOffset = arenaOffset;
	inst.lastSeenTime = now;

	inst.members.resize(groupGeoms.size());
	for (size_t mi = 0; mi < groupGeoms.size(); ++mi) {
		auto* mg = groupGeoms[mi];
		auto& mem = inst.members[mi];
		mem.geometry.reset(mg);
		if (mi < inst.topology->shapeSlices.size()) {
			mem.vertexOffset = inst.topology->shapeSlices[mi].vertexOffset;
			mem.vertexCount = inst.topology->shapeSlices[mi].vertexCount;
		}
		mem.meshKeyHash = ClothSim::MeshConfig::ComputeKeyHash(mg);
		mem.allowSiblingMerge = ClothSim::MeshConfig::Lookup(mg).allowSiblingMerge;
		if (mg == a_geom) {
			mem.dclfSlot = a_slot;
			slotToGeometry[a_slot] = mg;
		}
		auto& bound = mg->GetModelData().modelBound;
		bound.radius += kBoundRadiusPadding;
	}
	inst.boundPadded = true;

	RE::BSGeometry* primaryGeom = inst.members.front().geometry.get();
	if (auto* skin = primaryGeom->GetGeometryRuntimeData().skinInstance.get()) {
		const auto* rigDef = configRegistry.GetColliderRig(inst.config.colliderRigName);
		ClothSim::ResolveBodyColliderRig(primaryGeom, skin, rigDef, inst.resolvedColliders);
	}

	// Automatically hand off FSMP CPU simulation across ALL merged members
	if (!inst.config.smpXmlPath.empty() && settings.DisableSmpOnTakeover) {
		RE::Actor* ownerActor = nullptr;
		for (const RE::NiAVObject* cur = primaryGeom; cur && !ownerActor; cur = cur->parent) {
			if (auto* userData = cur->GetUserData())
				ownerActor = userData->As<RE::Actor>();
		}
		if (ownerActor) {
			std::vector<std::string> matchedRuntimeBones;
			for (const auto& mem : inst.members) {
				if (auto* skin = mem.geometry->GetGeometryRuntimeData().skinInstance.get(); skin && skin->skinData && skin->bones) {
					const uint32_t bc = skin->skinData->GetBoneCount();
					for (uint32_t b = 0; b < bc; ++b) {
						if (auto* bn = skin->bones[b]; bn && !bn->name.empty() &&
							ClothSim::SmpImporter::MatchesAnyExactBone(bn->name.c_str(), inst.config.smpDynamicBones)) {
							matchedRuntimeBones.emplace_back(bn->name.c_str());
						}
					}
				}
			}
			std::sort(matchedRuntimeBones.begin(), matchedRuntimeBones.end());
			matchedRuntimeBones.erase(std::unique(matchedRuntimeBones.begin(), matchedRuntimeBones.end()), matchedRuntimeBones.end());
			smpHandoff.DisableSmpForActorXml(
				ownerActor->GetFormID(),
				inst.config.smpXmlPath,
				matchedRuntimeBones,
				inst.config.smpHasBodyPhysicsBones);
		}
	}

	for (uint32_t mi = 0; mi < inst.members.size(); ++mi) {
		activeInstances.emplace(inst.members[mi].geometry.get(), InstanceBinding{ instPtr, mi });
	}
	uniqueInstances.push_back(instPtr);
	++instanceSetGen;
	logger::info("[ClothSimulation] Registered active cloth instance {:X} ('{}', {} parts, rule='{}', mat='{}', {} active sim, arena={}+{})",
		reinterpret_cast<std::uintptr_t>(primaryGeom), primaryGeom->name.c_str(), inst.members.size(),
		inst.config.ruleName, inst.config.material.name, inst.topology->activeSimCount,
		inst.arenaOffset, inst.topology->renderVertexCount);
}

std::shared_ptr<ClothSim::FramePacket> ClothSimulation::CaptureForDclf(
	std::span<RE::BSGeometry* const> a_objectGeometry,
	std::span<const uint32_t> a_changedObjects,
	std::span<const uint32_t> a_freedObjects,
	std::vector<SliceUpdate>& a_outSliceUpdates,
	bool& a_outClearAllSlices)
{
	if (pendingRestoreSmp.exchange(false, std::memory_order_acq_rel))
		smpHandoff.RestoreAllSmpPhysics();
	if (pendingClearSmpCache.exchange(false, std::memory_order_acq_rel))
		smpImporter.ClearDiskCache();
	if (pendingReloadConfigs.exchange(false, std::memory_order_acq_rel)) {
		pendingClearInstances.store(false, std::memory_order_relaxed);
		pendingClearTopologyCache.store(false, std::memory_order_relaxed);
		pendingClearRejected.store(false, std::memory_order_relaxed);
		ReloadConfigsAndRecook();
	} else {
		if (pendingClearInstances.exchange(false, std::memory_order_acq_rel))
			ClearInstances();
		if (pendingClearTopologyCache.exchange(false, std::memory_order_acq_rel))
			topologyCache.clear();
		if (pendingClearRejected.exchange(false, std::memory_order_acq_rel))
			rejectedGeometries.clear();
	}

	a_outSliceUpdates.clear();
	a_outClearAllSlices = std::exchange(pendingClearAllSlices, false);
	lastSimulatedCount = 0;
	lastDispatchCount = 0;
	lastCapsuleCount = 0;
	lastRawCapsuleChecks = 0;
	lastKeptCapsuleChecks = 0;
	lastTotalActiveParticles = 0;
	lastTotalConstraints = 0;
	lastTotalFinalizeVerts = 0;

	const bool paused = globals::game::ui && globals::game::ui->GameIsPaused();  // engine-read: game thread ShadingFieldCapture
	frameDt = paused ? 0.0f : std::clamp(RE::GetSecondsSinceLastFrame(), 0.0f, 0.05f);
	prevSimTime = simTime;
	simTime += frameDt;
	simActiveThisFrame = loaded && settings.Enabled && !globals::state->isMapMenuOpen && !globals::state->isLoadingMenuOpen;

	if (!simActiveThisFrame) {
		{
			std::scoped_lock lock(debugSnapshotMutex);
			debugSnapshot.reset();
		}
		a_outClearAllSlices = true;
		return nullptr;
	}

	// Track freed slots so stale slice rows are cleared immediately
	for (const uint32_t freedSlot : a_freedObjects) {
		if (auto sit = slotToGeometry.find(freedSlot); sit != slotToGeometry.end()) {
			const RE::BSGeometry* oldGeom = sit->second;
			slotToGeometry.erase(sit);
			if (auto ait = activeInstances.find(oldGeom); ait != activeInstances.end()) {
				ait->second.inst->members[ait->second.memberIdx].dclfSlot = UINT32_MAX;
			}
			a_outSliceUpdates.push_back({ freedSlot, SliceRow{} });
		}
	}

	// Discover new/changed skinned geometries from DCLF's published scene table
	for (const uint32_t slot : a_changedObjects) {
		if (slot >= a_objectGeometry.size())
			continue;
		RE::BSGeometry* geom = a_objectGeometry[slot];
		if (!geom || !geom->GetGeometryRuntimeData().skinInstance)
			continue;
		RegisterOrTouchGeometry(geom, slot);
	}

	// Full rescan after ClearInstances()/startup (even when a_changedObjects is non-empty) so
	// unchanged cloth meshes re-register immediately and bind all merged sibling DCLF slots.
	if ((needsFullRescan || activeInstances.empty()) && !a_objectGeometry.empty()) {
		needsFullRescan = false;
		for (uint32_t slot = 0; slot < static_cast<uint32_t>(a_objectGeometry.size()); ++slot) {
			RE::BSGeometry* geom = a_objectGeometry[slot];
			if (geom && geom->GetGeometryRuntimeData().skinInstance)
				RegisterOrTouchGeometry(geom, slot);
		}
	} else {
		const float now = simTime;
		for (auto& instPtr : uniqueInstances) {
			for (auto& mem : instPtr->members) {
				if (mem.dclfSlot != UINT32_MAX && mem.dclfSlot < a_objectGeometry.size() && a_objectGeometry[mem.dclfSlot] == mem.geometry.get()) {
					instPtr->lastSeenTime = now;
				}
			}
		}
	}

	lastDrawHitCount = static_cast<uint32_t>(activeInstances.size());

	// Live hot-reload of per-mesh overrides
	const uint64_t meshCfgGen = ClothSim::MeshConfig::GetGeneration();
	if (meshCfgGen != lastMeshConfigGen) {
		lastMeshConfigGen = meshCfgGen;
		rejectedGeometries.clear();
		for (auto it = uniqueInstances.begin(); it != uniqueInstances.end();) {
			auto& ai = **it;
			bool evict = false;
			ClothSim::MaterialPreset appliedMat = ai.baseMaterial;
			bool hasOverrideMat = false;
			for (const auto& mem : ai.members) {
				if (!mem.geometry)
					continue;
				const auto ov = ClothSim::MeshConfig::Lookup(mem.geometry.get());
				if (ov.kind == ClothSim::MeshConfig::LookupKind::Disabled) {
					evict = true;
					break;
				}
				const auto& targetMat = (ov.kind == ClothSim::MeshConfig::LookupKind::Params) ? ov.params : ai.baseMaterial;
				bool needsRecook = (targetMat.layerCouplingMode != ai.config.layerCouplingMode) ||
				                   (targetMat.doubleShellCoupling != ai.config.doubleShellCoupling) ||
				                   (ov.allowSiblingMerge != mem.allowSiblingMerge);
				if (ov.pinSetup.enabled) {
					needsRecook |= (ov.pinSetup.pinMode != ai.config.pinMode) ||
					               (ov.pinSetup.pinBones != ai.config.pinBones) ||
					               (std::abs(ov.pinSetup.pinBoneThreshold - ai.config.pinBoneThreshold) > 1e-4f) ||
					               (ov.pinSetup.requireClothBones != ai.config.requireClothBones);
				}
				if (needsRecook) {
					evict = true;
					break;
				}
				if (ov.kind == ClothSim::MeshConfig::LookupKind::Params && !hasOverrideMat) {
					appliedMat = ov.params;
					hasOverrideMat = true;
				}
			}
			if (evict) {
				for (const auto& mem : ai.members) {
					if (mem.dclfSlot != UINT32_MAX) {
						slotToGeometry.erase(mem.dclfSlot);
						a_outSliceUpdates.push_back({ mem.dclfSlot, SliceRow{} });
					}
					if (mem.geometry)
						activeInstances.erase(mem.geometry.get());
				}
				it = uniqueInstances.erase(it);
				++instanceSetGen;
				continue;
			}
			ai.config.material = appliedMat;
			++it;
		}
	}

	if (uniqueInstances.empty()) {
		{
			std::scoped_lock lock(debugSnapshotMutex);
			debugSnapshot.reset();
		}
		return nullptr;
	}

	const float now = simTime;
	RE::NiPoint3 eyePos{ 0.0f, 0.0f, 0.0f };
	if (auto* playerCamera = RE::PlayerCamera::GetSingleton(); playerCamera && playerCamera->cameraRoot) {  // engine-read: game thread ShadingFieldCapture
		eyePos = playerCamera->cameraRoot->world.translate;
	} else if (auto* player = RE::PlayerCharacter::GetSingleton()) {  // engine-read: game thread ShadingFieldCapture
		eyePos = player->GetPosition();
	}
	ClothSim::UpdateWorldForcesAndWeather(frameDt);

	struct Candidate
	{
		ActiveInstance* inst;
		float dist;
	};
	std::vector<Candidate> candidates;
	candidates.reserve(uniqueInstances.size());

	for (auto it = uniqueInstances.begin(); it != uniqueInstances.end();) {
		auto& inst = **it;
		auto* primaryGeom = !inst.members.empty() ? inst.members.front().geometry.get() : nullptr;
		if (!primaryGeom || !primaryGeom->parent || (now - inst.lastSeenTime) > kInstanceEvictSeconds) {
			for (const auto& mem : inst.members) {
				if (mem.dclfSlot != UINT32_MAX) {
					slotToGeometry.erase(mem.dclfSlot);
					a_outSliceUpdates.push_back({ mem.dclfSlot, SliceRow{} });
				}
				if (mem.geometry)
					activeInstances.erase(mem.geometry.get());
			}
			it = uniqueInstances.erase(it);
			++instanceSetGen;
			continue;
		}
		const auto* skin = primaryGeom->GetGeometryRuntimeData().skinInstance.get();
		const RE::NiPoint3 pos = (skin && skin->rootParent) ? skin->rootParent->world.translate : primaryGeom->world.translate;
		candidates.push_back({ &inst, eyePos.GetDistance(pos) });
		++it;
	}

	std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
		if (a.dist != b.dist)
			return a.dist < b.dist;
		return a.inst < b.inst;
	});

	RE::NiPoint3 baseWindDir{ 0.0f, 0.0f, 0.0f };
	float baseWindSpeed = 0.0f;
	float baseGust = 0.0f;
	bool interior = Util::IsGameInterior();
	if (interior) {
		if (auto* sky = RE::Sky::GetSingleton(); sky && sky->mode.get() == RE::Sky::Mode::kFull)  // engine-read: game thread ShadingFieldCapture
			interior = false;
	}
	float rawWindSpeed = 0.0f;
	if (debugForceTestWind) {
		baseWindDir = { std::cos(simTime * 0.4f) * debugTestWindSpeed, std::sin(simTime * 0.4f) * debugTestWindSpeed, 0.0f };
		baseGust = 0.4f;
	} else if (!interior) {
		const auto& wind = Wind::Get();
		rawWindSpeed = wind.speed;
		baseGust = std::clamp(Wind::GetCameraGust(), 0.0f, 1.0f);
		baseWindSpeed = 120.0f + 450.0f * std::clamp(wind.speed, 0.0f, 1.0f) + 380.0f * baseGust;
		baseWindDir = { wind.direction.x, wind.direction.y, 0.0f };
	}
	lastWindOutdoor = !interior;
	lastWindDebug = float4(baseWindDir.x, baseWindDir.y, debugForceTestWind ? debugTestWindSpeed : baseWindSpeed, baseGust);
	static bool hasLoggedWindState = false;
	static bool lastLoggedInterior = false;
	if (!hasLoggedWindState || lastLoggedInterior != interior) {
		hasLoggedWindState = true;
		lastLoggedInterior = interior;
		logger::info("[ClothSimulation] Wind state: outdoor={} dir=({:.2f},{:.2f}) rawSpeed={:.2f} gust={:.2f} baseSpeed={:.0f} u/s windScale={:.2f}",
			!interior, baseWindDir.x, baseWindDir.y, rawWindSpeed, baseGust, lastWindDebug.z, settings.WindScale);
	}

	const uint32_t budget = std::clamp(settings.MaxSimulatedInstances, 1u, 32u);
	const uint32_t substeps = std::clamp(settings.Substeps, 1u, 12u);
	const float subDt = frameDt > 1e-6f ? (frameDt / static_cast<float>(substeps)) : 0.0f;
	const float fadeStart = settings.MaxDistance * 0.8f;
	const float fadeRange = std::max(settings.MaxDistance - fadeStart, 1.0f);
	const bool overlayVisible = IsOverlayVisible();
	const bool readbackWanted = debugShowClothWireframe || debugShowTethers;
	const float overfitFrac = std::max(settings.ColliderRadiusScale - 1.0f, 0.0f) / std::max(settings.ColliderRadiusScale, 0.01f);

	auto packet = std::make_shared<ClothSim::FramePacket>();
	packet->frameSerial = packetSerial++;
	packet->instanceSetGen = instanceSetGen;

	std::unordered_map<const RE::NiNode*, ClothSim::ColliderRigState> frameActorColliders;
	auto findOwnerActor = [](const RE::NiAVObject* a_start) -> RE::Actor* {
		for (const RE::NiAVObject* cur = a_start; cur; cur = cur->parent) {
			if (auto* userData = cur->GetUserData()) {
				if (auto* actor = userData->As<RE::Actor>())
					return actor;
			}
		}
		return nullptr;
	};
	auto getOrEvalActorColliders = [&](RE::BSGeometry* a_geom, RE::NiSkinInstance* a_skin, const std::string& a_rigName, const RE::NiTransform& a_rootWorld, const RE::NiTransform& a_invRootWorld, float a_cameraDist, ActiveInstance& a_inst) -> const ClothSim::ColliderRigState& {
		RE::NiNode* actorRoot = ClothSim::ResolveActorSkeletonRoot(a_geom, a_skin);
		RE::Actor* ownerActor = findOwnerActor(actorRoot ? static_cast<const RE::NiAVObject*>(actorRoot) : static_cast<const RE::NiAVObject*>(a_geom));
		if (!ownerActor)
			ownerActor = findOwnerActor(a_geom);

		if (actorRoot) {
			if (auto itEval = frameActorColliders.find(actorRoot); itEval != frameActorColliders.end())
				return itEval->second;
			auto& resolved = actorColliderRigs[actorRoot];
			if (!resolved.valid || resolved.rigName != a_rigName) {
				const auto* rigDef = configRegistry.GetColliderRig(a_rigName);
				ClothSim::ResolveBodyColliderRig(a_geom, a_skin, rigDef, resolved);
			}
			auto& state = frameActorColliders[actorRoot];
			ClothSim::EvaluateResolvedBodyColliderRig(resolved, a_invRootWorld, settings.ColliderRadiusScale, state, settings.CollideWithEquippedGear);
			ClothSim::EvaluateWorldInteraction(
				ownerActor, a_rootWorld, a_invRootWorld, settings.ColliderRadiusScale, a_cameraDist, frameDt,
				settings.CollideWithNearbyActors, settings.CollideWithEnvironment, settings.EnableWaterInteraction,
				settings.EnableGameplayForces, settings.EnableWetnessPhysics, state);
			return state;
		}
		if (!a_inst.resolvedColliders.valid || a_inst.resolvedColliders.rigName != a_rigName) {
			const auto* rigDef = configRegistry.GetColliderRig(a_rigName);
			ClothSim::ResolveBodyColliderRig(a_geom, a_skin, rigDef, a_inst.resolvedColliders);
		}
		ClothSim::EvaluateResolvedBodyColliderRig(a_inst.resolvedColliders, a_invRootWorld, settings.ColliderRadiusScale, a_inst.debugColliders, settings.CollideWithEquippedGear);
		ClothSim::EvaluateWorldInteraction(
			ownerActor, a_rootWorld, a_invRootWorld, settings.ColliderRadiusScale, a_cameraDist, frameDt,
			settings.CollideWithNearbyActors, settings.CollideWithEnvironment, settings.EnableWaterInteraction,
			settings.EnableGameplayForces, settings.EnableWetnessPhysics, a_inst.debugColliders);
		return a_inst.debugColliders;
	};

	constexpr uint32_t kDebugMaxParticles = 16384u;
	uint32_t scratchOffset = 0u;
	uint32_t debugParticlesBudgetUsed = 0u;

	for (size_t i = 0; i < candidates.size(); ++i) {
		auto& inst = *candidates[i].inst;
		const float cameraDist = candidates[i].dist;
		const bool withinBudget = (i < budget) && (cameraDist <= settings.MaxDistance);
		inst.simulatedThisFrame = false;
		inst.lastCameraDist = cameraDist;

		auto clearInstanceSlices = [&]() {
			for (const auto& mem : inst.members) {
				if (mem.dclfSlot != UINT32_MAX)
					a_outSliceUpdates.push_back({ mem.dclfSlot, SliceRow{} });
			}
		};

		auto* geom = !inst.members.empty() ? inst.members.front().geometry.get() : nullptr;
		if (!geom || !geom->parent || !inst.topology || !inst.particleStateBuffer || inst.arenaOffset == UINT32_MAX) {
			clearInstanceSlices();
			continue;
		}
		auto* skin = geom->GetGeometryRuntimeData().skinInstance.get();
		if (!skin || !skin->skinData || !skin->bones) {
			clearInstanceSlices();
			continue;
		}

		const auto& topo = *inst.topology;
		const uint32_t boneCount = topo.boneCount;
		if (boneCount == 0 || topo.activeSimCount == 0) {
			inst.hasPrevFrame = false;
			inst.fullFinalizeFrames = 4u;
			clearInstanceSlices();
			continue;
		}

		const RE::NiTransform rootWorld = skin->rootParent ? skin->rootParent->world : geom->world;
		const RE::NiTransform invRootWorld = rootWorld.Invert();
		inst.curRootWorld = rootWorld;

		const float targetBlend = withinBudget ? std::clamp(1.0f - (cameraDist - fadeStart) / fadeRange, 0.0f, 1.0f) : 0.0f;
		if (!inst.hasPrevFrame)
			inst.currentBlendScale = targetBlend;
		else if (frameDt > 1e-6f)
			inst.currentBlendScale += (targetBlend - inst.currentBlendScale) * std::clamp(frameDt * 4.0f, 0.0f, 1.0f);

		if (inst.currentBlendScale <= 0.001f) {
			inst.hasPrevFrame = false;
			for (const auto& mem : inst.members) {
				if (mem.dclfSlot != UINT32_MAX)
					a_outSliceUpdates.push_back({ mem.dclfSlot, SliceRow{} });
			}
			continue;
		}

		const bool wantReadbackForInst = readbackWanted && (debugParticlesBudgetUsed + topo.activeSimCount <= kDebugMaxParticles);
		if (wantReadbackForInst) {
			debugParticlesBudgetUsed += topo.activeSimCount;
			if (!inst.debugParticlesPtr)
				inst.debugParticlesPtr = std::make_shared<ClothSim::DebugParticlesBox>();
			std::scoped_lock lock(inst.debugParticlesPtr->mutex);
			inst.debugParticles = inst.debugParticlesPtr->particles;
		} else if (!inst.debugParticles.empty()) {
			inst.debugParticles.clear();
		}

		ClothSim::DispatchItem item{};
		item.topology = inst.topology;
		item.particleStateBuffer = inst.particleStateBuffer;
		item.proxyFrameBuffer = inst.proxyFrameBuffer;
		item.debugParticlesOut = wantReadbackForInst ? inst.debugParticlesPtr : nullptr;
		item.gpuInitialized = inst.gpuInitialized;
		item.readbackDebug = wantReadbackForInst;

		const bool gpuReady = inst.gpuInitialized && inst.gpuInitialized->load(std::memory_order_acquire);
		const bool isPlayer = (findOwnerActor(geom) == RE::PlayerCharacter::GetSingleton());  // engine-read: game thread ShadingFieldCapture
		if (frameDt <= 1e-6f && inst.hasPrevFrame && gpuReady && !debugResetRequested) {
			if (overlayVisible) {
				inst.debugColliders = getOrEvalActorColliders(geom, skin, inst.config.colliderRigName, rootWorld, invRootWorld, cameraDist, inst);
				inst.debugCollisionMargin = settings.CollisionMargin;
				lastCapsuleCount = inst.debugColliders.capsuleCount;
				const float windMult = settings.WindScale * (settings.OverrideMaterialPresets ? 1.0f : inst.config.material.windScale);
				RE::NiPoint3 windWorld{ 0.0f, 0.0f, 0.0f };
				if (debugForceTestWind) {
					windWorld = baseWindDir;
				} else if (!interior) {
					const float windMag = baseWindSpeed * windMult;
					windWorld = { baseWindDir.x * windMag, baseWindDir.y * windMag, 0.0f };
				}
				inst.debugWindWorld = windWorld;
				inst.debugWindGust = baseGust;
			}
			item.pausedFrozen = true;
			packet->items.push_back(std::move(item));
			for (const auto& mem : inst.members) {
				if (mem.dclfSlot == UINT32_MAX)
					continue;
				SliceRow row{};
				std::memcpy(row.RootToWorld, inst.curRootToWorld, sizeof(row.RootToWorld));
				std::memcpy(row.PrevRootToWorld, inst.curRootToWorld, sizeof(row.PrevRootToWorld));
				row.VertexOffset = inst.arenaOffset + mem.vertexOffset;
				row.VertexCount = mem.vertexCount;
				row.BlendScale = inst.currentBlendScale;
				row.InterpAlpha = 1.0f;
				row.PrevInterpAlpha = 0.0f;
				a_outSliceUpdates.push_back({ mem.dclfSlot, row, isPlayer });
			}
			inst.simulatedThisFrame = true;
			++lastSimulatedCount;
			continue;
		}

		// Pack merged actor-local bone palette
		const uint32_t boneBaseOffset = static_cast<uint32_t>(packet->bones.size());
		packet->bones.resize(static_cast<size_t>(boneBaseOffset) + static_cast<size_t>(boneCount) * 3u);
		if (!topo.mergedBones.empty() && topo.mergedBones.size() == boneCount) {
			for (uint32_t b = 0; b < boneCount; ++b) {
				const auto& br = topo.mergedBones[b];
				auto* mg = (br.shapeIdx < inst.members.size()) ? inst.members[br.shapeIdx].geometry.get() : geom;
				auto* mSkin = mg ? mg->GetGeometryRuntimeData().skinInstance.get() : skin;
				RE::NiTransform boneWorld = rootWorld;
				RE::NiTransform skinToBone{};
				if (mSkin && mSkin->skinData && mSkin->bones && br.localBoneIdx < mSkin->skinData->GetBoneCount()) {
					if (mSkin->bones[br.localBoneIdx])
						boneWorld = mSkin->bones[br.localBoneIdx]->world;
					skinToBone = mSkin->skinData->GetBoneDataSkinToBone(br.localBoneIdx);
				}
				const RE::NiTransform boneLocal = invRootWorld * boneWorld * skinToBone;
				PackNiTransform3x4(boneLocal, &packet->bones[static_cast<size_t>(boneBaseOffset) + static_cast<size_t>(b) * 3u]);
			}
		} else {
			const uint32_t localBc = std::min(skin->skinData->GetBoneCount(), boneCount);
			for (uint32_t b = 0; b < localBc; ++b) {
				const RE::NiTransform boneWorld = skin->bones[b] ? skin->bones[b]->world : rootWorld;
				const RE::NiTransform& skinToBone = skin->skinData->GetBoneDataSkinToBone(b);
				const RE::NiTransform boneLocal = invRootWorld * boneWorld * skinToBone;
				PackNiTransform3x4(boneLocal, &packet->bones[static_cast<size_t>(boneBaseOffset) + static_cast<size_t>(b) * 3u]);
			}
		}

		float4 curRootRows[3]{};
		PackNiTransform3x4(rootWorld, curRootRows);

		bool resetSim = !inst.hasPrevFrame || !gpuReady || debugResetRequested;
		if (!resetSim) {
			const float dx = curRootRows[0].w - inst.curRootToWorld[0].w;
			const float dy = curRootRows[1].w - inst.curRootToWorld[1].w;
			const float dz = curRootRows[2].w - inst.curRootToWorld[2].w;
			const float distSq = dx * dx + dy * dy + dz * dz;
			if (distSq > kTeleportResetDistSq) {
				resetSim = true;
				logger::info("[ClothSimulation] Teleport reset on '{}' (dist={:.1f}u, serial={})", geom->name.c_str(), std::sqrt(distSq), packet->frameSerial);
			}
		}
		item.resetSim = resetSim;

		RE::NiTransform deltaRoot{};
		if (!resetSim)
			deltaRoot = invRootWorld * inst.prevRootWorld;

		const auto& mat = inst.config.material;
		const float stretchComp = settings.OverrideMaterialPresets ? settings.StretchCompliance : mat.stretchCompliance;
		float bendComp = settings.OverrideMaterialPresets ? settings.BendCompliance : mat.bendCompliance;
		float dampingVal = settings.OverrideMaterialPresets ? settings.Damping : mat.damping;
		const float inertiaVal = settings.OverrideMaterialPresets ? settings.InertiaScale : mat.inertiaScale;
		const float dragVal = settings.OverrideMaterialPresets ? settings.DragCoeff : mat.dragCoeff;
		const float liftVal = settings.OverrideMaterialPresets ? settings.LiftCoeff : mat.liftCoeff;
		const float animDriveVal = settings.OverrideMaterialPresets ? settings.AnimDrive : mat.animDrive;
		const float backstopVal = settings.OverrideMaterialPresets ? settings.BackstopStrength : mat.backstopStrength;
		float frictionVal = settings.OverrideMaterialPresets ? settings.Friction : mat.friction;
		float gravityMult = settings.GravityScale * (settings.OverrideMaterialPresets ? 1.0f : mat.gravityScale);
		float windMult = settings.WindScale * (settings.OverrideMaterialPresets ? 1.0f : mat.windScale);

		const ClothSim::ColliderRigState& colliders = getOrEvalActorColliders(geom, skin, inst.config.colliderRigName, rootWorld, invRootWorld, cameraDist, inst);
		lastCapsuleCount = colliders.capsuleCount;

		if (settings.EnableWetnessPhysics && colliders.wetness > 0.001f) {
			const float wet = std::clamp(colliders.wetness, 0.0f, 1.0f);
			gravityMult *= (1.0f + 0.45f * wet);
			dampingVal += 1.25f * wet;
			windMult *= (1.0f - 0.55f * wet);
			bendComp *= (1.0f + 0.85f * wet);
			frictionVal = std::clamp(frictionVal + 0.25f * wet, 0.0f, 0.95f);
		}

		const RE::NiPoint3 gravLocal = RotateVec(invRootWorld.rotate, { 0.0f, 0.0f, -kSkyrimGravityUnits * gravityMult });
		RE::NiPoint3 windWorld{ 0.0f, 0.0f, 0.0f };
		if (debugForceTestWind) {
			windWorld = baseWindDir;
		} else if (!interior) {
			const float windMag = baseWindSpeed * windMult;
			windWorld = { baseWindDir.x * windMag, baseWindDir.y * windMag, 0.0f };
		}
		const RE::NiPoint3 windLocal = RotateVec(invRootWorld.rotate, windWorld);

		if (overlayVisible) {
			inst.debugColliders = colliders;
			inst.debugWindWorld = windWorld;
			inst.debugWindGust = baseGust;
			inst.debugCollisionMargin = settings.CollisionMargin;
		} else if (globals::menu && globals::menu->IsOpen()) {
			inst.debugColliders.envPlaneCount = colliders.envPlaneCount;
			inst.debugColliders.waterParams = colliders.waterParams;
			inst.debugColliders.wetness = colliders.wetness;
			inst.debugColliders.wetnessSource = colliders.wetnessSource;
			inst.debugColliders.isSheltered = colliders.isSheltered;
			inst.debugColliders.forceFieldCount = colliders.forceFieldCount;
		}

		if (globals::menu && globals::menu->IsOpen()) {
			const uint32_t mergedCount = static_cast<uint32_t>(inst.members.size());
			std::vector<std::string> siblingKeys;
			if (mergedCount > 1) {
				siblingKeys.reserve(mergedCount);
				for (const auto& mem : inst.members) {
					if (mem.geometry)
						siblingKeys.push_back(ClothSim::MeshConfig::Describe(mem.geometry.get()).key);
				}
			}
			for (const auto& mem : inst.members) {
				if (mem.geometry)
					ClothSim::MeshConfig::RecordActiveCloth(mem.geometry.get(), inst.config.ruleName, inst.config.material, topo.activeSimCount, topo.usedProxyMesh, mergedCount, siblingKeys);
			}
		}

		ClothSim::SimFrameCB& fd = item.frameData;
		PackNiTransform3x4(deltaRoot, fd.DeltaRootLocal);
		fd.GravityLocal = float4(gravLocal.x, gravLocal.y, gravLocal.z, dampingVal);
		fd.WindLocal = float4(windLocal.x, windLocal.y, windLocal.z, baseGust);
		fd.SolverParams0 = float4(frameDt, subDt, inertiaVal, kMaxInertiaStepUnits);
		fd.SolverParams1 = float4(dragVal, liftVal, animDriveVal, kMaxClothSpeedUnits);
		fd.CollideParams = float4(mat.maxDistScale, backstopVal, settings.CollisionMargin, frictionVal);
		fd.FloorAndTime = float4(colliders.floorLocalZ, simTime, prevSimTime, mat.tetherSlack);

		// Per-cloth CPU capsule culling
		uint32_t keptCapCount = colliders.capsuleCount;
		uint32_t keptSelfCount = colliders.selfCapsuleCount;
		uint32_t keptBodyCoreCount = colliders.bodyCoreCapsuleCount;
		lastRawCapsuleChecks += colliders.capsuleCount;
		if (settings.CullCollidersPerCloth && !topo.cullSamples.empty() && colliders.capsuleCount > 0) {
			float minX = FLT_MAX, minY = FLT_MAX, minZ = FLT_MAX;
			float maxX = -FLT_MAX, maxY = -FLT_MAX, maxZ = -FLT_MAX;
			bool anyValid = false;
			for (const auto& sv : topo.cullSamples) {
				float sx = 0.0f, sy = 0.0f, sz = 0.0f, totalW = 0.0f;
				for (int bi = 0; bi < 4; ++bi) {
					const float w = sv.boneWeights.x * (bi == 0) + sv.boneWeights.y * (bi == 1) +
					                sv.boneWeights.z * (bi == 2) + sv.boneWeights.w * (bi == 3);
					if (w <= 1e-5f || sv.boneIndices[bi] >= boneCount)
						continue;
					const size_t rowBase = static_cast<size_t>(boneBaseOffset) + static_cast<size_t>(sv.boneIndices[bi]) * 3u;
					const float4& r0 = packet->bones[rowBase + 0];
					const float4& r1 = packet->bones[rowBase + 1];
					const float4& r2 = packet->bones[rowBase + 2];
					sx += (r0.x * sv.posBind.x + r0.y * sv.posBind.y + r0.z * sv.posBind.z + r0.w) * w;
					sy += (r1.x * sv.posBind.x + r1.y * sv.posBind.y + r1.z * sv.posBind.z + r1.w) * w;
					sz += (r2.x * sv.posBind.x + r2.y * sv.posBind.y + r2.z * sv.posBind.z + r2.w) * w;
					totalW += w;
				}
				if (totalW > 1e-4f) {
					const float invW = 1.0f / totalW;
					sx *= invW;
					sy *= invW;
					sz *= invW;
					minX = std::min(minX, sx);
					maxX = std::max(maxX, sx);
					minY = std::min(minY, sy);
					maxY = std::max(maxY, sy);
					minZ = std::min(minZ, sz);
					maxZ = std::max(maxZ, sz);
					anyValid = true;
				}
			}
			if (anyValid) {
				const float pad = std::min(topo.maxFreeTetherReach * (1.0f + mat.tetherSlack), 55.0f) + settings.CollisionMargin + 6.0f;
				minX -= pad;
				maxX += pad;
				minY -= pad;
				maxY += pad;
				minZ -= pad;
				maxZ += pad;
				keptCapCount = keptSelfCount = keptBodyCoreCount = 0;
				for (uint32_t ci = 0; ci < colliders.capsuleCount; ++ci) {
					const auto& cap = colliders.capsules[ci];
					const float rMax = std::max(cap.P0Radius0.w, cap.P1Radius1.w);
					if (std::max(cap.P0Radius0.x, cap.P1Radius1.x) + rMax < minX || std::min(cap.P0Radius0.x, cap.P1Radius1.x) - rMax > maxX ||
						std::max(cap.P0Radius0.y, cap.P1Radius1.y) + rMax < minY || std::min(cap.P0Radius0.y, cap.P1Radius1.y) - rMax > maxY ||
						std::max(cap.P0Radius0.z, cap.P1Radius1.z) + rMax < minZ || std::min(cap.P0Radius0.z, cap.P1Radius1.z) - rMax > maxZ)
						continue;
					fd.Capsules[keptCapCount * 2 + 0] = cap.P0Radius0;
					fd.Capsules[keptCapCount * 2 + 1] = cap.P1Radius1;
					++keptCapCount;
					if (ci < colliders.selfCapsuleCount)
						++keptSelfCount;
					if (ci < colliders.bodyCoreCapsuleCount)
						++keptBodyCoreCount;
				}
			} else {
				std::memcpy(fd.Capsules, colliders.capsules, colliders.capsuleCount * sizeof(ClothSim::TaperedCapsuleGPU));
			}
		} else if (colliders.capsuleCount > 0) {
			std::memcpy(fd.Capsules, colliders.capsules, colliders.capsuleCount * sizeof(ClothSim::TaperedCapsuleGPU));
		}
		lastKeptCapsuleChecks += keptCapCount;

		if (resetSim)
			inst.fullFinalizeFrames = 4u;
		const bool useCompact = gpuReady && topo.activeRenderIndexBuffer != nullptr && inst.fullFinalizeFrames == 0u;
		if (inst.fullFinalizeFrames > 0u)
			--inst.fullFinalizeFrames;
		fd.Counts[0] = topo.activeSimCount;
		fd.Counts[1] = topo.renderVertexCount;
		fd.Counts[2] = boneCount;
		fd.Counts[3] = keptCapCount;
		fd.Flags[0] = resetSim ? 1u : 0u;
		fd.Flags[1] = debugBypassSim ? 1u : 0u;
		fd.Flags[2] = 0u;
		fd.Flags[3] = useCompact ? 1u : 0u;
		fd.FusedParams = float4(stretchComp, bendComp, settings.SeamCollisionFade, overfitFrac);
		fd.BatchCounts[0] = static_cast<uint32_t>(topo.stretchBatches.size());
		fd.BatchCounts[1] = static_cast<uint32_t>(topo.bendBatches.size());
		fd.BatchCounts[2] = topo.activeRenderVertexCount;
		fd.BatchCounts[3] = substeps;
		fd.BoneSlice[0] = boneBaseOffset;
		fd.BoneSlice[1] = colliders.envPlaneCount;
		fd.BoneSlice[2] = keptSelfCount;
		fd.BoneSlice[3] = colliders.forceFieldCount;
		fd.WaterParams = colliders.waterParams;
		if (colliders.envPlaneCount > 0)
			std::memcpy(fd.EnvPlanes, colliders.envPlanes, colliders.envPlaneCount * sizeof(float4));
		if (colliders.forceFieldCount > 0) {
			std::memcpy(fd.ClothForcePosRadius, colliders.forcePosRadius, colliders.forceFieldCount * sizeof(float4));
			std::memcpy(fd.ClothForceDirStrength, colliders.forceDirStrength, colliders.forceFieldCount * sizeof(float4));
		}

		// Soft petticoat support
		inst.debugPetticoatActive = false;
		const float solverFeatureFlags =
			(settings.SubsteppedInertia ? 1.0f : 0.0f) +
			(settings.AntiTunnelingCollision ? 2.0f : 0.0f) +
			(settings.OppositeSideTrapUnwind ? 4.0f : 0.0f);
		fd.ClothPetticoatParams = float4(0.0f, solverFeatureFlags, topo.signedLayerConstraintCount > 0 ? 1.0f : 0.0f, static_cast<float>(keptBodyCoreCount));
		fd.ClothBodyCenter = colliders.bodyCenterLocal;

		if (mat.petticoatStrength > 0.001f && topo.petticoat.valid) {
			RE::Actor* ownerActor = findOwnerActor(geom);
			RE::NiNode* actorRoot = ClothSim::ResolveActorSkeletonRoot(geom, skin);
			const ClothSim::ResolvedColliderRig* rigPtr = nullptr;
			if (actorRoot) {
				if (auto rit = actorColliderRigs.find(actorRoot); rit != actorColliderRigs.end() && rit->second.valid)
					rigPtr = &rit->second;
			}
			if (!rigPtr && inst.resolvedColliders.valid)
				rigPtr = &inst.resolvedColliders;

			const RE::NiPoint3 pelvisLocal = (rigPtr && rigPtr->pelvisBone) ? (invRootWorld * rigPtr->pelvisBone->world.translate) : RE::NiPoint3(0.0f, 0.0f, 70.0f);
			RE::NiPoint3 kneeMid(pelvisLocal.x, pelvisLocal.y, pelvisLocal.z + topo.petticoat.zOffsetHem);
			float strideXY = 0.0f;
			if (rigPtr && rigPtr->leftCalfBone && rigPtr->rightCalfBone) {
				const RE::NiPoint3 lCalf = invRootWorld * rigPtr->leftCalfBone->world.translate;
				const RE::NiPoint3 rCalf = invRootWorld * rigPtr->rightCalfBone->world.translate;
				kneeMid = (lCalf + rCalf) * 0.5f;
				strideXY = std::hypot(lCalf.x - rCalf.x, lCalf.y - rCalf.y);
			} else if (rigPtr && rigPtr->leftThighBone && rigPtr->rightThighBone) {
				const RE::NiPoint3 lTh = invRootWorld * rigPtr->leftThighBone->world.translate;
				const RE::NiPoint3 rTh = invRootWorld * rigPtr->rightThighBone->world.translate;
				kneeMid = (lTh + rTh) * 0.5f;
				strideXY = std::hypot(lTh.x - rTh.x, lTh.y - rTh.y);
			}

			const float hemZ = std::max(pelvisLocal.z + topo.petticoat.zOffsetHem, colliders.floorLocalZ + 4.0f);
			const RE::NiPoint3 targetHem(pelvisLocal.x + (kneeMid.x - pelvisLocal.x) * 0.70f, pelvisLocal.y + (kneeMid.y - pelvisLocal.y) * 0.70f, hemZ);
			if (resetSim || !inst.hasPetticoatState) {
				inst.petticoatSmoothedHem = targetHem;
				inst.hasPetticoatState = true;
			} else {
				const float alpha = std::clamp(1.0f - std::exp(-10.0f * frameDt), 0.0f, 1.0f);
				inst.petticoatSmoothedHem.x += (targetHem.x - inst.petticoatSmoothedHem.x) * alpha;
				inst.petticoatSmoothedHem.y += (targetHem.y - inst.petticoatSmoothedHem.y) * alpha;
				inst.petticoatSmoothedHem.z += (targetHem.z - inst.petticoatSmoothedHem.z) * alpha;
			}

			float effStiff = std::clamp(mat.petticoatStrength, 0.0f, 1.0f);
			float effFull = std::clamp(mat.petticoatFullness, 0.5f, 1.5f);
			if (ownerActor) {
				const auto* astate = ownerActor->AsActorState();
				if (ownerActor->IsSneaking() || (astate && astate->GetSitSleepState() != RE::SIT_SLEEP_STATE::kNormal)) {
					effStiff *= 0.30f;
					effFull *= 0.78f;
				}
			}

			const float stridePad = 0.20f * std::max(0.0f, strideXY - 12.0f);
			const RE::NiPoint3 pTop(pelvisLocal.x, pelvisLocal.y, pelvisLocal.z + topo.petticoat.zOffsetTop);
			const RE::NiPoint3 pHem = inst.petticoatSmoothedHem;
			const RE::NiPoint3 pMid = (pTop + pHem) * 0.5f;
			const float rTop = std::max(topo.petticoat.radiusTop * effFull, 3.0f);
			const float rMid = std::max((topo.petticoat.radiusMid + stridePad * 0.5f) * effFull, 3.5f);
			const float rHem = std::max((topo.petticoat.radiusHem + stridePad) * effFull, 4.0f);

			fd.ClothPetticoatCapsules[0] = float4(pTop.x, pTop.y, pTop.z, rTop);
			fd.ClothPetticoatCapsules[1] = float4(pMid.x, pMid.y, pMid.z, rMid);
			fd.ClothPetticoatCapsules[2] = float4(pMid.x, pMid.y, pMid.z, rMid);
			fd.ClothPetticoatCapsules[3] = float4(pHem.x, pHem.y, pHem.z, rHem);
			fd.ClothPetticoatParams.x = effStiff;
			if (overlayVisible) {
				inst.debugPetticoatCapsules[0].P0Radius0 = fd.ClothPetticoatCapsules[0];
				inst.debugPetticoatCapsules[0].P1Radius1 = fd.ClothPetticoatCapsules[1];
				inst.debugPetticoatCapsules[1].P0Radius0 = fd.ClothPetticoatCapsules[2];
				inst.debugPetticoatCapsules[1].P1Radius1 = fd.ClothPetticoatCapsules[3];
				inst.debugPetticoatActive = true;
			}
		}

		// Self-collision mode
		uint32_t scMode = 0u;
		float scThk = mat.selfCollisionThickness;
		float scFric = mat.selfCollisionFriction;
		float scStiff = mat.selfCollisionStiffness;
		if (settings.EnableSelfCollision && !debugBypassSim) {
			const bool allowActor = !settings.SelfCollisionPlayerOnly || isPlayer;
			if (allowActor) {
				if (settings.OverrideMaterialPresets) {
					scMode = static_cast<uint32_t>(std::clamp(settings.SelfCollisionOverrideMode, 0, 2));
					scThk = settings.SelfCollisionThickness;
					scFric = settings.SelfCollisionFriction;
					scStiff = settings.SelfCollisionStiffness;
				} else {
					scMode = static_cast<uint32_t>(mat.selfCollisionMode);
				}
			}
		}
		if (scMode == 2u && (!topo.selfColDataBuffer || !topo.clothTriangleBuffer))
			scMode = 0u;
		if (scMode == 2u && !topo.usedProxyMesh) {
			const uint64_t triPairs = uint64_t(topo.activeSimCount) * uint64_t(topo.clothTriangleCount);
			constexpr uint64_t kMaxNonProxyTriPairs = 20'000'000ull;
			if (triPairs > kMaxNonProxyTriPairs) {
				scMode = 0u;
				static std::unordered_set<const void*> loggedScSkip;
				if (loggedScSkip.insert(&topo).second) {
					logger::warn("[ClothSimulation] Disabled Point-Triangle self-collision on high-poly non-proxy '{}' ({} particles x {} tris = {}M pairs); enable Proxy Mesh for Point-Triangle self-collision",
						geom->name.c_str(), topo.activeSimCount, topo.clothTriangleCount, triPairs / 1'000'000ull);
				}
			}
		}
		if (scMode == 1u && !topo.selfColDataBuffer)
			scMode = 0u;

		item.selfColMode = scMode;
		fd.ClothSelfColParams = float4(scThk, scFric, scStiff, topo.selfColCellSize);
		fd.ClothSelfColCounts[0] = scMode;
		fd.ClothSelfColCounts[1] = topo.clothTriangleCount;
		fd.ClothSelfColCounts[2] = (scMode == 1u) ? 2u : 1u;
		fd.ClothSelfColCounts[3] = 0u;
		fd.OutputSlice[0] = inst.arenaOffset;
		fd.OutputSlice[1] = (scMode == 2u) ? scratchOffset : 0u;
		if (scMode == 2u) {
			scratchOffset += topo.activeSimCount;
			packet->requiredScratchParticles = scratchOffset;
		}

		if (resetSim)
			std::memcpy(inst.prevRootToWorld, curRootRows, sizeof(curRootRows));
		else
			std::memcpy(inst.prevRootToWorld, inst.curRootToWorld, sizeof(curRootRows));
		std::memcpy(inst.curRootToWorld, curRootRows, sizeof(curRootRows));
		inst.prevRootWorld = rootWorld;
		inst.hasPrevFrame = true;

		for (const auto& mem : inst.members) {
			if (mem.dclfSlot == UINT32_MAX)
				continue;
			SliceRow row{};
			std::memcpy(row.RootToWorld, inst.curRootToWorld, sizeof(row.RootToWorld));
			std::memcpy(row.PrevRootToWorld, inst.prevRootToWorld, sizeof(row.PrevRootToWorld));
			row.VertexOffset = inst.arenaOffset + mem.vertexOffset;
			row.VertexCount = mem.vertexCount;
			row.BlendScale = inst.currentBlendScale;
			row.InterpAlpha = 1.0f;
			row.PrevInterpAlpha = 0.0f;
			a_outSliceUpdates.push_back({ mem.dclfSlot, row, isPlayer });
		}

		const bool canUseFused = !debugForceLegacySolver &&
		                         topo.activeSimCount <= kFusedMaxParticles &&
		                         topo.stretchConstraintBuffer != nullptr &&
		                         topo.bendConstraintBuffer != nullptr &&
		                         topo.stretchBatchBuffer != nullptr &&
		                         topo.bendBatchBuffer != nullptr;
		item.useFused = canUseFused;
		lastTotalActiveParticles += topo.activeSimCount;
		lastTotalConstraints += topo.stretchConstraintCount + topo.bendConstraintCount;
		lastTotalFinalizeVerts += useCompact ? topo.activeRenderVertexCount : topo.renderVertexCount;
		const uint32_t solverDispatches = canUseFused ? 1u : (1u + substeps * (2u + static_cast<uint32_t>(topo.stretchBatches.size()) + static_cast<uint32_t>(topo.bendBatches.size())));
		lastDispatchCount += solverDispatches + (scMode == 2u ? 4u : 0u) + (topo.usedProxyMesh ? 1u : 0u) + 1u;

		packet->items.push_back(std::move(item));
		inst.simulatedThisFrame = true;
		++lastSimulatedCount;
	}

	debugResetRequested = false;
	static bool loggedSuppressed = false;
	if (!candidates.empty() && lastSimulatedCount == 0 && !loggedSuppressed) {
		loggedSuppressed = true;
		logger::info("[ClothSimulation] {} candidates present but 0 simulated (eye=({:.1f},{:.1f},{:.1f}), nearest={:.1f}u, maxDist={:.1f}u, paused={}, dt={:.4f})",
			candidates.size(), eyePos.x, eyePos.y, eyePos.z, candidates.front().dist, settings.MaxDistance, paused, frameDt);
	} else if (lastSimulatedCount > 0) {
		loggedSuppressed = false;
	}
	if (overlayVisible) {
		auto snap = std::make_shared<DebugOverlaySnapshot>();
		snap->instances.reserve(uniqueInstances.size());
		for (const auto& instPtr : uniqueInstances) {
			const auto& inst = *instPtr;
			if (!inst.simulatedThisFrame || !inst.topology)
				continue;
			DebugOverlayInstance di{};
			di.topology = inst.topology;
			const auto* primaryGeom = !inst.members.empty() ? inst.members.front().geometry.get() : nullptr;
			const auto* skin = primaryGeom ? primaryGeom->GetGeometryRuntimeData().skinInstance.get() : nullptr;
			di.actorKey = (skin && skin->rootParent) ? static_cast<const void*>(skin->rootParent) : static_cast<const void*>(primaryGeom);
			di.rootWorld = inst.curRootWorld;
			di.debugPetticoatActive = inst.debugPetticoatActive;
			std::memcpy(di.debugPetticoatCapsules, inst.debugPetticoatCapsules, sizeof(di.debugPetticoatCapsules));
			di.debugColliders = inst.debugColliders;
			di.debugCollisionMargin = inst.debugCollisionMargin;
			di.debugWindWorld = inst.debugWindWorld;
			di.debugWindGust = inst.debugWindGust;
			di.debugParticles = inst.debugParticles;
			for (const auto& mem : inst.members) {
				if (mem.geometry && mem.meshKeyHash != 0) {
					const auto& wb = mem.geometry->worldBound;
					di.highlights.push_back({ mem.meshKeyHash, wb.center, wb.radius });
				}
			}
			snap->instances.push_back(std::move(di));
		}
		std::scoped_lock lock(debugSnapshotMutex);
		debugSnapshot = std::move(snap);
	} else {
		std::scoped_lock lock(debugSnapshotMutex);
		debugSnapshot.reset();
	}
	return packet->items.empty() ? nullptr : packet;
}

void ClothSimulation::LogPerformanceReport() const
{
	const float culledPct = lastRawCapsuleChecks > 0 ? (100.0f * static_cast<float>(lastRawCapsuleChecks - lastKeptCapsuleChecks) / static_cast<float>(lastRawCapsuleChecks)) : 0.0f;
	logger::info("[ClothSimulation][Perf] ORG XPBD (Fused/Multi) | Instances: {}/{} | Dispatches/frame: {} | Particles: {} | Constraints: {} | Finalize verts: {} | Capsules: {}/{} ({:.0f}% culled)",
		lastSimulatedCount, settings.MaxSimulatedInstances, lastDispatchCount,
		lastTotalActiveParticles, lastTotalConstraints, lastTotalFinalizeVerts,
		lastKeptCapsuleChecks, lastRawCapsuleChecks, culledPct);
}

#undef I18N_KEY_PREFIX
