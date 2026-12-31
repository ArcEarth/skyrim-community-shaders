#include "ClothSimulation.h"

#include "ClothSimulation/ClothMeshConfig.h"
#include "ClothSimulation/ClothWorldInteraction.h"
#include "Globals.h"
#include "Menu.h"
#include "I18n/I18n.h"
#include "Profiler.h"
#include "State.h"
#include "Utils/D3D.h"
#include "Utils/Game.h"
#include "Utils/Serialize.h"
#include "Wind.h"

#include <DirectXPackedVector.h>
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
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
	constexpr uint32_t kInitialBoneCapacity = 512;
	constexpr uint32_t kFusedMaxParticles = 1024;
	constexpr float kInstanceEvictSeconds = 2.5f;
	constexpr float kTeleportResetDistSq = 256.0f * 256.0f;
	constexpr float kBoundRadiusPadding = 72.0f;
	constexpr float kSkyrimGravityUnits = 686.7f;  // ~9.81 m/s^2 at ~70 Skyrim units per meter
	constexpr float kMaxInertiaStepUnits = 12.0f;
	constexpr float kMaxClothSpeedUnits = 900.0f;

	constexpr std::string_view kProfCpuSetup = "ClothSimulation::CPU Setup";
	constexpr std::string_view kProfXpbdSolver = "ClothSimulation::XPBD Solver";
	constexpr std::string_view kProfFinalize = "ClothSimulation::FinalizeTBN";

	void PackNiTransform3x4(const RE::NiTransform& a_xform, float4 a_outRows[3])
	{
		const float s = a_xform.scale;
		const auto& r = a_xform.rotate.entry;
		const auto& t = a_xform.translate;
		a_outRows[0] = { s * r[0][0], s * r[0][1], s * r[0][2], t.x };
		a_outRows[1] = { s * r[1][0], s * r[1][1], s * r[1][2], t.y };
		a_outRows[2] = { s * r[2][0], s * r[2][1], s * r[2][2], t.z };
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

struct ClothSimulation::Hooks
{
	struct BSLightingShader_SetupGeometry
	{
		static void thunk(RE::BSShader* a_this, RE::BSRenderPass* a_pass, uint32_t a_renderFlags)
		{
			func(a_this, a_pass, a_renderFlags);
			globals::features::clothSimulation.BeginDraw(a_pass);
		}
		static inline REL::Relocation<decltype(thunk)> func;
	};

	struct BSLightingShader_RestoreGeometry
	{
		static void thunk(RE::BSShader* a_this, RE::BSRenderPass* a_pass, uint32_t a_renderFlags)
		{
			globals::features::clothSimulation.EndDraw();
			func(a_this, a_pass, a_renderFlags);
		}
		static inline REL::Relocation<decltype(thunk)> func;
	};

	struct BSUtilityShader_SetupGeometry
	{
		static void thunk(RE::BSShader* a_this, RE::BSRenderPass* a_pass, uint32_t a_renderFlags)
		{
			func(a_this, a_pass, a_renderFlags);
			globals::features::clothSimulation.BeginDraw(a_pass);
		}
		static inline REL::Relocation<decltype(thunk)> func;
	};

	struct BSUtilityShader_RestoreGeometry
	{
		static void thunk(RE::BSShader* a_this, RE::BSRenderPass* a_pass, uint32_t a_renderFlags)
		{
			globals::features::clothSimulation.EndDraw();
			func(a_this, a_pass, a_renderFlags);
		}
		static inline REL::Relocation<decltype(thunk)> func;
	};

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
		stl::write_vfunc<0x6, BSLightingShader_SetupGeometry>(RE::VTABLE_BSLightingShader[0]);
		stl::write_vfunc<0x7, BSLightingShader_RestoreGeometry>(RE::VTABLE_BSLightingShader[0]);
		stl::write_vfunc<0x6, BSUtilityShader_SetupGeometry>(RE::VTABLE_BSUtilityShader[0]);
		stl::write_vfunc<0x7, BSUtilityShader_RestoreGeometry>(RE::VTABLE_BSUtilityShader[0]);
		if (REL::Module::IsVR()) {
			stl::write_vfunc<0xA3, Explosion_Initialize>(RE::VTABLE_Explosion[0]);
		} else {
			stl::write_vfunc<0xA2, Explosion_Initialize>(RE::VTABLE_Explosion[0]);
		}
		logger::info("[ClothSimulation] Installed hooks - BSLightingShader, BSUtilityShader, and Explosion::Initialize");
	}
};

void ClothSimulation::DrawSettings()
{
	ImGui::Checkbox(T(TKEY("enabled"), "Enable Cloth Simulation"), &settings.Enabled);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("enabled_tooltip"), "Enables GPU-driven XPBD cloth simulation on compatible equipped meshes."));
	}

	if (ImGui::Checkbox(T(TKEY("auto_harvest"), "Auto-Harvest Unconfigured Cloth Bones"), &settings.AutoHarvestClothBones)) {
		rejectedGeometries.clear();
	}
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("auto_harvest_tooltip"), "Automatically simulate unconfigured outfits with skirt/cape/cloak bones in addition to Data/ClothSimulation/Equipment rules."));
	}

	if (ImGui::Checkbox(T(TKEY("import_smp"), "Runtime Import HDT-SMP Cloths"), &settings.ImportSmpCloths)) {
		smpHandoff.SetTakeoverEnabled(settings.ImportSmpCloths && settings.DisableSmpOnTakeover);
		if (!settings.ImportSmpCloths)
			smpHandoff.RestoreAllSmpPhysics();
		ClearInstances();
		rejectedGeometries.clear();
	}
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("import_smp_tooltip"), "Automatically reads HDT-SMP XML physics definitions on equipped outfits, caches extracted JSON profiles to Data/ClothSimulation/Cache/SMP/, and runs them on the GPU XPBD solver."));
	}

	if (ImGui::Checkbox(T(TKEY("disable_smp_cpu"), "Disable FSMP CPU Physics on Takeover"), &settings.DisableSmpOnTakeover)) {
		smpHandoff.SetTakeoverEnabled(settings.ImportSmpCloths && settings.DisableSmpOnTakeover);
		if (!settings.DisableSmpOnTakeover)
			smpHandoff.RestoreAllSmpPhysics();
		rejectedGeometries.clear();
	}
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("disable_smp_cpu_tooltip"), "Automatically pauses hdtSMP64.dll CPU simulation for cloth meshes taken over by CS Cloth Simulation (via FSMP v2 IMeshOwner or DynamicHDT fallback) to prevent double-simulation."));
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
		ClearInstances();
		topologyCache.clear();
		rejectedGeometries.clear();
	}
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("enable_proxy_mesh_tooltip"), "Automatically builds a coarse edge-collapsed simulation cage for high-poly cloth meshes (>896 particles) so they run on the fast Fused LDS solver while reconstructing full-detail pleats and TBN on the GPU."));
	}
	if (settings.EnableProxyMesh) {
		int targetProxy = static_cast<int>(settings.ProxyTargetParticles);
		ImGui::SliderInt(T(TKEY("proxy_target_particles"), "Proxy Target Particles"), &targetProxy, 256, 960);
		settings.ProxyTargetParticles = static_cast<uint32_t>(std::clamp(targetProxy, 256, 960));
		if (ImGui::IsItemDeactivatedAfterEdit()) {
			ClearInstances();
			topologyCache.clear();
			rejectedGeometries.clear();
		}
	}
	if (ImGui::Checkbox(T(TKEY("merge_split_parts"), "Merge Split Equipment Parts"), &settings.MergeSplitEquipmentParts)) {
		ClearInstances();
		topologyCache.clear();
		rejectedGeometries.clear();
	}
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("merge_split_parts_tooltip"), "Automatically merges spatially overlapping sibling cloth shapes from the same outfit (e.g. split skirt panels) into one continuous simulation with welded seams."));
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
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("seam_collision_fade_tooltip"), "Smoothly ramps collision margin and overfit radius (>1.0) from 0 at pinned seams to 100% at this geodesic distance, preventing seam ballooning."));
	}
	ImGui::Checkbox(T(TKEY("cull_colliders_per_cloth"), "Cull Colliders Per-Cloth"), &settings.CullCollidersPerCloth);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("cull_colliders_per_cloth_tooltip"), "Skips body/gear capsules whose sphere cannot reach a cloth's live skinned bounding box + max tether reach (exact zero-false-negative CPU culling)."));
	}
	ImGui::Checkbox(T(TKEY("collide_equipped_gear"), "Collide With Equipped Gear"), &settings.CollideWithEquippedGear);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("collide_equipped_gear_tooltip"), "Activates dynamic colliders on sheathed back weapons, shields, quivers, hip swords, and daggers when attached and visible."));
	}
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
				if (ImGui::SliderFloat(kGroupNames[g], &rig->groupScales[g], 0.50f, 1.60f, "%.2f", ImGuiSliderFlags_AlwaysClamp)) {
					rigDirty = true;
				}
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
					if (!isSphere) {
						if (ImGui::DragFloat("Radius B", &cap.radiusB, 0.05f, 0.5f, 30.0f, "%.2f"))
							rigDirty = true;
					}
					if (ImGui::DragFloat3("Offset A", &cap.offsetA.x, 0.05f, -30.0f, 30.0f, "%.2f"))
						rigDirty = true;
					if (!isSphere) {
						if (ImGui::DragFloat3("Offset B", &cap.offsetB.x, 0.05f, -30.0f, 30.0f, "%.2f"))
							rigDirty = true;
					}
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
			if (ImGui::Button(T(TKEY("collider_editor_save"), "Save Collider Overrides"))) {
				configRegistry.SaveColliderOverrides();
			}
			ImGui::SameLine();
			if (ImGui::Button(T(TKEY("collider_editor_reset_all"), "Reset All to Default"))) {
				configRegistry.ResetColliderRigOverrides(settings.ColliderRigPreset);
				rigDirty = true;
			}
			if (rigDirty) {
				SyncLiveColliderRigParams(rig->name);
			}
		}
		ImGui::TreePop();
	}
	ImGui::Checkbox(T(TKEY("substepped_inertia"), "Substepped Inertia"), &settings.SubsteppedInertia);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("substepped_inertia_tooltip"), "Distributes local-space movement inertia smoothly across substeps (capped at 2u/substep) instead of a single frame-start jump."));
	}
	ImGui::Checkbox(T(TKEY("anti_tunneling_collision"), "Torso Anti-Tunneling (Experimental)"), &settings.AntiTunnelingCollision);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("anti_tunneling_collision_tooltip"), "Enables deep-penetration rest-side bias and swept midpoint checks on torso capsules only. Leave off for the smoothest drape."));
	}
	ImGui::Checkbox(T(TKEY("opposite_side_trap_unwind"), "Opposite-Side Trap Unwind (Experimental)"), &settings.OppositeSideTrapUnwind);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("opposite_side_trap_unwind_tooltip"), "Gently and velocity-neutrally rotates skirt vertices trapped on the opposite side of the pelvis back toward their rest side."));
	}
	ImGui::Checkbox(T(TKEY("enable_self_collision"), "Enable Self-Collision"), &settings.EnableSelfCollision);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("enable_self_collision_tooltip"), "Enables UE Chaos-style self-collision configured per mesh (Point-Point fast LDS or Point-Triangle multi-workgroup)."));
	}
	if (settings.EnableSelfCollision) {
		ImGui::SameLine();
		ImGui::Checkbox(T(TKEY("self_collision_player_only"), "Player Only"), &settings.SelfCollisionPlayerOnly);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("self_collision_player_only_tooltip"), "Restricts self-collision to the player's garments for maximum FPS in dense NPC crowds."));
		}
	}

	ImGui::SeparatorText(T(TKEY("world_interaction_section"), "World & Actor Interaction"));
	ImGui::Checkbox(T(TKEY("collide_nearby_actors"), "Collide With Nearby Actors & Mounts"), &settings.CollideWithNearbyActors);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("collide_nearby_actors_tooltip"), "Adds torso/shoulder/arm/weapon capsules from the closest 2 NPCs within 160 units and horseback/mount body capsules when riding."));
	}
	ImGui::Checkbox(T(TKEY("collide_environment"), "Collide With Environment (Havok)"), &settings.CollideWithEnvironment);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("collide_environment_tooltip"), "Casts cheap Havok probes for sloped ground, sitting furniture seats/backrests, and nearby walls or pillars."));
	}
	ImGui::Checkbox(T(TKEY("enable_water_interaction"), "Enable Water Buoyancy & Drag"), &settings.EnableWaterInteraction);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("enable_water_interaction_tooltip"), "Applies upward buoyancy, heavy fluid drag, and gentle underwater currents to cloth vertices submerged below the water surface."));
	}
	ImGui::Checkbox(T(TKEY("enable_gameplay_forces"), "React to Explosions & Shouts"), &settings.EnableGameplayForces);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("enable_gameplay_forces_tooltip"), "Reacts to radial explosions (Fireball, Runes) and directional shout/spell streams (Unrelenting Force, Fire Breath, Flames)."));
	}
	ImGui::Checkbox(T(TKEY("enable_wetness_physics"), "Wetness Physics (Rain & Water Weight)"), &settings.EnableWetnessPhysics);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("enable_wetness_physics_tooltip"), "Integrates with CS Wetness Effects and water immersion: damp/soaked cloth grows heavier, more damped, less windy, softer, and slightly clingier."));
	}

	ImGui::SeparatorText(T(TKEY("solver_section"), "Material Override"));
	ImGui::Checkbox(T(TKEY("override_materials"), "Override Equipment Material Presets"), &settings.OverrideMaterialPresets);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("override_materials_tooltip"), "When off, each outfit uses its assigned JSON material preset (wool_cape, linen, silk, leather). Enable to tune all cloths live with the sliders below."));
	}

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
	if (settings.BendCompliance > 0.002f) {
		settings.BendCompliance = std::clamp(settings.BendCompliance * 0.003f, 0.000002f, 0.002f);
	}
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
	LARGE_INTEGER freq{};
	if (QueryPerformanceFrequency(&freq) && freq.QuadPart > 0)
		qpcTicksToMs = 1000.0 / static_cast<double>(freq.QuadPart);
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
	drawOffCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<DrawCB>(), "ClothSimulation::DrawOffCB");
	simFrameCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<SimFrameCB>(), "ClothSimulation::SimFrameCB");
	substepCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<SubstepCB>(), "ClothSimulation::SubstepCB");

	DrawCB offData{};
	offData.BlendScale = 0.0f;
	drawOffCB->Update(offData);

	boneBufferCapacity = kInitialBoneCapacity;
	D3D11_BUFFER_DESC desc = StructuredBufferDesc<float4>(static_cast<uint64_t>(boneBufferCapacity) * 3, false, true);
	curBonesBuffer = std::make_unique<Buffer>(desc, nullptr, "ClothSimulation::CurBones");
	D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
	srvDesc.Format = DXGI_FORMAT_UNKNOWN;
	srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
	srvDesc.Buffer.FirstElement = 0;
	srvDesc.Buffer.NumElements = boneBufferCapacity * 3;
	curBonesBuffer->CreateSRV(srvDesc);
}

void ClothSimulation::EnsureBoneBufferCapacity(uint32_t a_requiredFloat4s)
{
	const uint32_t requiredBones = (a_requiredFloat4s + 2u) / 3u;
	if (requiredBones <= boneBufferCapacity)
		return;

	boneBufferCapacity = std::max(requiredBones, boneBufferCapacity * 2u);
	D3D11_BUFFER_DESC desc = StructuredBufferDesc<float4>(static_cast<uint64_t>(boneBufferCapacity) * 3, false, true);
	curBonesBuffer = std::make_unique<Buffer>(desc, nullptr, "ClothSimulation::CurBones");
	D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
	srvDesc.Format = DXGI_FORMAT_UNKNOWN;
	srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
	srvDesc.Buffer.FirstElement = 0;
	srvDesc.Buffer.NumElements = boneBufferCapacity * 3;
	curBonesBuffer->CreateSRV(srvDesc);
}

void ClothSimulation::EnsureSelfColScratchCapacity(uint32_t a_requiredParticles)
{
	if (a_requiredParticles <= selfColScratchCapacity && selfColScratchBuffer)
		return;

	selfColScratchCapacity = std::max({ a_requiredParticles, selfColScratchCapacity * 2u, 1024u });
	D3D11_BUFFER_DESC desc = StructuredBufferDesc<SelfColScratchGPU>(selfColScratchCapacity, true, false);
	selfColScratchBuffer = std::make_unique<Buffer>(desc, nullptr, "ClothSimulation::SelfColScratch");
	D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
	srvDesc.Format = DXGI_FORMAT_UNKNOWN;
	srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
	srvDesc.Buffer.FirstElement = 0;
	srvDesc.Buffer.NumElements = selfColScratchCapacity;
	selfColScratchBuffer->CreateSRV(srvDesc);
	D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
	uavDesc.Format = DXGI_FORMAT_UNKNOWN;
	uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
	uavDesc.Buffer.FirstElement = 0;
	uavDesc.Buffer.NumElements = selfColScratchCapacity;
	selfColScratchBuffer->CreateUAV(uavDesc);
}

void ClothSimulation::ClearShaderCache()
{
	simulateFusedCS = nullptr;
	selfCollideTriCS = nullptr;
	selfCollideApplyCS = nullptr;
	skinTargetCS = nullptr;
	predictCS = nullptr;
	solveConstraintsCS = nullptr;
	collideCS = nullptr;
	proxyNormalsCS = nullptr;
	finalizeCS = nullptr;
}

void ClothSimulation::Reset()
{
	lastBeginDrawMs = static_cast<float>(beginDrawAccumMs);
	beginDrawAccumMs = 0.0;

	const bool paused = globals::game::ui && globals::game::ui->GameIsPaused();
	frameDt = paused ? 0.0f : std::clamp(RE::GetSecondsSinceLastFrame(), 0.0f, 0.05f);
	prevSimTime = simTime;
	simTime += frameDt;

	simActiveThisFrame = settings.Enabled && !globals::state->isMapMenuOpen && !globals::state->isLoadingMenuOpen;
	ClothSim::MeshConfig::OnFrame();
	currentDrawCB = nullptr;
	currentDrawSRV = nullptr;
	boundDrawCB = nullptr;
	boundDrawSRV = nullptr;
	lastDrawHitCount = 0;

	if (debugTrackPerformance && globals::profiler)
		globals::profiler->KeepActive(4);

	if (globals::state->frameCount % 600 == 0)
		rejectedGeometries.clear();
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

void ClothSimulation::OnSceneTransitionReset(bool a_opening)
{
	if (a_opening) {
		ClothSim::ResetWorldInteractionState();
		ClothSim::MeshConfig::ClearCaches();
		ClearInstances();
		rejectedGeometries.clear();
	}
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

	for (auto& [root, resolved] : actorColliderRigs) {
		applyToResolved(resolved);
	}
	for (auto& instPtr : uniqueInstances) {
		if (instPtr)
			applyToResolved(instPtr->resolvedColliders);
	}
}

void ClothSimulation::ClearInstances()
{
	activeInstances.clear();
	uniqueInstances.clear();
	actorColliderRigs.clear();
	preparedSims.clear();
	currentDrawCB = nullptr;
	currentDrawSRV = nullptr;
	boundDrawCB = nullptr;
	boundDrawSRV = nullptr;
	lastSimulatedCount = 0;
	lastCapsuleCount = 0;
	lastDispatchCount = 0;
	lastTotalActiveParticles = 0;
	lastTotalConstraints = 0;
	lastTotalFinalizeVerts = 0;
}

bool ClothSimulation::EnsureComputeShaders()
{
	auto compileIfMissing = [](winrt::com_ptr<ID3D11ComputeShader>& a_target, const wchar_t* a_path) {
		if (!a_target) {
			a_target.attach(static_cast<ID3D11ComputeShader*>(Util::CompileShader(a_path, {}, "cs_5_0")));
		}
		return a_target != nullptr;
	};

	const bool legacyOk = compileIfMissing(skinTargetCS, L"Data\\Shaders\\ClothSimulation\\ClothSkinTargetCS.hlsl") &&
	                      compileIfMissing(predictCS, L"Data\\Shaders\\ClothSimulation\\ClothPredictCS.hlsl") &&
	                      compileIfMissing(solveConstraintsCS, L"Data\\Shaders\\ClothSimulation\\ClothSolveConstraintsCS.hlsl") &&
	                      compileIfMissing(collideCS, L"Data\\Shaders\\ClothSimulation\\ClothCollideCS.hlsl") &&
	                      compileIfMissing(finalizeCS, L"Data\\Shaders\\ClothSimulation\\ClothFinalizeCS.hlsl");
	// Optional fused LDS solver, multi-workgroup Point-Triangle self-collision, & smooth proxy frame builder
	compileIfMissing(simulateFusedCS, L"Data\\Shaders\\ClothSimulation\\ClothSimulateFusedCS.hlsl");
	compileIfMissing(selfCollideTriCS, L"Data\\Shaders\\ClothSimulation\\ClothSelfCollideTriCS.hlsl");
	compileIfMissing(selfCollideApplyCS, L"Data\\Shaders\\ClothSimulation\\ClothSelfCollideApplyCS.hlsl");
	compileIfMissing(proxyNormalsCS, L"Data\\Shaders\\ClothSimulation\\ClothProxyNormalsCS.hlsl");
	return legacyOk;
}

void ClothSimulation::RegisterOrTouchInstance(RE::BSRenderPass* a_pass)
{
	auto* geom = a_pass->geometry;
	const float now = globals::state->timer;

	if (auto it = activeInstances.find(geom); it != activeInstances.end()) {
		it->second.inst->lastSeenTime = now;
		return;
	}

	if (rejectedGeometries.contains(geom))
		return;

	const auto meshOv = ClothSim::MeshConfig::Lookup(geom);
	if (meshOv.kind == ClothSim::MeshConfig::LookupKind::Disabled) {
		rejectedGeometries.insert(geom);
		return;
	}

	ClothSim::ResolvedClothConfig resolvedCfg{};
	const bool resolvedAuto = configRegistry.ResolveForRenderPass(a_pass, settings.ImportSmpCloths, settings.AutoHarvestClothBones, settings.ColliderRigPreset, settings.EnableProxyMesh, settings.ProxyTargetParticles, resolvedCfg);
	if (!resolvedAuto && !meshOv.pinSetup.enabled) {
		rejectedGeometries.insert(geom);
		return;
	}

	if (!resolvedAuto && meshOv.pinSetup.enabled) {
		resolvedCfg.ruleName = std::string("Custom Pin (") + (geom->name.empty() ? "mesh" : geom->name.c_str()) + ")";
		if (meshOv.kind == ClothSim::MeshConfig::LookupKind::Params) {
			resolvedCfg.material = meshOv.params;
		} else if (const auto* m = configRegistry.GetMaterial("wool_cape")) {
			resolvedCfg.material = *m;
		}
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

	// Discover spatially overlapping sibling cloth parts sharing the same parent NiNode & config (e.g. COCO Bride skirtout1..4 + sout1..2)
	std::vector<RE::BSGeometry*> groupGeoms;
	groupGeoms.push_back(geom);
	if (settings.MergeSplitEquipmentParts && geom->parent && !meshOv.pinSetup.enabled && meshOv.allowSiblingMerge) {
		auto* leaderSkin = geom->GetGeometryRuntimeData().skinInstance.get();
		const RE::NiAVObject* leaderRoot = leaderSkin ? leaderSkin->rootParent : nullptr;
		const std::string leaderNif = ClothSim::MeshConfig::Describe(geom).nifPath;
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
					if (st == 0) st = vd.GetSize();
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
								px = f[0]; py = f[1]; pz = f[2];
							}
							b.minX = std::min(b.minX, px); b.maxX = std::max(b.maxX, px);
							b.minY = std::min(b.minY, py); b.maxY = std::max(b.maxY, py);
							b.minZ = std::min(b.minZ, pz); b.maxZ = std::max(b.maxZ, pz);
						}
						hasRaw = true;
					}
				}
			}
			if (!hasRaw) {
				const auto& wb = g->worldBound;
				const float r = std::max(wb.radius, 1.0f);
				b.minX = wb.center.x - r; b.maxX = wb.center.x + r;
				b.minY = wb.center.y - r; b.maxY = wb.center.y + r;
				b.minZ = wb.center.z - r; b.maxZ = wb.center.z + r;
			}
			return b;
		};

		std::vector<CandBounds> cands;
		cands.push_back(computeGeomBounds(geom));

		for (auto& child : geom->parent->GetChildren()) {
			auto* sib = child ? child->AsGeometry() : nullptr;
			if (!sib || sib == geom)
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
			// Keep only siblings connected to cands[0] via AABB overlap (6.0u pad)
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
			rejectedGeometries.insert(geom);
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
		topology = ClothSim::BuildTopologyFromGeometries(groupGeoms, globals::d3d::context, resolvedCfg);
		if (!topology) {
			rejectedGeometries.insert(geom);
			return;
		}
		topologyCache.emplace(cacheKey, topology);
	}

	auto instPtr = std::make_shared<ActiveInstance>();
	auto& inst = *instPtr;
	inst.topology = std::move(topology);
	inst.baseMaterial = resolvedCfg.material;
	if (meshOv.kind == ClothSim::MeshConfig::LookupKind::Params) {
		resolvedCfg.material = meshOv.params;
	}
	inst.config = std::move(resolvedCfg);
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
		mem.drawCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<DrawCB>(), "ClothSimulation::InstanceDrawCB");
		auto& bound = mg->GetModelData().modelBound;
		bound.radius += kBoundRadiusPadding;
	}
	inst.boundPadded = true;

	RE::BSGeometry* primaryGeom = inst.members.front().geometry.get();
	if (auto* skin = primaryGeom->GetGeometryRuntimeData().skinInstance.get()) {
		const auto* rigDef = configRegistry.GetColliderRig(inst.config.colliderRigName);
		ClothSim::ResolveBodyColliderRig(primaryGeom, skin, rigDef, inst.resolvedColliders);
	}

	// Dynamic per-instance XPBD particle state buffer (only active sim vertices!)
	{
		D3D11_BUFFER_DESC pDesc = StructuredBufferDesc<ClothSim::SimParticleStateGPU>(inst.topology->activeSimCount, true, false);
		inst.particleStateBuffer = std::make_unique<Buffer>(pDesc, nullptr, "ClothSimulation::ParticleState");
		D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
		srvDesc.Format = DXGI_FORMAT_UNKNOWN;
		srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
		srvDesc.Buffer.FirstElement = 0;
		srvDesc.Buffer.NumElements = inst.topology->activeSimCount;
		inst.particleStateBuffer->CreateSRV(srvDesc);
		D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
		uavDesc.Format = DXGI_FORMAT_UNKNOWN;
		uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
		uavDesc.Buffer.FirstElement = 0;
		uavDesc.Buffer.NumElements = inst.topology->activeSimCount;
		inst.particleStateBuffer->CreateUAV(uavDesc);
	}

	// Render-vertex output buffer read by Lighting.hlsl & Utility.hlsl VS.
	// Zero-initialized once at creation so rigid vertices remain PosLocal.w = 0 forever under compact FinalizeCS.
	{
		std::vector<ClothSim::OutputVertexGPU> zeroInit(inst.topology->renderVertexCount);
		D3D11_BUFFER_DESC outDesc = StructuredBufferDesc<ClothSim::OutputVertexGPU>(inst.topology->renderVertexCount, true, false);
		D3D11_SUBRESOURCE_DATA initData{};
		initData.pSysMem = zeroInit.data();
		inst.outputBuffer = std::make_unique<Buffer>(outDesc, &initData, "ClothSimulation::OutputVertices");
		D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
		srvDesc.Format = DXGI_FORMAT_UNKNOWN;
		srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
		srvDesc.Buffer.FirstElement = 0;
		srvDesc.Buffer.NumElements = inst.topology->renderVertexCount;
		inst.outputBuffer->CreateSRV(srvDesc);
		D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
		uavDesc.Format = DXGI_FORMAT_UNKNOWN;
		uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
		uavDesc.Buffer.FirstElement = 0;
		uavDesc.Buffer.NumElements = inst.topology->renderVertexCount;
		inst.outputBuffer->CreateUAV(uavDesc);
	}

	if (inst.topology->usedProxyMesh) {
		D3D11_BUFFER_DESC pfDesc = StructuredBufferDesc<ClothSim::ProxyVertexFrameGPU>(inst.topology->activeSimCount, true, false);
		inst.proxyFrameBuffer = std::make_unique<Buffer>(pfDesc, nullptr, "ClothSimulation::ProxyFrames");
		D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
		srvDesc.Format = DXGI_FORMAT_UNKNOWN;
		srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
		srvDesc.Buffer.FirstElement = 0;
		srvDesc.Buffer.NumElements = inst.topology->activeSimCount;
		inst.proxyFrameBuffer->CreateSRV(srvDesc);
		D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
		uavDesc.Format = DXGI_FORMAT_UNKNOWN;
		uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
		uavDesc.Buffer.FirstElement = 0;
		uavDesc.Buffer.NumElements = inst.topology->activeSimCount;
		inst.proxyFrameBuffer->CreateUAV(uavDesc);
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
	logger::info("[ClothSimulation] Registered active cloth instance {:X} ('{}', {} parts, rule='{}', mat='{}', {} active sim)",
		reinterpret_cast<std::uintptr_t>(primaryGeom), primaryGeom->name.c_str(), inst.members.size(),
		inst.config.ruleName, inst.config.material.name, inst.topology->activeSimCount);
}

void ClothSimulation::ReadbackDebugParticles(ActiveInstance& a_instance, ID3D11DeviceContext* a_context)
{
	if (!a_instance.particleStateBuffer || !a_instance.topology || !globals::d3d::device)
		return;

	const uint32_t count = a_instance.topology->activeSimCount;
	const uint32_t byteSize = count * sizeof(ClothSim::SimParticleStateGPU);
	if (count == 0)
		return;

	if (!a_instance.debugReadbackBuffer) {
		D3D11_BUFFER_DESC desc{};
		desc.ByteWidth = byteSize;
		desc.Usage = D3D11_USAGE_STAGING;
		desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
		if (FAILED(globals::d3d::device->CreateBuffer(&desc, nullptr, a_instance.debugReadbackBuffer.put())))
			return;
		Util::SetResourceName(a_instance.debugReadbackBuffer.get(), "ClothSimulation::DebugParticleReadback");
	}

	a_context->CopyResource(a_instance.debugReadbackBuffer.get(), a_instance.particleStateBuffer->resource.get());

	D3D11_MAPPED_SUBRESOURCE mapped{};
	if (SUCCEEDED(a_context->Map(a_instance.debugReadbackBuffer.get(), 0, D3D11_MAP_READ, 0, &mapped))) {
		a_instance.debugParticles.resize(count);
		std::memcpy(a_instance.debugParticles.data(), mapped.pData, byteSize);
		a_context->Unmap(a_instance.debugReadbackBuffer.get(), 0);
	}
}

void ClothSimulation::PreShadowMaps()
{
	lastSimulatedCount = 0;
	lastDispatchCount = 0;
	lastCapsuleCount = 0;
	lastRawCapsuleChecks = 0;
	lastKeptCapsuleChecks = 0;
	lastTotalActiveParticles = 0;
	lastTotalConstraints = 0;
	lastTotalFinalizeVerts = 0;

	const bool profileActive = globals::profiler && globals::profiler->IsActive();
	if (!simActiveThisFrame || activeInstances.empty()) {
		if (profileActive) {
			globals::profiler->MarkPassSkipped(kProfCpuSetup);
			globals::profiler->MarkPassSkipped(kProfXpbdSolver);
			globals::profiler->MarkPassSkipped(kProfFinalize);
		}
		return;
	}

	auto* context = globals::d3d::context;
	if (!context || !curBonesBuffer || !EnsureComputeShaders())
		return;

	// Ensure VS t122 is unbound before FinalizeCS writes via UAV (t121 is reserved by ExtendedTranslucency)
	ID3D11ShaderResourceView* nullVsSrv[1] = { nullptr };
	context->VSSetShaderResources(122, 1, nullVsSrv);
	boundDrawSRV = nullptr;

	// Live hot-reload of per-mesh overrides / presets when changed in ClothMeshConfig UI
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
					if (mem.geometry)
						activeInstances.erase(mem.geometry.get());
				}
				it = uniqueInstances.erase(it);
				continue;
			}
			ai.config.material = appliedMat;
			++it;
		}
	}

	// =========================================================================
	// Phase 1: Batched CPU Setup (sort, budget, single bone palette upload, cached capsule eval)
	// =========================================================================
	if (profileActive)
		globals::profiler->BeginPass(kProfCpuSetup);

	const float now = globals::state->timer;
	const RE::NiPoint3 eyePos = Util::GetEyePosition();

	// Update timed explosions, active shout/projectile jets, and weather wetness once per frame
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
				if (mem.geometry)
					activeInstances.erase(mem.geometry.get());
			}
			it = uniqueInstances.erase(it);
			continue;
		}
		const auto* skin = primaryGeom->GetGeometryRuntimeData().skinInstance.get();
		const RE::NiPoint3 pos = (skin && skin->rootParent) ? skin->rootParent->world.translate : primaryGeom->world.translate;
		candidates.push_back({ &inst, eyePos.GetDistance(pos) });
		++it;
	}

	std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
		return a.dist < b.dist;
	});

	// Pre-fetch global weather wind once per frame (shared across all actors)
	RE::NiPoint3 baseWindDir{ 0.0f, 0.0f, 0.0f };
	float baseWindSpeed = 0.0f;
	float baseGust = 0.0f;
	const bool interior = Util::IsInterior();
	if (debugForceTestWind) {
		baseWindDir = { std::cos(simTime * 0.4f) * debugTestWindSpeed, std::sin(simTime * 0.4f) * debugTestWindSpeed, 0.0f };
		baseGust = 0.4f;
	} else if (!interior) {
		const auto& wind = Wind::Get();
		baseGust = std::clamp(Wind::GetCameraGust(), 0.0f, 1.0f);
		baseWindSpeed = 120.0f + 450.0f * std::clamp(wind.speed, 0.0f, 1.0f) + 380.0f * baseGust;
		baseWindDir = { wind.direction.x, wind.direction.y, 0.0f };
	}

	const uint32_t budget = std::clamp(settings.MaxSimulatedInstances, 1u, 32u);
	const uint32_t substeps = std::clamp(settings.Substeps, 1u, 12u);
	const float subDt = frameDt > 1e-6f ? (frameDt / static_cast<float>(substeps)) : 0.0f;
	const float fadeStart = settings.MaxDistance * 0.8f;
	const float fadeRange = std::max(settings.MaxDistance - fadeStart, 1.0f);
	const bool overlayVisible = IsOverlayVisible();

	preparedSims.clear();
	preparedSims.reserve(std::min(candidates.size(), static_cast<size_t>(budget)));
	scratchBones.clear();

	// Single source of truth: evaluate each actor's body + gear + world/actor/water colliders at most once per frame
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
				settings.EnableGameplayForces, settings.EnableWetnessPhysics,
				state);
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
			settings.EnableGameplayForces, settings.EnableWetnessPhysics,
			a_inst.debugColliders);
		return a_inst.debugColliders;
	};

	const float overfitFrac = std::max(settings.ColliderRadiusScale - 1.0f, 0.0f) / std::max(settings.ColliderRadiusScale, 0.01f);

	for (size_t i = 0; i < candidates.size(); ++i) {
		auto& inst = *candidates[i].inst;
		const float cameraDist = candidates[i].dist;
		const bool withinBudget = (i < budget) && (cameraDist <= settings.MaxDistance);

		inst.simulatedThisFrame = false;
		inst.lastCameraDist = cameraDist;

		auto* geom = !inst.members.empty() ? inst.members.front().geometry.get() : nullptr;
		if (!geom || !geom->parent || !inst.topology || !inst.particleStateBuffer || !inst.outputBuffer)
			continue;

		auto* skin = geom->GetGeometryRuntimeData().skinInstance.get();
		if (!skin || !skin->skinData || !skin->bones)
			continue;

		const auto& topo = *inst.topology;
		const uint32_t boneCount = topo.boneCount;
		if (boneCount == 0 || topo.activeSimCount == 0)
			continue;

		const RE::NiTransform rootWorld = skin->rootParent ? skin->rootParent->world : geom->world;
		const RE::NiTransform invRootWorld = rootWorld.Invert();
		inst.curRootWorld = rootWorld;

		const float targetBlend = withinBudget ? std::clamp(1.0f - (cameraDist - fadeStart) / fadeRange, 0.0f, 1.0f) : 0.0f;
		if (!inst.hasPrevFrame) {
			inst.currentBlendScale = targetBlend;
		} else if (frameDt > 1e-6f) {
			const float step = std::clamp(frameDt * 4.0f, 0.0f, 1.0f);
			inst.currentBlendScale += (targetBlend - inst.currentBlendScale) * step;
		}

		if (inst.currentBlendScale <= 0.001f) {
			inst.hasPrevFrame = false;
			continue;
		}

		// Frozen pause frame: refresh drawCB + debug overlay colliders live while paused (e.g. tuning scale/margin in CS Menu)
		if (frameDt <= 1e-6f && inst.hasPrevFrame && !debugResetRequested) {
			if (overlayVisible) {
				const ClothSim::ColliderRigState& pausedColliders = getOrEvalActorColliders(geom, skin, inst.config.colliderRigName, rootWorld, invRootWorld, cameraDist, inst);
				inst.debugColliders = pausedColliders;
				inst.debugCollisionMargin = settings.CollisionMargin;
				lastCapsuleCount = pausedColliders.capsuleCount;
			}
			PreparedFrameSim pf{};
			pf.inst = &inst;
			pf.pausedFrozen = true;
			preparedSims.push_back(pf);
			continue;
		}

		// Append merged actor-local bone palette into shared scratch buffer (1 GPU Map/Unmap for ALL actors!)
		const uint32_t boneBaseOffset = static_cast<uint32_t>(scratchBones.size());
		scratchBones.resize(static_cast<size_t>(boneBaseOffset) + static_cast<size_t>(boneCount) * 3u);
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
				PackNiTransform3x4(boneLocal, &scratchBones[static_cast<size_t>(boneBaseOffset) + static_cast<size_t>(b) * 3u]);
			}
		} else {
			const uint32_t localBc = std::min(skin->skinData->GetBoneCount(), boneCount);
			for (uint32_t b = 0; b < localBc; ++b) {
				const RE::NiTransform boneWorld = skin->bones[b] ? skin->bones[b]->world : rootWorld;
				const RE::NiTransform& skinToBone = skin->skinData->GetBoneDataSkinToBone(b);
				const RE::NiTransform boneLocal = invRootWorld * boneWorld * skinToBone;
				PackNiTransform3x4(boneLocal, &scratchBones[static_cast<size_t>(boneBaseOffset) + static_cast<size_t>(b) * 3u]);
			}
		}

		PreparedFrameSim pf{};
		pf.inst = &inst;
		pf.rootWorld = rootWorld;
		PackNiTransform3x4(rootWorld, pf.curRootRows);

		bool resetSim = !inst.hasPrevFrame || debugResetRequested;
		if (!resetSim) {
			const float dx = pf.curRootRows[0].w - inst.curRootToWorld[0].w;
			const float dy = pf.curRootRows[1].w - inst.curRootToWorld[1].w;
			const float dz = pf.curRootRows[2].w - inst.curRootToWorld[2].w;
			if (dx * dx + dy * dy + dz * dz > kTeleportResetDistSq)
				resetSim = true;
		}
		pf.resetSim = resetSim;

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

		// Shared per-actor body + equipped-gear + world/actor/water/wetness/force evaluation (once per actor per frame)
		const ClothSim::ColliderRigState& colliders = getOrEvalActorColliders(geom, skin, inst.config.colliderRigName, rootWorld, invRootWorld, cameraDist, inst);
		lastCapsuleCount = colliders.capsuleCount;

		// Wetness physics modulation: soaked/rain-dampened cloth is heavier, more damped, less windy, softer, and slightly clingier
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
			// Keep scalar World/Water/Wetness/Forces Debug UI readouts live even when 3D overlay is off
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

		const bool canUseFused = !debugForceLegacySolver &&
		                         simulateFusedCS != nullptr &&
		                         topo.activeSimCount <= kFusedMaxParticles &&
		                         topo.stretchBatchBuffer != nullptr &&
		                         topo.bendBatchBuffer != nullptr &&
		                         topo.activeRenderIndexBuffer != nullptr;
		pf.useFused = canUseFused;
		pf.substeps = substeps;
		pf.stretchComp = stretchComp;
		pf.bendComp = bendComp;

		SimFrameCB& fd = pf.frameData;
		PackNiTransform3x4(deltaRoot, fd.DeltaRootLocal);
		fd.GravityLocal = { gravLocal.x, gravLocal.y, gravLocal.z, dampingVal };
		fd.WindLocal = { windLocal.x, windLocal.y, windLocal.z, baseGust };
		fd.SolverParams0 = { frameDt, subDt, inertiaVal, kMaxInertiaStepUnits };
		fd.SolverParams1 = { dragVal, liftVal, animDriveVal, kMaxClothSpeedUnits };
		fd.CollideParams = { mat.maxDistScale, backstopVal, settings.CollisionMargin, frictionVal };
		fd.FloorAndTime = { colliders.floorLocalZ, simTime, prevSimTime, mat.tetherSlack };
		// Exact zero-false-negative per-cloth CPU capsule culling (preserves [Torso | other self | external] order)
		uint32_t keptCapCount = colliders.capsuleCount;
		uint32_t keptSelfCount = colliders.selfCapsuleCount;
		uint32_t keptBodyCoreCount = colliders.bodyCoreCapsuleCount;
		lastRawCapsuleChecks += colliders.capsuleCount;
		if (settings.CullCollidersPerCloth && !topo.cullSamples.empty() && colliders.capsuleCount > 0) {
			float minX = FLT_MAX, minY = FLT_MAX, minZ = FLT_MAX;
			float maxX = -FLT_MAX, maxY = -FLT_MAX, maxZ = -FLT_MAX;
			bool anyValidSample = false;
			for (const auto& sv : topo.cullSamples) {
				float sx = 0.0f, sy = 0.0f, sz = 0.0f;
				float totalW = 0.0f;
				for (int bi = 0; bi < 4; ++bi) {
					const float w = sv.boneWeights.x * (bi == 0) + sv.boneWeights.y * (bi == 1) +
					                sv.boneWeights.z * (bi == 2) + sv.boneWeights.w * (bi == 3);
					if (w <= 1e-5f)
						continue;
					const uint32_t bIdx = sv.boneIndices[bi];
					if (bIdx >= boneCount)
						continue;
					const size_t rowBase = static_cast<size_t>(boneBaseOffset) + static_cast<size_t>(bIdx) * 3u;
					const float4& r0 = scratchBones[rowBase + 0];
					const float4& r1 = scratchBones[rowBase + 1];
					const float4& r2 = scratchBones[rowBase + 2];
					const float px = r0.x * sv.posBind.x + r0.y * sv.posBind.y + r0.z * sv.posBind.z + r0.w;
					const float py = r1.x * sv.posBind.x + r1.y * sv.posBind.y + r1.z * sv.posBind.z + r1.w;
					const float pz = r2.x * sv.posBind.x + r2.y * sv.posBind.y + r2.z * sv.posBind.z + r2.w;
					sx += px * w;
					sy += py * w;
					sz += pz * w;
					totalW += w;
				}
				if (totalW > 1e-4f) {
					const float invW = 1.0f / totalW;
					sx *= invW;
					sy *= invW;
					sz *= invW;
					minX = std::min(minX, sx); maxX = std::max(maxX, sx);
					minY = std::min(minY, sy); maxY = std::max(maxY, sy);
					minZ = std::min(minZ, sz); maxZ = std::max(maxZ, sz);
					anyValidSample = true;
				}
			}
			if (anyValidSample) {
				const float pad = std::min(topo.maxFreeTetherReach * (1.0f + mat.tetherSlack), 55.0f) + settings.CollisionMargin + 6.0f;
				minX -= pad; maxX += pad;
				minY -= pad; maxY += pad;
				minZ -= pad; maxZ += pad;

				keptCapCount = 0;
				keptSelfCount = 0;
				keptBodyCoreCount = 0;
				for (uint32_t ci = 0; ci < colliders.capsuleCount; ++ci) {
					const auto& cap = colliders.capsules[ci];
					const float rMax = std::max(cap.P0Radius0.w, cap.P1Radius1.w);
					const float cMinX = std::min(cap.P0Radius0.x, cap.P1Radius1.x) - rMax;
					const float cMaxX = std::max(cap.P0Radius0.x, cap.P1Radius1.x) + rMax;
					const float cMinY = std::min(cap.P0Radius0.y, cap.P1Radius1.y) - rMax;
					const float cMaxY = std::max(cap.P0Radius0.y, cap.P1Radius1.y) + rMax;
					const float cMinZ = std::min(cap.P0Radius0.z, cap.P1Radius1.z) - rMax;
					const float cMaxZ = std::max(cap.P0Radius0.z, cap.P1Radius1.z) + rMax;
					if (cMaxX < minX || cMinX > maxX || cMaxY < minY || cMinY > maxY || cMaxZ < minZ || cMinZ > maxZ)
						continue;
					fd.Capsules[keptCapCount++] = cap;
					if (ci < colliders.selfCapsuleCount)
						++keptSelfCount;
					if (ci < colliders.bodyCoreCapsuleCount)
						++keptBodyCoreCount;
				}
			} else if (colliders.capsuleCount > 0) {
				std::memcpy(fd.Capsules, colliders.capsules, colliders.capsuleCount * sizeof(ClothSim::TaperedCapsuleGPU));
			}
		} else if (colliders.capsuleCount > 0) {
			std::memcpy(fd.Capsules, colliders.capsules, colliders.capsuleCount * sizeof(ClothSim::TaperedCapsuleGPU));
		}
		lastKeptCapsuleChecks += keptCapCount;

		fd.Counts[0] = topo.activeSimCount;
		fd.Counts[1] = topo.renderVertexCount;
		fd.Counts[2] = boneCount;
		fd.Counts[3] = keptCapCount;
		fd.Flags[0] = resetSim ? 1u : 0u;
		fd.Flags[1] = debugBypassSim ? 1u : 0u;
		fd.Flags[2] = 0u;
		fd.Flags[3] = canUseFused ? 1u : 0u;
		fd.FusedParams = { stretchComp, bendComp, settings.SeamCollisionFade, overfitFrac };
		fd.BatchCounts[0] = static_cast<uint32_t>(topo.stretchBatches.size());
		fd.BatchCounts[1] = static_cast<uint32_t>(topo.bendBatches.size());
		fd.BatchCounts[2] = topo.activeRenderVertexCount;
		fd.BatchCounts[3] = substeps;
		fd.BoneSlice[0] = boneBaseOffset;
		fd.BoneSlice[1] = colliders.envPlaneCount;
		fd.BoneSlice[2] = keptSelfCount;
		fd.BoneSlice[3] = colliders.forceFieldCount;
		fd.WaterParams = colliders.waterParams;
		if (colliders.envPlaneCount > 0) {
			std::memcpy(fd.EnvPlanes, colliders.envPlanes, colliders.envPlaneCount * sizeof(float4));
		}
		if (colliders.forceFieldCount > 0) {
			std::memcpy(fd.ClothForcePosRadius, colliders.forcePosRadius, colliders.forceFieldCount * sizeof(float4));
			std::memcpy(fd.ClothForceDirStrength, colliders.forceDirStrength, colliders.forceFieldCount * sizeof(float4));
		}

		// Adaptive soft 2-tier petticoat / crinoline support collider
		inst.debugPetticoatActive = false;
		const float solverFeatureFlags =
			(settings.SubsteppedInertia ? 1.0f : 0.0f) +
			(settings.AntiTunnelingCollision ? 2.0f : 0.0f) +
			(settings.OppositeSideTrapUnwind ? 4.0f : 0.0f);
		fd.ClothPetticoatParams = {
			0.0f,
			solverFeatureFlags,
			topo.signedLayerConstraintCount > 0 ? 1.0f : 0.0f,
			static_cast<float>(keptBodyCoreCount)
		};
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
			const RE::NiPoint3 targetHem(
				pelvisLocal.x + (kneeMid.x - pelvisLocal.x) * 0.70f,
				pelvisLocal.y + (kneeMid.y - pelvisLocal.y) * 0.70f,
				hemZ);

			if (resetSim || !inst.hasPetticoatState) {
				inst.petticoatSmoothedHem = targetHem;
				inst.hasPetticoatState = true;
			} else {
				const float smoothAlpha = std::clamp(1.0f - std::exp(-10.0f * frameDt), 0.0f, 1.0f);
				inst.petticoatSmoothedHem.x += (targetHem.x - inst.petticoatSmoothedHem.x) * smoothAlpha;
				inst.petticoatSmoothedHem.y += (targetHem.y - inst.petticoatSmoothedHem.y) * smoothAlpha;
				inst.petticoatSmoothedHem.z += (targetHem.z - inst.petticoatSmoothedHem.z) * smoothAlpha;
			}

			float effStiff = std::clamp(mat.petticoatStrength, 0.0f, 1.0f);
			float effFull = std::clamp(mat.petticoatFullness, 0.5f, 1.5f);
			if (ownerActor) {
				const auto* astate = ownerActor->AsActorState();
				const bool sitting = astate && astate->GetSitSleepState() != RE::SIT_SLEEP_STATE::kNormal;
				if (ownerActor->IsSneaking() || sitting) {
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

			fd.ClothPetticoatCapsules[0].P0Radius0 = { pTop.x, pTop.y, pTop.z, rTop };
			fd.ClothPetticoatCapsules[0].P1Radius1 = { pMid.x, pMid.y, pMid.z, rMid };
			fd.ClothPetticoatCapsules[1].P0Radius0 = { pMid.x, pMid.y, pMid.z, rMid };
			fd.ClothPetticoatCapsules[1].P1Radius1 = { pHem.x, pHem.y, pHem.z, rHem };
			fd.ClothPetticoatParams.x = effStiff;

			if (overlayVisible) {
				inst.debugPetticoatCapsules[0] = fd.ClothPetticoatCapsules[0];
				inst.debugPetticoatCapsules[1] = fd.ClothPetticoatCapsules[1];
				inst.debugPetticoatActive = true;
			}
		}

		// UE Chaos-style self-collision parameters (Mode 1 runs in fused LDS, Mode 2 runs multi-workgroup tiled pass)
		uint32_t scMode = 0u;
		float scThk = mat.selfCollisionThickness;
		float scFric = mat.selfCollisionFriction;
		float scStiff = mat.selfCollisionStiffness;
		if (settings.EnableSelfCollision && !debugBypassSim) {
			bool allowActor = true;
			if (settings.SelfCollisionPlayerOnly) {
				allowActor = (findOwnerActor(geom) == RE::PlayerCharacter::GetSingleton());
			}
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
		if (scMode == 2u && (!selfCollideTriCS || !selfCollideApplyCS || !topo.selfColDataBuffer || !topo.clothTriangleBuffer)) {
			scMode = 0u;
		}
		if (scMode == 1u && !topo.selfColDataBuffer) {
			scMode = 0u;
		}
		pf.selfColMode = scMode;
		fd.ClothSelfColParams = { scThk, scFric, scStiff, topo.selfColCellSize };
		fd.ClothSelfColCounts[0] = scMode;
		fd.ClothSelfColCounts[1] = topo.clothTriangleCount;
		fd.ClothSelfColCounts[2] = (scMode == 1u) ? 2u : 1u;  // Mode 1 runs every 2nd substep
		fd.ClothSelfColCounts[3] = 0u;
		if (scMode == 2u) {
			EnsureSelfColScratchCapacity(topo.activeSimCount);
		}

		lastTotalActiveParticles += topo.activeSimCount;
		lastTotalConstraints += topo.stretchConstraintCount + topo.bendConstraintCount;
		lastTotalFinalizeVerts += canUseFused ? topo.activeRenderVertexCount : topo.renderVertexCount;

		preparedSims.push_back(std::move(pf));
	}

	// Single batched bone palette upload for all active cloth actors this frame!
	if (!scratchBones.empty()) {
		EnsureBoneBufferCapacity(static_cast<uint32_t>(scratchBones.size()));
		D3D11_MAPPED_SUBRESOURCE mapped{};
		if (SUCCEEDED(context->Map(curBonesBuffer->resource.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
			std::memcpy(mapped.pData, scratchBones.data(), scratchBones.size() * sizeof(float4));
			context->Unmap(curBonesBuffer->resource.get(), 0);
		}
	}

	if (profileActive)
		globals::profiler->EndPass();

	if (preparedSims.empty()) {
		if (profileActive) {
			globals::profiler->MarkPassSkipped(kProfXpbdSolver);
			globals::profiler->MarkPassSkipped(kProfFinalize);
		}
		debugResetRequested = false;
		return;
	}

	ID3D11Buffer* frameCbs[2] = { simFrameCB->CB(), substepCB->CB() };
	context->CSSetConstantBuffers(0, 2, frameCbs);

	ID3D11UnorderedAccessView* nullUav[1] = { nullptr };
	ID3D11ShaderResourceView* nullSrvs[9] = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };

	// =========================================================================
	// Phase 2: XPBD Solver (Fused 1-dispatch LDS solver, or Legacy multi-dispatch for A/B comparison)
	// =========================================================================
	if (profileActive)
		globals::profiler->BeginPass(kProfXpbdSolver);

	bool anySimDispatched = false;
	for (auto& pf : preparedSims) {
		if (pf.pausedFrozen)
			continue;
		anySimDispatched = true;

		auto& inst = *pf.inst;
		const auto& topo = *inst.topology;
		simFrameCB->Update(pf.frameData);

		ID3D11UnorderedAccessView* particleUav[1] = { inst.particleStateBuffer->uav.get() };
		context->CSSetUnorderedAccessViews(0, 1, particleUav, nullptr);

		if (pf.useFused) {
			ID3D11ShaderResourceView* fusedSrvs[9] = {
				topo.simRestBuffer->srv.get(),
				curBonesBuffer->srv.get(),
				topo.stretchConstraintBuffer->srv.get(),
				topo.bendConstraintBuffer->srv.get(),
				topo.stretchBatchBuffer->srv.get(),
				topo.bendBatchBuffer->srv.get(),
				topo.signedLayerConstraintBuffer ? topo.signedLayerConstraintBuffer->srv.get() : nullptr,
				topo.clothTriangleBuffer ? topo.clothTriangleBuffer->srv.get() : nullptr,
				topo.selfColDataBuffer ? topo.selfColDataBuffer->srv.get() : nullptr
			};
			context->CSSetShader(simulateFusedCS.get(), nullptr, 0);
			context->CSSetShaderResources(0, 9, fusedSrvs);
			context->Dispatch(1, 1, 1);
			++lastDispatchCount;
		} else {
			const uint32_t simGroups = (topo.activeSimCount + 63u) / 64u;
			ID3D11ShaderResourceView* skinSrvs[2] = { topo.simRestBuffer->srv.get(), curBonesBuffer->srv.get() };
			context->CSSetShader(skinTargetCS.get(), nullptr, 0);
			context->CSSetShaderResources(0, 2, skinSrvs);
			context->Dispatch(simGroups, 1, 1);
			++lastDispatchCount;

			if (!pf.resetSim && !debugBypassSim && pf.frameData.SolverParams0.y > 1e-6f) {
				ID3D11ShaderResourceView* restSrv[1] = { topo.simRestBuffer->srv.get() };
				for (uint32_t s = 0; s < pf.substeps; ++s) {
					const float alpha = static_cast<float>(s + 1u) / static_cast<float>(pf.substeps);

					SubstepCB subData{ 0u, 0u, 0.0f, alpha };
					substepCB->Update(subData);
					context->CSSetShader(predictCS.get(), nullptr, 0);
					context->CSSetShaderResources(0, 1, restSrv);
					context->Dispatch(simGroups, 1, 1);
					++lastDispatchCount;

					if (topo.stretchConstraintBuffer && !topo.stretchBatches.empty()) {
						ID3D11ShaderResourceView* cSrv[1] = { topo.stretchConstraintBuffer->srv.get() };
						context->CSSetShader(solveConstraintsCS.get(), nullptr, 0);
						context->CSSetShaderResources(0, 1, cSrv);
						for (const auto& batch : topo.stretchBatches) {
							subData.BatchOffset = batch.offset;
							subData.BatchCount = batch.count;
							subData.BatchCompliance = pf.stretchComp;
							substepCB->Update(subData);
							context->Dispatch((batch.count + 63u) / 64u, 1, 1);
							++lastDispatchCount;
						}
					}

					if (topo.bendConstraintBuffer && !topo.bendBatches.empty()) {
						ID3D11ShaderResourceView* cSrv[1] = { topo.bendConstraintBuffer->srv.get() };
						context->CSSetShader(solveConstraintsCS.get(), nullptr, 0);
						context->CSSetShaderResources(0, 1, cSrv);
						for (const auto& batch : topo.bendBatches) {
							subData.BatchOffset = batch.offset;
							subData.BatchCount = batch.count;
							subData.BatchCompliance = pf.bendComp;
							substepCB->Update(subData);
							context->Dispatch((batch.count + 63u) / 64u, 1, 1);
							++lastDispatchCount;
						}
					}

					ID3D11ShaderResourceView* collideSrvs[2] = {
						topo.simRestBuffer->srv.get(),
						topo.signedLayerConstraintBuffer ? topo.signedLayerConstraintBuffer->srv.get() : nullptr
					};
					context->CSSetShader(collideCS.get(), nullptr, 0);
					context->CSSetShaderResources(0, 2, collideSrvs);
					context->Dispatch(simGroups, 1, 1);
					++lastDispatchCount;
				}
			}
		}
	}

	// Unbind particle UAV before Self-Collision / FinalizeCS binds particle state as SRV
	context->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
	context->CSSetShaderResources(0, 9, nullSrvs);

	// =========================================================================
	// Phase 2.25: Fast Multi-Workgroup Point-Triangle Self-Collision (Mode 2)
	// =========================================================================
	if (anySimDispatched && selfCollideTriCS && selfCollideApplyCS && selfColScratchBuffer) {
		for (auto& pf : preparedSims) {
			if (pf.pausedFrozen || pf.resetSim || pf.selfColMode != 2u)
				continue;
			auto& inst = *pf.inst;
			const auto& topo = *inst.topology;
			if (topo.clothTriangleCount == 0 || !topo.clothTriangleBuffer || !topo.selfColDataBuffer)
				continue;

			simFrameCB->Update(pf.frameData);
			const uint32_t groups = (topo.activeSimCount + 63u) / 64u;
			for (uint32_t iter = 0; iter < 2u; ++iter) {
				ID3D11ShaderResourceView* scSrvs[4] = {
					inst.particleStateBuffer->srv.get(),
					topo.simRestBuffer->srv.get(),
					topo.clothTriangleBuffer->srv.get(),
					topo.selfColDataBuffer->srv.get()
				};
				ID3D11UnorderedAccessView* scratchUav[1] = { selfColScratchBuffer->uav.get() };
				context->CSSetShader(selfCollideTriCS.get(), nullptr, 0);
				context->CSSetShaderResources(0, 4, scSrvs);
				context->CSSetUnorderedAccessViews(0, 1, scratchUav, nullptr);
				context->Dispatch(groups, 1, 1);
				context->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
				context->CSSetShaderResources(0, 4, nullSrvs);

				ID3D11ShaderResourceView* applySrvs[1] = { selfColScratchBuffer->srv.get() };
				ID3D11UnorderedAccessView* pUav[1] = { inst.particleStateBuffer->uav.get() };
				context->CSSetShader(selfCollideApplyCS.get(), nullptr, 0);
				context->CSSetShaderResources(0, 1, applySrvs);
				context->CSSetUnorderedAccessViews(0, 1, pUav, nullptr);
				context->Dispatch(groups, 1, 1);
				context->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
				context->CSSetShaderResources(0, 1, nullSrvs);
				lastDispatchCount += 2u;
			}
		}
	}

	if (profileActive)
		globals::profiler->EndPass();

	// Optional debug-only readback for live 3D wireframe / tether overlay (ZERO readback during normal play)
	if (debugShowClothWireframe || debugShowTethers) {
		for (auto& pf : preparedSims) {
			if (!pf.pausedFrozen)
				ReadbackDebugParticles(*pf.inst, context);
		}
	} else {
		for (auto& pf : preparedSims) {
			if (pf.inst->debugReadbackBuffer) {
				pf.inst->debugReadbackBuffer = nullptr;
				pf.inst->debugParticles.clear();
			}
		}
	}

	// =========================================================================
	// Phase 2.5: Smooth Per-Proxy-Vertex Normals & Frame Quaternions (for proxy meshes)
	// =========================================================================
	if (anySimDispatched && proxyNormalsCS) {
		context->CSSetShader(proxyNormalsCS.get(), nullptr, 0);
		for (auto& pf : preparedSims) {
			if (pf.pausedFrozen || !pf.inst->topology->usedProxyMesh || !pf.inst->proxyFrameBuffer || !pf.inst->topology->proxyAdjTriBuffer)
				continue;
			auto& inst = *pf.inst;
			const auto& topo = *inst.topology;
			simFrameCB->Update(pf.frameData);
			ID3D11ShaderResourceView* pnSrvs[4] = {
				topo.simRestBuffer->srv.get(),
				inst.particleStateBuffer->srv.get(),
				topo.clothTriangleBuffer->srv.get(),
				topo.proxyAdjTriBuffer->srv.get()
			};
			ID3D11UnorderedAccessView* pfUav[1] = { inst.proxyFrameBuffer->uav.get() };
			context->CSSetShaderResources(0, 4, pnSrvs);
			context->CSSetUnorderedAccessViews(0, 1, pfUav, nullptr);
			context->Dispatch((topo.activeSimCount + 63u) / 64u, 1, 1);
			++lastDispatchCount;
		}
		context->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
		context->CSSetShaderResources(0, 4, nullSrvs);
	}

	// =========================================================================
	// Phase 3: FinalizeTBN (compact active-only vertices vs legacy full mesh)
	// =========================================================================
	if (profileActive)
		globals::profiler->BeginPass(kProfFinalize);

	if (anySimDispatched) {
		context->CSSetShader(finalizeCS.get(), nullptr, 0);
	}

	for (auto& pf : preparedSims) {
		auto& inst = *pf.inst;
		const auto& topo = *inst.topology;

		if (pf.pausedFrozen) {
			for (const auto& mem : inst.members) {
				if (!mem.drawCB)
					continue;
				DrawCB drawData{};
				std::memcpy(drawData.RootToWorld, inst.curRootToWorld, sizeof(drawData.RootToWorld));
				std::memcpy(drawData.PrevRootToWorld, inst.curRootToWorld, sizeof(drawData.PrevRootToWorld));
				drawData.VertexOffset = mem.vertexOffset;
				drawData.VertexCount = mem.vertexCount;
				drawData.BlendScale = inst.currentBlendScale;
				mem.drawCB->Update(drawData);
			}
			inst.simulatedThisFrame = true;
			++lastSimulatedCount;
			continue;
		}

		simFrameCB->Update(pf.frameData);

		const uint32_t dispatchCount = pf.useFused ? topo.activeRenderVertexCount : topo.renderVertexCount;
		const uint32_t renderGroups = (dispatchCount + 63u) / 64u;
		if (renderGroups > 0) {
			ID3D11ShaderResourceView* finSrvs[8] = {
				topo.renderRestBuffer->srv.get(),
				inst.particleStateBuffer->srv.get(),
				topo.clothTriangleBuffer->srv.get(),
				topo.renderAdjTriBuffer->srv.get(),
				curBonesBuffer->srv.get(),
				topo.activeRenderIndexBuffer ? topo.activeRenderIndexBuffer->srv.get() : nullptr,
				topo.simRestBuffer ? topo.simRestBuffer->srv.get() : nullptr,
				inst.proxyFrameBuffer ? inst.proxyFrameBuffer->srv.get() : nullptr
			};
			ID3D11UnorderedAccessView* outUav[1] = { inst.outputBuffer->uav.get() };
			context->CSSetShaderResources(0, 8, finSrvs);
			context->CSSetUnorderedAccessViews(0, 1, outUav, nullptr);
			context->Dispatch(renderGroups, 1, 1);
			++lastDispatchCount;
		}

		if (pf.resetSim) {
			std::memcpy(inst.prevRootToWorld, pf.curRootRows, sizeof(pf.curRootRows));
		} else {
			std::memcpy(inst.prevRootToWorld, inst.curRootToWorld, sizeof(pf.curRootRows));
		}
		std::memcpy(inst.curRootToWorld, pf.curRootRows, sizeof(pf.curRootRows));
		inst.prevRootWorld = pf.rootWorld;
		inst.hasPrevFrame = true;

		for (const auto& mem : inst.members) {
			if (!mem.drawCB)
				continue;
			DrawCB drawData{};
			std::memcpy(drawData.RootToWorld, inst.curRootToWorld, sizeof(drawData.RootToWorld));
			std::memcpy(drawData.PrevRootToWorld, inst.prevRootToWorld, sizeof(drawData.PrevRootToWorld));
			drawData.VertexOffset = mem.vertexOffset;
			drawData.VertexCount = mem.vertexCount;
			drawData.BlendScale = inst.currentBlendScale;
			drawData.DebugMode = 0.0f;
			mem.drawCB->Update(drawData);
		}

		inst.simulatedThisFrame = true;
		++lastSimulatedCount;
	}

	if (profileActive)
		globals::profiler->EndPass();

	debugResetRequested = false;

	ID3D11Buffer* nullCbs[2] = { nullptr, nullptr };
	context->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
	context->CSSetShaderResources(0, 8, nullSrvs);
	context->CSSetConstantBuffers(0, 2, nullCbs);
	context->CSSetShader(nullptr, nullptr, 0);
}

void ClothSimulation::LogPerformanceReport() const
{
	const char* mode = debugForceLegacySolver ? "Legacy Multi-Dispatch" : "Optimized Fused LDS + Compact Finalize";
	logger::info("[ClothSimulation][Perf] === Mode: {} ===", mode);
	const float culledPct = lastRawCapsuleChecks > 0 ? (100.0f * static_cast<float>(lastRawCapsuleChecks - lastKeptCapsuleChecks) / static_cast<float>(lastRawCapsuleChecks)) : 0.0f;
	logger::info("[ClothSimulation][Perf] Instances: {}/{} | Dispatches/frame: {} | Particles: {} | Constraints: {} | Finalize verts: {} | Capsules: {}/{} ({:.0f}% culled) | BeginDraw CPU: {:.4f} ms",
		lastSimulatedCount, settings.MaxSimulatedInstances, lastDispatchCount,
		lastTotalActiveParticles, lastTotalConstraints, lastTotalFinalizeVerts,
		lastKeptCapsuleChecks, lastRawCapsuleChecks, culledPct, lastBeginDrawMs);

	if (!globals::profiler)
		return;

	const auto stats = globals::profiler->GetStatistics("ClothSimulation::");
	float totalGpuAvg = 0.0f, totalGpuP95 = 0.0f, totalGpuP99 = 0.0f;
	float totalCpuAvg = 0.0f, totalCpuP95 = 0.0f, totalCpuP99 = 0.0f;
	for (const auto& s : stats) {
		logger::info("[ClothSimulation][Perf]   {:<30} GPU avg={:.4f}ms p95={:.4f}ms p99={:.4f}ms | CPU avg={:.4f}ms p95={:.4f}ms p99={:.4f}ms (n={})",
			s.name, s.avgMs, s.p95Ms, s.p99Ms, s.cpuAvgMs, s.cpuP95Ms, s.cpuP99Ms, s.historyCount);
		totalGpuAvg += s.avgMs;
		totalGpuP95 += s.p95Ms;
		totalGpuP99 += s.p99Ms;
		totalCpuAvg += s.cpuAvgMs;
		totalCpuP95 += s.cpuP95Ms;
		totalCpuP99 += s.cpuP99Ms;
	}
	const float denom = lastSimulatedCount > 0 ? static_cast<float>(lastSimulatedCount) : 1.0f;
	logger::info("[ClothSimulation][Perf]   {:<30} GPU avg={:.4f}ms ({:.1f} us/cloth) | CPU avg={:.4f}ms ({:.1f} us/cloth)",
		"TOTAL", totalGpuAvg, (totalGpuAvg * 1000.0f) / denom, totalCpuAvg, (totalCpuAvg * 1000.0f) / denom);
}

void ClothSimulation::BeginDraw(RE::BSRenderPass* a_pass)
{
	currentDrawCB = nullptr;
	currentDrawSRV = nullptr;

	if (!simActiveThisFrame || !a_pass || !a_pass->geometry)
		return;

	if (globals::state->permutationData.RenderToUI)
		return;

	const bool measure = debugTrackPerformance || (globals::profiler && globals::profiler->IsActive());
	LARGE_INTEGER t0{};
	if (measure)
		QueryPerformanceCounter(&t0);

	// Fast-path: skip ~95% of non-skinned draws (terrain, architecture, foliage) with a single pointer read
	if (!a_pass->geometry->GetGeometryRuntimeData().skinInstance) {
		if (measure) {
			LARGE_INTEGER t1{};
			QueryPerformanceCounter(&t1);
			beginDrawAccumMs += static_cast<double>(t1.QuadPart - t0.QuadPart) * qpcTicksToMs;
		}
		return;
	}

	RegisterOrTouchInstance(a_pass);

	if (auto it = activeInstances.find(a_pass->geometry); it != activeInstances.end()) {
		auto& binding = it->second;
		auto& inst = *binding.inst;
		if (inst.simulatedThisFrame && inst.outputBuffer && binding.memberIdx < inst.members.size() && inst.members[binding.memberIdx].drawCB) {
			currentDrawCB = inst.members[binding.memberIdx].drawCB->CB();
			currentDrawSRV = inst.outputBuffer->srv.get();
			++lastDrawHitCount;
		}
	} else if (ClothSim::MeshConfig::ShouldCaptureNonPhysics()) {
		ClothSim::MeshConfig::RecordNonPhysicsMesh(a_pass->geometry);
	}

	if (measure) {
		LARGE_INTEGER t1{};
		QueryPerformanceCounter(&t1);
		beginDrawAccumMs += static_cast<double>(t1.QuadPart - t0.QuadPart) * qpcTicksToMs;
	}
}

void ClothSimulation::EndDraw()
{
	currentDrawCB = nullptr;
	currentDrawSRV = nullptr;
}

void ClothSimulation::SetShaderResources(ID3D11DeviceContext* a_context)
{
	if (!a_context || !drawOffCB)
		return;

	const auto* shader = globals::state->currentShader;
	if (!shader)
		return;

	const auto type = shader->shaderType.get();
	if (type != RE::BSShader::Type::Lighting && type != RE::BSShader::Type::Utility)
		return;

	ID3D11Buffer* desiredCB = (simActiveThisFrame && currentDrawCB) ? currentDrawCB : drawOffCB->CB();
	if (desiredCB != boundDrawCB) {
		a_context->VSSetConstantBuffers(8, 1, &desiredCB);
		boundDrawCB = desiredCB;
	}

	if (simActiveThisFrame && currentDrawSRV && currentDrawSRV != boundDrawSRV) {
		a_context->VSSetShaderResources(122, 1, &currentDrawSRV);
		boundDrawSRV = currentDrawSRV;
	}
}

#undef I18N_KEY_PREFIX
