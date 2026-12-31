#include "../ClothSimulation.h"
#include "ClothMeshConfig.h"

#include "Globals.h"
#include "I18n/I18n.h"
#include "Profiler.h"
#include "Utils/DebugSection.h"
#include "Utils/UI.h"

#include "RE/N/NiCamera.h"
#include "RE/P/PlayerCamera.h"

#include <algorithm>
#include <cmath>
#include <imgui.h>
#include <numbers>
#include <unordered_set>

#define I18N_KEY_PREFIX "feature.cloth_simulation."

namespace
{
	constexpr int kRingSegments = 16;
	constexpr int kArcSegments = 8;

	RE::NiCamera* GetPlayerNiCamera()
	{
		auto* playerCamera = RE::PlayerCamera::GetSingleton();
		if (!playerCamera || !playerCamera->cameraRoot)
			return nullptr;
		for (auto& child : playerCamera->cameraRoot->GetChildren()) {
			if (auto* camera = netimmerse_cast<RE::NiCamera*>(child.get()))
				return camera;
		}
		return nullptr;
	}

	bool ProjectWorldPoint(RE::NiCamera* a_cam, const ImVec2& a_display, const RE::NiPoint3& a_world, ImVec2& a_outScreen)
	{
		float sx = 0.0f, sy = 0.0f, sz = 0.0f;
		if (!a_cam->WorldPtToScreenPt3(a_world, sx, sy, sz, 1e-5f) || sz <= 0.0f)
			return false;
		if (sx < -0.5f || sx > 1.5f || sy < -0.5f || sy > 1.5f)
			return false;
		a_outScreen = ImVec2(sx * a_display.x, (1.0f - sy) * a_display.y);
		return true;
	}

	void DrawSegment3D(
		ImDrawList* a_dl,
		RE::NiCamera* a_cam,
		const ImVec2& a_display,
		const RE::NiPoint3& a_p0,
		const RE::NiPoint3& a_p1,
		ImU32 a_col,
		float a_thickness = 1.5f)
	{
		ImVec2 s0{}, s1{};
		if (ProjectWorldPoint(a_cam, a_display, a_p0, s0) && ProjectWorldPoint(a_cam, a_display, a_p1, s1))
			a_dl->AddLine(s0, s1, a_col, a_thickness);
	}

	RE::NiPoint3 Cross(const RE::NiPoint3& a_a, const RE::NiPoint3& a_b)
	{
		return {
			a_a.y * a_b.z - a_a.z * a_b.y,
			a_a.z * a_b.x - a_a.x * a_b.z,
			a_a.x * a_b.y - a_a.y * a_b.x
		};
	}

	RE::NiPoint3 NormalizeSafe(const RE::NiPoint3& a_v, const RE::NiPoint3& a_fallback)
	{
		const float lenSq = a_v.x * a_v.x + a_v.y * a_v.y + a_v.z * a_v.z;
		if (lenSq <= 1e-8f)
			return a_fallback;
		const float invLen = 1.0f / std::sqrt(lenSq);
		return { a_v.x * invLen, a_v.y * invLen, a_v.z * invLen };
	}

	void BuildBasis(const RE::NiPoint3& a_axis, RE::NiPoint3& a_u, RE::NiPoint3& a_v)
	{
		const RE::NiPoint3 ref = (std::abs(a_axis.z) < 0.9f) ? RE::NiPoint3{ 0.0f, 0.0f, 1.0f } : RE::NiPoint3{ 1.0f, 0.0f, 0.0f };
		a_u = NormalizeSafe(Cross(a_axis, ref), { 1.0f, 0.0f, 0.0f });
		a_v = NormalizeSafe(Cross(a_axis, a_u), { 0.0f, 1.0f, 0.0f });
	}

	ImU32 GroupColor(ClothSim::ColliderGroup a_group, uint8_t a_alpha)
	{
		switch (a_group) {
		case ClothSim::ColliderGroup::Torso:
			return IM_COL32(60, 225, 255, a_alpha);  // Cyan
		case ClothSim::ColliderGroup::Leg:
			return IM_COL32(80, 240, 140, a_alpha);  // Emerald
		case ClothSim::ColliderGroup::Arm:
			return IM_COL32(255, 195, 65, a_alpha);  // Amber
		case ClothSim::ColliderGroup::Head:
			return IM_COL32(205, 145, 255, a_alpha);  // Lavender
		case ClothSim::ColliderGroup::Gear:
			return IM_COL32(255, 115, 85, a_alpha);   // Coral-Orange (equipped weapons/shields/quivers)
		case ClothSim::ColliderGroup::External:
			return IM_COL32(70, 210, 255, a_alpha);   // Sky-Blue (nearby NPCs & mounts)
		default:
			return IM_COL32(200, 220, 255, a_alpha);
		}
	}

	ImU32 HeatmapColor(float a_t, uint8_t a_alpha)
	{
		const float t = std::clamp(a_t, 0.0f, 1.0f);
		float r = 0.0f, g = 0.0f, b = 0.0f;
		if (t < 0.5f) {
			const float u = t * 2.0f;
			r = 0.20f + 0.80f * u;
			g = 0.92f;
			b = 0.35f * (1.0f - u);
		} else {
			const float u = (t - 0.5f) * 2.0f;
			r = 1.0f;
			g = 0.92f * (1.0f - u) + 0.30f * u;
			b = 0.15f * u;
		}
		return IM_COL32(
			static_cast<int>(r * 255.0f),
			static_cast<int>(g * 255.0f),
			static_cast<int>(b * 255.0f),
			a_alpha);
	}

	void DrawRing3D(
		ImDrawList* a_dl,
		RE::NiCamera* a_cam,
		const ImVec2& a_display,
		const RE::NiPoint3& a_center,
		const RE::NiPoint3& a_u,
		const RE::NiPoint3& a_v,
		float a_radius,
		ImU32 a_col,
		float a_thickness,
		bool a_dashed = false)
	{
		const float step = (2.0f * std::numbers::pi_v<float>) / static_cast<float>(kRingSegments);
		RE::NiPoint3 prev = a_center + a_u * a_radius;
		for (int i = 1; i <= kRingSegments; ++i) {
			const float ang = step * static_cast<float>(i);
			const RE::NiPoint3 cur = a_center + a_u * (std::cos(ang) * a_radius) + a_v * (std::sin(ang) * a_radius);
			if (!a_dashed || (i % 2 == 1))
				DrawSegment3D(a_dl, a_cam, a_display, prev, cur, a_col, a_thickness);
			prev = cur;
		}
	}

	void DrawHemisphereArc3D(
		ImDrawList* a_dl,
		RE::NiCamera* a_cam,
		const ImVec2& a_display,
		const RE::NiPoint3& a_center,
		const RE::NiPoint3& a_radialDir,
		const RE::NiPoint3& a_poleDir,
		float a_radius,
		ImU32 a_col,
		float a_thickness)
	{
		const float step = std::numbers::pi_v<float> / static_cast<float>(kArcSegments);
		RE::NiPoint3 prev = a_center + a_radialDir * a_radius;
		for (int i = 1; i <= kArcSegments; ++i) {
			const float ang = step * static_cast<float>(i);
			const RE::NiPoint3 cur = a_center + a_radialDir * (std::cos(ang) * a_radius) + a_poleDir * (std::sin(ang) * a_radius);
			DrawSegment3D(a_dl, a_cam, a_display, prev, cur, a_col, a_thickness);
			prev = cur;
		}
	}

	void DrawTaperedCapsule3D(
		ImDrawList* a_dl,
		RE::NiCamera* a_cam,
		const ImVec2& a_display,
		const RE::NiPoint3& a_p0,
		float a_r0,
		const RE::NiPoint3& a_p1,
		float a_r1,
		float a_margin,
		bool a_showMargin,
		ImU32 a_col,
		ImU32 a_marginCol,
		const std::string& a_label,
		bool a_showLabel)
	{
		const RE::NiPoint3 seg = a_p1 - a_p0;
		const float segLen = seg.Length();
		const RE::NiPoint3 axis = (segLen > 1e-3f) ? (seg / segLen) : RE::NiPoint3{ 0.0f, 0.0f, 1.0f };

		RE::NiPoint3 u{}, v{};
		BuildBasis(axis, u, v);

		// End rings + mid ring
		DrawRing3D(a_dl, a_cam, a_display, a_p0, u, v, a_r0, a_col, 1.6f);
		if (segLen > 1e-3f) {
			DrawRing3D(a_dl, a_cam, a_display, a_p1, u, v, a_r1, a_col, 1.6f);
			const RE::NiPoint3 mid = (a_p0 + a_p1) * 0.5f;
			DrawRing3D(a_dl, a_cam, a_display, mid, u, v, 0.5f * (a_r0 + a_r1), a_col, 1.1f);

			// 4 longitudinal tapered meridian rails
			const RE::NiPoint3 dirs[4] = { u, -u, v, -v };
			for (const auto& d : dirs) {
				DrawSegment3D(a_dl, a_cam, a_display, a_p0 + d * a_r0, a_p1 + d * a_r1, a_col, 1.4f);
			}
		}

		// Hemispherical end-cap arcs at P0 (-axis) and P1 (+axis)
		DrawHemisphereArc3D(a_dl, a_cam, a_display, a_p0, u, -axis, a_r0, a_col, 1.2f);
		DrawHemisphereArc3D(a_dl, a_cam, a_display, a_p0, v, -axis, a_r0, a_col, 1.2f);
		DrawHemisphereArc3D(a_dl, a_cam, a_display, a_p1, u, axis, a_r1, a_col, 1.2f);
		DrawHemisphereArc3D(a_dl, a_cam, a_display, a_p1, v, axis, a_r1, a_col, 1.2f);

		// High-visibility collision margin outer shell (rings, rails, and end-cap arcs)
		if (a_showMargin && a_margin > 0.05f) {
			const float mr0 = a_r0 + a_margin;
			const float mr1 = a_r1 + a_margin;
			DrawRing3D(a_dl, a_cam, a_display, a_p0, u, v, mr0, a_marginCol, 1.4f, true);
			if (segLen > 1e-3f) {
				DrawRing3D(a_dl, a_cam, a_display, a_p1, u, v, mr1, a_marginCol, 1.4f, true);
				const RE::NiPoint3 mid = (a_p0 + a_p1) * 0.5f;
				DrawRing3D(a_dl, a_cam, a_display, mid, u, v, 0.5f * (mr0 + mr1), a_marginCol, 1.2f, true);
				const RE::NiPoint3 dirs[4] = { u, -u, v, -v };
				for (const auto& d : dirs) {
					DrawSegment3D(a_dl, a_cam, a_display, a_p0 + d * mr0, a_p1 + d * mr1, a_marginCol, 1.2f);
				}
			}
			DrawHemisphereArc3D(a_dl, a_cam, a_display, a_p0, u, -axis, mr0, a_marginCol, 1.15f);
			DrawHemisphereArc3D(a_dl, a_cam, a_display, a_p0, v, -axis, mr0, a_marginCol, 1.15f);
			DrawHemisphereArc3D(a_dl, a_cam, a_display, a_p1, u, axis, mr1, a_marginCol, 1.15f);
			DrawHemisphereArc3D(a_dl, a_cam, a_display, a_p1, v, axis, mr1, a_marginCol, 1.15f);
		}

		// Optional pill label at capsule midpoint
		if (a_showLabel && !a_label.empty()) {
			const RE::NiPoint3 labelPos = (a_p0 + a_p1) * 0.5f;
			ImVec2 scr{};
			if (ProjectWorldPoint(a_cam, a_display, labelPos, scr)) {
				char buf[96];
				if (a_showMargin && a_margin > 0.05f) {
					if (std::abs(a_r0 - a_r1) < 0.05f)
						std::snprintf(buf, sizeof(buf), "%s (r=%.1f+%.1f)", a_label.c_str(), a_r0, a_margin);
					else
						std::snprintf(buf, sizeof(buf), "%s (%.1f-%.1f+%.1f)", a_label.c_str(), a_r0, a_r1, a_margin);
				} else {
					if (std::abs(a_r0 - a_r1) < 0.05f)
						std::snprintf(buf, sizeof(buf), "%s (r=%.1f)", a_label.c_str(), a_r0);
					else
						std::snprintf(buf, sizeof(buf), "%s (%.1f-%.1f)", a_label.c_str(), a_r0, a_r1);
				}

				const ImVec2 textSize = ImGui::CalcTextSize(buf);
				const ImVec2 pad(4.0f, 2.0f);
				const ImVec2 boxMin(scr.x - textSize.x * 0.5f - pad.x, scr.y - textSize.y * 0.5f - pad.y);
				const ImVec2 boxMax(scr.x + textSize.x * 0.5f + pad.x, scr.y + textSize.y * 0.5f + pad.y);
				a_dl->AddRectFilled(boxMin, boxMax, IM_COL32(10, 14, 20, 175), 3.0f);
				a_dl->AddText(ImVec2(boxMin.x + pad.x, boxMin.y + pad.y), a_col, buf);
			}
		}
	}

	bool IsParticleTouchingCapsule(const float3& a_localPos, const ClothSim::ColliderRigState& a_rig, float a_margin)
	{
		const float tol = a_margin + 0.45f;
		for (uint32_t ci = 0; ci < a_rig.capsuleCount; ++ci) {
			const auto& cap = a_rig.capsules[ci];
			const float3 p0{ cap.P0Radius0.x, cap.P0Radius0.y, cap.P0Radius0.z };
			const float3 p1{ cap.P1Radius1.x, cap.P1Radius1.y, cap.P1Radius1.z };
			const float3 seg{ p1.x - p0.x, p1.y - p0.y, p1.z - p0.z };
			const float segLenSq = seg.x * seg.x + seg.y * seg.y + seg.z * seg.z;
			const float3 toP{ a_localPos.x - p0.x, a_localPos.y - p0.y, a_localPos.z - p0.z };
			const float t = segLenSq > 1e-6f ? std::clamp((toP.x * seg.x + toP.y * seg.y + toP.z * seg.z) / segLenSq, 0.0f, 1.0f) : 0.0f;
			const float cx = p0.x + seg.x * t;
			const float cy = p0.y + seg.y * t;
			const float cz = p0.z + seg.z * t;
			const float r = cap.P0Radius0.w + (cap.P1Radius1.w - cap.P0Radius0.w) * t + tol;
			const float dx = a_localPos.x - cx;
			const float dy = a_localPos.y - cy;
			const float dz = a_localPos.z - cz;
			if (dx * dx + dy * dy + dz * dz <= r * r)
				return true;
		}
		return false;
	}
}

bool ClothSimulation::IsOverlayVisible() const
{
	return loaded && settings.Enabled && simActiveThisFrame &&
	       (debugShowColliders || debugShowClothWireframe || debugShowTethers || debugShowWindVector ||
	           ClothSim::MeshConfig::GetHighlightKeyHash() != 0);
}

void ClothSimulation::DrawDebugSection()
{
	Util::DebugSection section;
	if (!section)
		return;

	section.Hint(T(TKEY("debug_hint"), "Inspect active cloth instances, toggle 3D collider/mesh overlays, and hot-reload JSON configs."));

	const uint32_t activeCount = static_cast<uint32_t>(uniqueInstances.size());
	const uint32_t cachedTopologies = static_cast<uint32_t>(topologyCache.size());
	const float culledPct = lastRawCapsuleChecks > 0 ? (100.0f * static_cast<float>(lastRawCapsuleChecks - lastKeptCapsuleChecks) / static_cast<float>(lastRawCapsuleChecks)) : 0.0f;
	ImGui::Text(T(TKEY("debug_stats"), "Active: %u | Simulated: %u / %u | Draw hits: %u | Cooked: %u | Capsules: %u (kept %u/%u, %.0f%% culled)"),
		activeCount, lastSimulatedCount, settings.MaxSimulatedInstances, lastDrawHitCount, cachedTopologies, lastCapsuleCount,
		lastKeptCapsuleChecks, lastRawCapsuleChecks, culledPct);
	if (!uniqueInstances.empty()) {
		const auto& sampleRig = uniqueInstances.front()->debugColliders;
		static constexpr const char* kWetLabels[4] = { "Dry", "Rain", "Soaked", "Drying" };
		const char* wetLabel = kWetLabels[sampleRig.wetnessSource < 4 ? sampleRig.wetnessSource : 0];
		ImGui::Text(T(TKEY("debug_world_stats"), "World: %u env planes | Water: %s | Wetness: %.0f%% (%s%s) | Forces: %u"),
			sampleRig.envPlaneCount,
			sampleRig.waterParams.w > 0.5f ? "Submerged/Near" : "Dry",
			sampleRig.wetness * 100.0f,
			wetLabel,
			sampleRig.isSheltered ? ", Sheltered" : "",
			sampleRig.forceFieldCount);
	}
	ImGui::Text(T(TKEY("debug_config_stats"), "Configs: %zu materials | %zu collider rigs | %u equipment rules | %u masks"),
		configRegistry.GetMaterialNames().size(), configRegistry.GetColliderRigNames().size(),
		configRegistry.GetEquipmentRuleCount(), configRegistry.GetLoadedMaskCount());

	ImGui::SeparatorText(T(TKEY("debug_perf_header"), "Performance Tracker"));
	if (globals::profiler) {
		globals::profiler->KeepActive(4);
	}
	ImGui::Checkbox(T(TKEY("debug_perf_bg"), "Keep Profiler Active (Background)"), &debugTrackPerformance);
	ImGui::Checkbox(T(TKEY("debug_legacy_solver"), "Use Legacy Multi-Dispatch Solver (A/B)"), &debugForceLegacySolver);
	if (Util::Button(T(TKEY("debug_log_perf"), "Log Performance Report"))) {
		LogPerformanceReport();
	}
	ImGui::SameLine();
	if (Util::Button(T(TKEY("debug_clear_perf"), "Reset Perf History")) && globals::profiler) {
		globals::profiler->ClearTimersForFeature("ClothSimulation");
	}
	ImGui::Text(T(TKEY("debug_perf_counts"), "Mode: %s | Dispatches/f: %u | Particles: %u | Constraints: %u | Finalize verts: %u"),
		debugForceLegacySolver ? "Legacy" : "Fused LDS",
		lastDispatchCount, lastTotalActiveParticles, lastTotalConstraints, lastTotalFinalizeVerts);
	ImGui::Text(T(TKEY("debug_perf_begindraw"), "BeginDraw hook CPU: %.4f ms (last frame)"), lastBeginDrawMs);

	if (globals::profiler) {
		static std::vector<Profiler::TimerResult> cachedStats;
		static double lastRefreshTime = -1.0;
		const double now = ImGui::GetTime();
		if (lastRefreshTime < 0.0 || now - lastRefreshTime >= 0.25) {
			cachedStats = globals::profiler->GetStatistics("ClothSimulation::");
			lastRefreshTime = now;
		}
		if (!cachedStats.empty()) {
			float totalGpuAvg = 0.0f, totalGpuP95 = 0.0f;
			float totalCpuAvg = 0.0f, totalCpuP95 = 0.0f;
			for (const auto& s : cachedStats) {
				std::string_view shortLabel = s.name;
				if (const auto pos = shortLabel.find("::"); pos != std::string_view::npos)
					shortLabel.remove_prefix(pos + 2);
				ImGui::Text(T(TKEY("debug_perf_row"), "  %.*s: GPU %.3f ms (p95 %.3f) | CPU %.3f ms (p95 %.3f)"),
					static_cast<int>(shortLabel.size()), shortLabel.data(),
					s.avgMs, s.p95Ms, s.cpuAvgMs, s.cpuP95Ms);
				totalGpuAvg += s.avgMs;
				totalGpuP95 += s.p95Ms;
				totalCpuAvg += s.cpuAvgMs;
				totalCpuP95 += s.cpuP95Ms;
			}
			const float perClothGpuUs = lastSimulatedCount > 0 ? (totalGpuAvg * 1000.0f / static_cast<float>(lastSimulatedCount)) : 0.0f;
			const float perClothCpuUs = lastSimulatedCount > 0 ? (totalCpuAvg * 1000.0f / static_cast<float>(lastSimulatedCount)) : 0.0f;
			ImGui::Text(T(TKEY("debug_perf_total"), "  TOTAL: GPU %.3f ms (p95 %.3f, %.1f us/cloth) | CPU %.3f ms (p95 %.3f, %.1f us/cloth)"),
				totalGpuAvg, totalGpuP95, perClothGpuUs, totalCpuAvg, totalCpuP95, perClothCpuUs);
		}
	}

	ImGui::SeparatorText(T(TKEY("debug_smp_header"), "HDT-SMP Runtime Bridge"));
	ImGui::Text(T(TKEY("debug_smp_status"), "FSMP: %s | Bridge: %s | Cached XMLs: %u | Disabled: %u (%u bones)"),
		smpHandoff.IsFsmpDetected() ? "Detected" : "Not Found",
		smpHandoff.IsUsingMeshOwnerApi() ? "IMeshOwner (v2)" : "DynamicHDT (Swap/Toggle)",
		smpImporter.GetCachedProfileCount(),
		smpHandoff.GetDisabledEntryCount(),
		smpHandoff.GetFrozenBoneCount());
	if (Util::Button(T(TKEY("debug_smp_restore"), "Restore FSMP CPU Physics"))) {
		smpHandoff.RestoreAllSmpPhysics();
	}
	ImGui::SameLine();
	if (Util::Button(T(TKEY("debug_smp_clear_cache"), "Clear SMP Cache & Recook"))) {
		smpImporter.ClearDiskCache();
		ReloadConfigsAndRecook();
	}

	ImGui::SeparatorText(T(TKEY("debug_visuals_header"), "3D Debug Visualizations"));
	ImGui::Checkbox(T(TKEY("debug_show_colliders"), "Show Body Colliders (3D Capsules)"), &debugShowColliders);
	if (debugShowColliders) {
		ImGui::Indent();
		ImGui::Checkbox(T(TKEY("debug_show_margin"), "Show Collision Margin Shells"), &debugShowCollisionMargin);
		ImGui::Checkbox(T(TKEY("debug_show_labels"), "Show Capsule Labels & Radii"), &debugShowColliderLabels);
		ImGui::Checkbox(T(TKEY("debug_show_world_colliders"), "Show World & Water Colliders"), &debugShowWorldColliders);
		ImGui::Unindent();
	}
	ImGui::Checkbox(T(TKEY("debug_show_wireframe"), "Show Live Cloth Mesh & Contacts"), &debugShowClothWireframe);
	ImGui::Checkbox(T(TKEY("debug_show_tethers"), "Show LRA Tethers"), &debugShowTethers);
	ImGui::Checkbox(T(TKEY("debug_show_wind"), "Show 3D Wind Vector"), &debugShowWindVector);

	ImGui::SeparatorText(T(TKEY("debug_sim_controls"), "Simulation Diagnostics"));
	ImGui::Checkbox(T(TKEY("debug_bypass_sim"), "Bypass Physics (Snap to Skinned Pose)"), &debugBypassSim);
	ImGui::Checkbox(T(TKEY("debug_force_wind"), "Override With Test Wind"), &debugForceTestWind);
	if (debugForceTestWind) {
		ImGui::SliderFloat(T(TKEY("debug_test_wind_speed"), "Test Wind Speed"), &debugTestWindSpeed, 0.0f, 800.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
	}
	if (Util::Button(T(TKEY("debug_reset_sim"), "Snap Cloth to Pose"))) {
		debugResetRequested = true;
	}
	ImGui::SameLine();
	if (Util::Button(T(TKEY("debug_reload_configs"), "Reload Configs & Recook"))) {
		ReloadConfigsAndRecook();
	}

	if (!uniqueInstances.empty()) {
		ImGui::SeparatorText(T(TKEY("debug_instances_header"), "Active Cloth Instances"));
		for (const auto& instPtr : uniqueInstances) {
			const auto& inst = *instPtr;
			if (!inst.topology)
				continue;
			const auto& t = *inst.topology;
			ImGui::BulletText(T(TKEY("debug_instance_detail"), "%s | parts=%zu | mat=%s | rig=%s | %.0fu | blend=%.2f"),
				inst.config.ruleName.c_str(), inst.members.size(), inst.config.material.name.c_str(),
				inst.config.colliderRigName.c_str(), inst.lastCameraDist, inst.currentBlendScale);
			ImGui::Indent();
			if (t.usedProxyMesh) {
				ImGui::Text(T(TKEY("debug_instance_proxy_row"), "Proxy: %u -> %u (%u free) | Stretch: %u (%zu col) | Bend: %u (%zu col) | Shells: %u/%u collapsed | SignedSep: %u | Morph: %s | Mask: %s"),
					t.originalSimCount, t.activeSimCount, t.freeSimCount, t.stretchConstraintCount, t.stretchBatches.size(),
					t.bendConstraintCount, t.bendBatches.size(),
					t.shellCount, t.collapsedSlaveShellCount, t.signedLayerConstraintCount,
					t.usedDynamicMorphData ? "Yes" : "No", t.usedUvMask ? "Yes" : "No");
			} else {
				ImGui::Text(T(TKEY("debug_instance_row"), "Sim: %u (%u free) | Stretch: %u (%zu col) | Bend: %u (%zu col) | Shells: %u | SignedSep: %u | Morph: %s | Mask: %s"),
					t.activeSimCount, t.freeSimCount, t.stretchConstraintCount, t.stretchBatches.size(),
					t.bendConstraintCount, t.bendBatches.size(),
					t.shellCount, t.signedLayerConstraintCount,
					t.usedDynamicMorphData ? "Yes" : "No", t.usedUvMask ? "Yes" : "No");
			}
			ImGui::Unindent();
		}
	}
}

void ClothSimulation::DrawOverlay()
{
	if (!IsOverlayVisible() || activeInstances.empty())
		return;

	auto* niCamera = GetPlayerNiCamera();
	if (!niCamera)
		return;

	const ImVec2 display = ImGui::GetIO().DisplaySize;
	if (display.x <= 0.0f || display.y <= 0.0f)
		return;

	ImDrawList* dl = ImGui::GetBackgroundDrawList();
	if (!dl)
		return;

	const size_t highlightHash = ClothSim::MeshConfig::GetHighlightKeyHash();
	bool highlightDrawn = false;
	std::unordered_set<const void*> drawnColliderActors;
	for (const auto& instPtr : uniqueInstances) {
		const auto& inst = *instPtr;
		if (!inst.simulatedThisFrame || !inst.topology)
			continue;

		const RE::NiTransform& rootWorld = inst.curRootWorld;

		// 0. Per-Mesh Config selection highlight (matches any merged member!)
		bool anyMemberHighlighted = false;
		if (highlightHash != 0) {
			for (const auto& mem : inst.members) {
				if (mem.meshKeyHash == highlightHash && mem.geometry) {
					highlightDrawn = true;
					anyMemberHighlighted = true;
					const auto& wb = mem.geometry->worldBound;
					const float r = std::clamp(wb.radius, 8.0f, 90.0f);
					const RE::NiPoint3 u{ 1.0f, 0.0f, 0.0f }, v{ 0.0f, 1.0f, 0.0f }, w{ 0.0f, 0.0f, 1.0f };
					const ImU32 hiCol = IM_COL32(255, 65, 220, 235);
					DrawRing3D(dl, niCamera, display, wb.center, u, v, r, hiCol, 2.4f, false);
					DrawRing3D(dl, niCamera, display, wb.center, u, w, r, hiCol, 2.0f, true);
					DrawRing3D(dl, niCamera, display, wb.center, v, w, r, hiCol, 2.0f, true);
				}
			}
		}

		// 0b. Soft auto-fitted petticoat / crinoline support collider overlay
		if (inst.debugPetticoatActive && (debugShowColliders || anyMemberHighlighted)) {
			const float worldScale = std::max(rootWorld.scale, 0.01f);
			const ImU32 pettiCol = IM_COL32(255, 110, 215, 220);
			static constexpr const char* kPettiLabels[2] = { "Petticoat Upper", "Petticoat Lower" };
			for (int pc = 0; pc < 2; ++pc) {
				const auto& cap = inst.debugPetticoatCapsules[pc];
				const RE::NiPoint3 p0World = rootWorld * RE::NiPoint3(cap.P0Radius0.x, cap.P0Radius0.y, cap.P0Radius0.z);
				const RE::NiPoint3 p1World = rootWorld * RE::NiPoint3(cap.P1Radius1.x, cap.P1Radius1.y, cap.P1Radius1.z);
				DrawTaperedCapsule3D(
					dl, niCamera, display,
					p0World, cap.P0Radius0.w * worldScale,
					p1World, cap.P1Radius1.w * worldScale,
					0.0f, false,
					pettiCol, pettiCol,
					kPettiLabels[pc], debugShowColliderLabels);
			}
		}

		// 1. 3D Tapered Body Colliders + Floor Plane Ring (deduplicated per actor)
		if (debugShowColliders) {
			const auto* primaryGeom = !inst.members.empty() ? inst.members.front().geometry.get() : nullptr;
			const auto* skin = primaryGeom ? primaryGeom->GetGeometryRuntimeData().skinInstance.get() : nullptr;
			const void* actorKey = (skin && skin->rootParent) ? static_cast<const void*>(skin->rootParent) : static_cast<const void*>(primaryGeom);
			if (drawnColliderActors.insert(actorKey).second) {
				const auto& rig = inst.debugColliders;
				const float worldScale = std::max(rootWorld.scale, 0.01f);
				for (uint32_t ci = 0; ci < rig.capsuleCount; ++ci) {
					const auto& cap = rig.capsules[ci];
					const auto& meta = rig.debugMeta[ci];
					const RE::NiPoint3 p0World = rootWorld * RE::NiPoint3(cap.P0Radius0.x, cap.P0Radius0.y, cap.P0Radius0.z);
					const RE::NiPoint3 p1World = rootWorld * RE::NiPoint3(cap.P1Radius1.x, cap.P1Radius1.y, cap.P1Radius1.z);
					const float r0 = cap.P0Radius0.w * worldScale;
					const float r1 = cap.P1Radius1.w * worldScale;
					const float margin = inst.debugCollisionMargin * worldScale;

					const ImU32 col = GroupColor(meta.group, 225);
					const ImU32 marginCol = IM_COL32(255, 165, 45, 215);
					DrawTaperedCapsule3D(
						dl, niCamera, display,
						p0World, r0, p1World, r1,
						margin, debugShowCollisionMargin,
						col, marginCol,
						meta.label, debugShowColliderLabels);
				}

				// Subtle floor collider ring under actor feet
				const RE::NiPoint3 floorCenter = rootWorld * RE::NiPoint3(0.0f, 0.0f, rig.floorLocalZ);
				const RE::NiPoint3 floorU = NormalizeSafe(rootWorld.rotate * RE::NiPoint3(1.0f, 0.0f, 0.0f), { 1.0f, 0.0f, 0.0f });
				const RE::NiPoint3 floorV = NormalizeSafe(rootWorld.rotate * RE::NiPoint3(0.0f, 1.0f, 0.0f), { 0.0f, 1.0f, 0.0f });
				const ImU32 floorCol = IM_COL32(160, 180, 210, 120);
				DrawRing3D(dl, niCamera, display, floorCenter, floorU, floorV, 24.0f * worldScale, floorCol, 1.2f, true);
				DrawSegment3D(dl, niCamera, display, floorCenter - floorU * (14.0f * worldScale), floorCenter + floorU * (14.0f * worldScale), floorCol, 1.0f);
				DrawSegment3D(dl, niCamera, display, floorCenter - floorV * (14.0f * worldScale), floorCenter + floorV * (14.0f * worldScale), floorCol, 1.0f);

				// Tier 2 & Tier 3: Havok environment contact planes & Water surface ring
				if (debugShowWorldColliders) {
					const ImU32 envCol = IM_COL32(130, 255, 110, 210);
					const float halfExt = 14.0f * worldScale;
					for (uint32_t pi = 0; pi < rig.envPlaneCount; ++pi) {
						const auto& meta = rig.envPlaneDebug[pi];
						const RE::NiPoint3 cWorld = rootWorld * RE::NiPoint3(meta.centerLocal.x, meta.centerLocal.y, meta.centerLocal.z);
						const RE::NiPoint3 nWorld = NormalizeSafe(rootWorld.rotate * RE::NiPoint3(meta.normalLocal.x, meta.normalLocal.y, meta.normalLocal.z), { 0.0f, 0.0f, 1.0f });
						RE::NiPoint3 u{}, v{};
						BuildBasis(nWorld, u, v);
						const RE::NiPoint3 c0 = cWorld + u * halfExt + v * halfExt;
						const RE::NiPoint3 c1 = cWorld - u * halfExt + v * halfExt;
						const RE::NiPoint3 c2 = cWorld - u * halfExt - v * halfExt;
						const RE::NiPoint3 c3 = cWorld + u * halfExt - v * halfExt;
						DrawSegment3D(dl, niCamera, display, c0, c1, envCol, 1.8f);
						DrawSegment3D(dl, niCamera, display, c1, c2, envCol, 1.8f);
						DrawSegment3D(dl, niCamera, display, c2, c3, envCol, 1.8f);
						DrawSegment3D(dl, niCamera, display, c3, c0, envCol, 1.8f);
						DrawSegment3D(dl, niCamera, display, c0, c2, envCol, 1.0f);
						DrawSegment3D(dl, niCamera, display, c1, c3, envCol, 1.0f);
						// Outward normal arrow
						DrawSegment3D(dl, niCamera, display, cWorld, cWorld + nWorld * (12.0f * worldScale), envCol, 2.2f);
						if (debugShowColliderLabels && !meta.label.empty()) {
							ImVec2 scr{};
							if (ProjectWorldPoint(niCamera, display, cWorld + nWorld * (6.0f * worldScale), scr)) {
								const ImVec2 ts = ImGui::CalcTextSize(meta.label.c_str());
								dl->AddRectFilled(ImVec2(scr.x - ts.x * 0.5f - 4.0f, scr.y - ts.y * 0.5f - 2.0f),
									ImVec2(scr.x + ts.x * 0.5f + 4.0f, scr.y + ts.y * 0.5f + 2.0f),
									IM_COL32(12, 22, 12, 185), 3.0f);
								dl->AddText(ImVec2(scr.x - ts.x * 0.5f, scr.y - ts.y * 0.5f), envCol, meta.label.c_str());
							}
						}
					}

					if (rig.waterParams.w > 0.5f) {
						const RE::NiPoint3 waterCenter = rootWorld * RE::NiPoint3(0.0f, 0.0f, rig.waterParams.x);
						const ImU32 waterCol = IM_COL32(45, 195, 255, 225);
						DrawRing3D(dl, niCamera, display, waterCenter, floorU, floorV, 34.0f * worldScale, waterCol, 2.2f, false);
						DrawRing3D(dl, niCamera, display, waterCenter, floorU, floorV, 20.0f * worldScale, waterCol, 1.4f, true);
						if (debugShowColliderLabels) {
							ImVec2 scr{};
							if (ProjectWorldPoint(niCamera, display, waterCenter + floorU * (28.0f * worldScale), scr)) {
								const char* lbl = "Water Surface";
								const ImVec2 ts = ImGui::CalcTextSize(lbl);
								dl->AddRectFilled(ImVec2(scr.x - ts.x * 0.5f - 4.0f, scr.y - ts.y * 0.5f - 2.0f),
									ImVec2(scr.x + ts.x * 0.5f + 4.0f, scr.y + ts.y * 0.5f + 2.0f),
									IM_COL32(8, 22, 34, 190), 3.0f);
								dl->AddText(ImVec2(scr.x - ts.x * 0.5f, scr.y - ts.y * 0.5f), waterCol, lbl);
							}
						}
					}

					// Tier 5: Active gameplay radial blast / directional shout force fields
					for (uint32_t fi = 0; fi < rig.forceFieldCount; ++fi) {
						const auto& fm = rig.forceDebug[fi];
						const RE::NiPoint3 fOrigin = rootWorld * RE::NiPoint3(fm.originLocal.x, fm.originLocal.y, fm.originLocal.z);
						const float fRad = std::clamp(fm.radius * worldScale, 12.0f, 180.0f);
						const ImU32 fCol = fm.isDirectional ? IM_COL32(255, 165, 50, 230) : IM_COL32(255, 85, 55, 235);
						DrawRing3D(dl, niCamera, display, fOrigin, floorU, floorV, fRad * 0.35f, fCol, 2.2f, false);
						DrawRing3D(dl, niCamera, display, fOrigin, floorU, floorV, fRad * 0.7f, fCol, 1.3f, true);
						if (fm.isDirectional) {
							const RE::NiPoint3 fDir = NormalizeSafe(rootWorld.rotate * RE::NiPoint3(fm.dirLocal.x, fm.dirLocal.y, fm.dirLocal.z), floorV);
							const RE::NiPoint3 fTip = fOrigin + fDir * std::clamp(fRad * 0.6f, 24.0f, 90.0f);
							DrawSegment3D(dl, niCamera, display, fOrigin, fTip, fCol, 2.6f);
						}
						if (debugShowColliderLabels) {
							ImVec2 scr{};
							if (ProjectWorldPoint(niCamera, display, fOrigin + RE::NiPoint3(0.0f, 0.0f, 10.0f), scr)) {
								char buf[48];
								std::snprintf(buf, sizeof(buf), "%s (%.0f)", fm.isDirectional ? "Shout/Jet" : "Blast", fm.strength);
								const ImVec2 ts = ImGui::CalcTextSize(buf);
								dl->AddRectFilled(ImVec2(scr.x - ts.x * 0.5f - 4.0f, scr.y - ts.y * 0.5f - 2.0f),
									ImVec2(scr.x + ts.x * 0.5f + 4.0f, scr.y + ts.y * 0.5f + 2.0f),
									IM_COL32(34, 14, 8, 195), 3.0f);
								dl->AddText(ImVec2(scr.x - ts.x * 0.5f, scr.y - ts.y * 0.5f), fCol, buf);
							}
						}
					}
				}
			}
		}

		// 2. Live Cloth Wireframe, Pin Anchors, Capsule Contact Highlights & LRA Tethers
		if ((debugShowClothWireframe || debugShowTethers) && inst.debugParticles.size() == inst.topology->activeSimCount) {
			const auto& topo = *inst.topology;
			const size_t n = inst.debugParticles.size();

			std::vector<RE::NiPoint3> worldPts(n);
			std::vector<ImVec2> screenPts(n);
			std::vector<uint8_t> onScreen(n, 0);
			std::vector<uint8_t> inContact(n, 0);

			for (size_t i = 0; i < n; ++i) {
				const auto& p = inst.debugParticles[i].Pos;
				worldPts[i] = rootWorld * RE::NiPoint3(p.x, p.y, p.z);
				if (ProjectWorldPoint(niCamera, display, worldPts[i], screenPts[i]))
					onScreen[i] = 1;
				if (topo.debugIsFree[i]) {
					if (IsParticleTouchingCapsule({ p.x, p.y, p.z }, inst.debugColliders, inst.debugCollisionMargin))
						inContact[i] = 1;
				}
			}

			if (debugShowTethers) {
				const ImU32 tetherCol = IM_COL32(145, 110, 255, 115);
				for (const auto& [freeIdx, anchorIdx] : topo.debugTethers) {
					if (freeIdx < n && anchorIdx < n && onScreen[freeIdx] && onScreen[anchorIdx])
						dl->AddLine(screenPts[freeIdx], screenPts[anchorIdx], tetherCol, 1.0f);
				}
			}

			if (debugShowClothWireframe) {
				for (const auto& [v0, v1] : topo.debugEdges) {
					if (v0 >= n || v1 >= n || !onScreen[v0] || !onScreen[v1])
						continue;
					ImU32 edgeCol;
					if (inContact[v0] || inContact[v1]) {
						edgeCol = IM_COL32(255, 45, 210, 230);  // Magenta contact highlight
					} else if (!topo.debugIsFree[v0] && !topo.debugIsFree[v1]) {
						edgeCol = IM_COL32(0, 240, 255, 220);  // Pinned seam
					} else {
						const float g = 0.5f * (topo.debugGeoDistNorm[v0] + topo.debugGeoDistNorm[v1]);
						edgeCol = HeatmapColor(g, 195);
					}
					dl->AddLine(screenPts[v0], screenPts[v1], edgeCol, 1.25f);
				}

				for (size_t i = 0; i < n; ++i) {
					if (!onScreen[i])
						continue;
					if (!topo.debugIsFree[i]) {
						// Pinned boundary anchor square
						const ImVec2 pt = screenPts[i];
						dl->AddRectFilled(ImVec2(pt.x - 3.0f, pt.y - 3.0f), ImVec2(pt.x + 3.0f, pt.y + 3.0f), IM_COL32(0, 245, 255, 255));
					} else if (inContact[i]) {
						// Active capsule collision contact ring
						dl->AddCircleFilled(screenPts[i], 3.5f, IM_COL32(255, 35, 210, 255));
						dl->AddCircle(screenPts[i], 6.5f, IM_COL32(255, 160, 240, 220), 10, 1.4f);
					}
				}
			}
		}

		// 3. 3D Wind Direction & Speed Vector Arrow
		if (debugShowWindVector) {
			const RE::NiPoint3 anchor = rootWorld * RE::NiPoint3(0.0f, 0.0f, 138.0f);
			const float speed = inst.debugWindWorld.Length();
			const RE::NiPoint3 dir = NormalizeSafe(inst.debugWindWorld, { 1.0f, 0.0f, 0.0f });
			const float arrowLen = std::clamp(speed * 0.08f, 12.0f, 60.0f);
			const RE::NiPoint3 tip = anchor + dir * arrowLen;

			RE::NiPoint3 u{}, v{};
			BuildBasis(dir, u, v);
			const ImU32 windCol = IM_COL32(110, 230, 255, 245);
			DrawSegment3D(dl, niCamera, display, anchor, tip, windCol, 2.8f);
			const RE::NiPoint3 headBase = tip - dir * 8.0f;
			DrawSegment3D(dl, niCamera, display, tip, headBase + u * 4.0f, windCol, 2.2f);
			DrawSegment3D(dl, niCamera, display, tip, headBase - u * 4.0f, windCol, 2.2f);
			DrawSegment3D(dl, niCamera, display, tip, headBase + v * 4.0f, windCol, 2.2f);
			DrawSegment3D(dl, niCamera, display, tip, headBase - v * 4.0f, windCol, 2.2f);

			ImVec2 scr{};
			if (ProjectWorldPoint(niCamera, display, tip + RE::NiPoint3(0.0f, 0.0f, 6.0f), scr)) {
				char buf[64];
				std::snprintf(buf, sizeof(buf), "Wind %.0f u/s (gust %.2f)", speed, inst.debugWindGust);
				const ImVec2 ts = ImGui::CalcTextSize(buf);
				dl->AddRectFilled(ImVec2(scr.x - ts.x * 0.5f - 4.0f, scr.y - ts.y * 0.5f - 2.0f),
					ImVec2(scr.x + ts.x * 0.5f + 4.0f, scr.y + ts.y * 0.5f + 2.0f),
					IM_COL32(10, 18, 28, 190), 3.0f);
				dl->AddText(ImVec2(scr.x - ts.x * 0.5f, scr.y - ts.y * 0.5f), windCol, buf);
			}
		}
	}

	// Highlight selected non-physics mesh before it is activated
	if (highlightHash != 0 && !highlightDrawn) {
		float3 c{};
		float rawR = 0.0f;
		if (ClothSim::MeshConfig::GetHighlightWorldBounds(c, rawR)) {
			const RE::NiPoint3 center(c.x, c.y, c.z);
			const float r = std::clamp(rawR, 8.0f, 90.0f);
			const RE::NiPoint3 u{ 1.0f, 0.0f, 0.0f }, v{ 0.0f, 1.0f, 0.0f }, w{ 0.0f, 0.0f, 1.0f };
			const ImU32 hiCol = IM_COL32(255, 65, 220, 235);
			DrawRing3D(dl, niCamera, display, center, u, v, r, hiCol, 2.4f, false);
			DrawRing3D(dl, niCamera, display, center, u, w, r, hiCol, 2.0f, true);
			DrawRing3D(dl, niCamera, display, center, v, w, r, hiCol, 2.0f, true);
		}
	}
}

#undef I18N_KEY_PREFIX
