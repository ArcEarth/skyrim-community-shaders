#include "ClothMeshConfig.h"

#include "../../I18n/I18n.h"
#include "../../Menu/MenuIcons.h"
#include "../../Util.h"
#include "../../Utils/UI.h"

#include <RE/A/Actor.h>
#include <RE/B/BSFaceGenNiNode.h>
#include <RE/B/BipedAnim.h>
#include <RE/P/PlayerCharacter.h>
#include <RE/T/TESForm.h>
#include <RE/T/TESNPC.h>
#include <RE/T/TESObjectARMA.h>
#include <RE/T/TESObjectREFR.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <imgui.h>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define I18N_KEY_PREFIX "feature.cloth_simulation."

namespace ClothSim::MeshConfig
{
	namespace
	{
		constexpr const char* kFilePath = "Data/SKSE/Plugins/CommunityShaders/ClothSimulation/MeshOverrides.json";
		constexpr int kFormatVersion = 2;
		constexpr size_t kMaxCacheEntries = 4096;
		constexpr int kAutoSaveDelayFrames = 20;

		std::shared_mutex g_mutex;
		std::map<std::string, MaterialPreset> g_presets;
		std::map<std::string, MeshOverride> g_overrides;
		std::atomic<uint64_t> g_generation{ 1 };
		bool g_dirty = false;

		struct CacheEntry
		{
			uint64_t generation = 0;
			const void* name = nullptr;
			size_t keyHash = 0;
			std::string key;
			LookupResult result;
		};
		std::unordered_map<const RE::BSGeometry*, CacheEntry> g_cache;

		std::mutex g_recordsMutex;
		std::unordered_map<std::string, MeshInfo> g_records;
		std::unordered_set<const RE::BSGeometry*> g_capturedNonPhysicsGeoms;
		std::atomic<int> g_captureNonPhysicsFrames{ 0 };
		std::atomic<size_t> g_highlightHash{ 0 };
		std::atomic<bool> g_hasOverrides{ false };
		std::atomic<bool> g_autoSave{ true };
		std::atomic<int> g_autoSaveFrames{ 0 };

		constexpr int kNonPhysicsCaptureWindowFrames = 45;

		std::string ToLowerStr(std::string_view a_sv)
		{
			std::string s(a_sv);
			std::ranges::transform(s, s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
			return s;
		}

		bool IsBodyOrHeadMesh(std::string_view a_shape, std::string_view a_nif)
		{
			const std::string hay = ToLowerStr(a_shape) + "|" + ToLowerStr(a_nif);
			static constexpr const char* kTokens[] = {
				"3ba", "cbbe", "bhunp", "femalebody", "malebody",
				"femalehands", "malehands", "femalefeet", "malefeet",
				"femalehead", "malehead", "eyes", "brows", "mouth",
				"teeth", "lashes", "anus", "vagina", "genitals",
				"virtualbody", "virtualground", "schlong"
			};
			for (const char* tok : kTokens) {
				if (hay.contains(tok))
					return true;
			}
			return false;
		}

		std::vector<std::string> ExtractSkeletonBones(RE::BSGeometry* a_geometry)
		{
			std::vector<std::string> out;
			if (!a_geometry)
				return out;
			auto* skin = a_geometry->GetGeometryRuntimeData().skinInstance.get();
			if (!skin || !skin->skinData || !skin->bones)
				return out;
			const uint32_t bc = skin->skinData->GetBoneCount();
			out.reserve(bc);
			for (uint32_t b = 0; b < bc; ++b) {
				if (auto* bn = skin->bones[b]; bn && !bn->name.empty())
					out.emplace_back(bn->name.c_str());
			}
			std::sort(out.begin(), out.end());
			out.erase(std::unique(out.begin(), out.end()), out.end());
			return out;
		}

		const char* LayerCouplingModeName(LayerCouplingMode a_mode)
		{
			switch (a_mode) {
			case LayerCouplingMode::SignedSeparation:
				return "SignedSeparation";
			case LayerCouplingMode::Independent:
				return "Independent";
			default:
				return "AutoUnifiedProxy";
			}
		}

		LayerCouplingMode ParseLayerCouplingMode(std::string_view a_name)
		{
			const std::string lower = ToLowerStr(a_name);
			if (lower == "signedseparation" || lower == "signed_separation")
				return LayerCouplingMode::SignedSeparation;
			if (lower == "independent")
				return LayerCouplingMode::Independent;
			return LayerCouplingMode::AutoUnifiedProxy;
		}

		const char* SelfCollisionModeName(SelfCollisionMode a_mode)
		{
			switch (a_mode) {
			case SelfCollisionMode::PointPoint:
				return "PointPoint";
			case SelfCollisionMode::PointTriangle:
				return "PointTriangle";
			default:
				return "Off";
			}
		}

		SelfCollisionMode ParseSelfCollisionMode(std::string_view a_name)
		{
			const std::string lower = ToLowerStr(a_name);
			if (lower == "pointpoint" || lower == "point_point" || lower == "point")
				return SelfCollisionMode::PointPoint;
			if (lower == "pointtriangle" || lower == "point_triangle" || lower == "triangle")
				return SelfCollisionMode::PointTriangle;
			return SelfCollisionMode::Off;
		}

		const char* PinModeJsonName(PinMode a_mode)
		{
			return a_mode == PinMode::TopZ ? "TopZ" : "PinBones";
		}

		PinMode ParsePinSetupMode(std::string_view a_name)
		{
			const std::string lower = ToLowerStr(a_name);
			if (lower == "topz" || lower == "top_z")
				return PinMode::TopZ;
			return PinMode::PinBones;
		}

		bool ContainsBoneCI(const std::vector<std::string>& a_list, std::string_view a_bone)
		{
			const std::string target = ToLowerStr(a_bone);
			for (const auto& b : a_list) {
				if (ToLowerStr(b) == target)
					return true;
			}
			return false;
		}

		void ApplyPinPresetBones(const std::vector<std::string>& a_availBones, std::vector<std::string>& a_outPins, bool a_upperBody)
		{
			a_outPins.clear();
			static constexpr const char* kCapeTokens[] = { "head", "neck", "clavicle", "spine2", "upperarm", "pauldron" };
			static constexpr const char* kSkirtTokens[] = { "pelvis", "spine", "belly", "butt" };
			const auto addMatching = [&](const auto& tokens) {
				for (const auto& bn : a_availBones) {
					const std::string low = ToLowerStr(bn);
					for (const char* tok : tokens) {
						if (low.contains(tok)) {
							a_outPins.push_back(bn);
							break;
						}
					}
				}
			};
			if (a_upperBody)
				addMatching(kCapeTokens);
			else
				addMatching(kSkirtTokens);
		}

		std::string NormalizePath(std::string_view a_path)
		{
			if (a_path.empty())
				return {};
			std::string path(a_path);
			std::ranges::transform(path, path.begin(), [](unsigned char c) { return c == '\\' ? '/' : static_cast<char>(std::tolower(c)); });
			if (path.starts_with("data/"))
				path.erase(0, 5);
			if (path.starts_with("meshes/"))
				path.erase(0, 7);
			return path;
		}

		bool TryParseArmaNodeName(std::string_view a_name, RE::FormID& a_outArmaId, int& a_outSex)
		{
			const size_t openParen = a_name.find('(');
			if (openParen == std::string_view::npos)
				return false;
			const size_t closeParen = a_name.find(')', openParen + 1);
			if (closeParen == std::string_view::npos || closeParen - openParen != 9)
				return false;
			const std::string_view hexView = a_name.substr(openParen + 1, 8);
			for (char c : hexView) {
				if (!std::isxdigit(static_cast<unsigned char>(c)))
					return false;
			}
			try {
				a_outArmaId = static_cast<RE::FormID>(std::stoul(std::string(hexView), nullptr, 16));
			} catch (...) {
				return false;
			}
			a_outSex = 1;
			const size_t openBracket = a_name.find('[', closeParen + 1);
			if (openBracket != std::string_view::npos && openBracket + 2 < a_name.size() && a_name[openBracket + 2] == ']') {
				if (a_name[openBracket + 1] == '0')
					a_outSex = 0;
				else if (a_name[openBracket + 1] == '1')
					a_outSex = 1;
			}
			return a_outArmaId != 0;
		}

		bool Within(const RE::NiAVObject* a_object, const RE::NiAVObject* a_root)
		{
			for (auto* cur = a_object; cur; cur = cur->parent) {
				if (cur == a_root)
					return true;
			}
			return false;
		}

		std::string ReferenceName(RE::TESObjectREFR* a_ref)
		{
			if (!a_ref)
				return {};
			if (const char* name = a_ref->GetDisplayFullName(); name && *name)
				return name;
			if (const auto* base = a_ref->GetBaseObject()) {
				if (const char* name = base->GetName(); name && *name)
					return name;
			}
			return std::format("{:08X}", a_ref->GetFormID());
		}

		size_t HashKey(const std::string& a_key)
		{
			return std::hash<std::string>{}(a_key);
		}

		void SanitizeMaterial(MaterialPreset& m)
		{
			m.stretchCompliance = Util::ClampFinite(m.stretchCompliance, 0.00001f, 0.0f, 0.001f);
			m.bendCompliance = Util::ClampFinite(m.bendCompliance, 0.000015f, 0.0f, 0.002f);
			m.damping = Util::ClampFinite(m.damping, 1.5f, 0.0f, 8.0f);
			m.inertiaScale = Util::ClampFinite(m.inertiaScale, 0.65f, 0.0f, 1.0f);
			m.dragCoeff = Util::ClampFinite(m.dragCoeff, 1.0f, 0.0f, 8.0f);
			m.liftCoeff = Util::ClampFinite(m.liftCoeff, 0.5f, 0.0f, 6.0f);
			m.animDrive = Util::ClampFinite(m.animDrive, 1.5f, 0.0f, 30.0f);
			m.friction = Util::ClampFinite(m.friction, 0.30f, 0.0f, 0.95f);
			m.gravityScale = Util::ClampFinite(m.gravityScale, 1.0f, 0.0f, 3.0f);
			m.windScale = Util::ClampFinite(m.windScale, 0.5f, 0.0f, 3.0f);
			m.maxDistScale = Util::ClampFinite(m.maxDistScale, 1.25f, 0.1f, 3.0f);
			m.tetherSlack = Util::ClampFinite(m.tetherSlack, 0.08f, 0.0f, 0.5f);
			m.backstopStrength = Util::ClampFinite(m.backstopStrength, 0.0f, 0.0f, 1.0f);
			m.petticoatStrength = Util::ClampFinite(m.petticoatStrength, 0.0f, 0.0f, 1.0f);
			m.petticoatFullness = Util::ClampFinite(m.petticoatFullness, 1.0f, 0.5f, 1.5f);
			m.selfCollisionThickness = Util::ClampFinite(m.selfCollisionThickness, 0.85f, 0.1f, 3.0f);
			m.selfCollisionFriction = Util::ClampFinite(m.selfCollisionFriction, 0.25f, 0.0f, 1.0f);
			m.selfCollisionStiffness = Util::ClampFinite(m.selfCollisionStiffness, 0.50f, 0.05f, 1.0f);
		}

		nlohmann::json MaterialToJson(const MaterialPreset& m)
		{
			return {
				{ "name", m.name },
				{ "stretchCompliance", m.stretchCompliance },
				{ "bendCompliance", m.bendCompliance },
				{ "damping", m.damping },
				{ "inertiaScale", m.inertiaScale },
				{ "dragCoeff", m.dragCoeff },
				{ "liftCoeff", m.liftCoeff },
				{ "animDrive", m.animDrive },
				{ "friction", m.friction },
				{ "gravityScale", m.gravityScale },
				{ "windScale", m.windScale },
				{ "maxDistScale", m.maxDistScale },
				{ "tetherSlack", m.tetherSlack },
				{ "backstopStrength", m.backstopStrength },
				{ "doubleShellCoupling", m.doubleShellCoupling },
				{ "layerCouplingMode", LayerCouplingModeName(m.layerCouplingMode) },
				{ "petticoatStrength", m.petticoatStrength },
				{ "petticoatFullness", m.petticoatFullness },
				{ "selfCollisionMode", SelfCollisionModeName(m.selfCollisionMode) },
				{ "selfCollisionThickness", m.selfCollisionThickness },
				{ "selfCollisionFriction", m.selfCollisionFriction },
				{ "selfCollisionStiffness", m.selfCollisionStiffness }
			};
		}

		MaterialPreset MaterialFromJson(const nlohmann::json& j, const MaterialPreset& a_fallback = {})
		{
			MaterialPreset m = a_fallback;
			if (!j.is_object())
				return m;
			m.name = j.value("name", m.name);
			m.stretchCompliance = j.value("stretchCompliance", m.stretchCompliance);
			m.bendCompliance = j.value("bendCompliance", m.bendCompliance);
			m.damping = j.value("damping", m.damping);
			m.inertiaScale = j.value("inertiaScale", m.inertiaScale);
			m.dragCoeff = j.value("dragCoeff", m.dragCoeff);
			m.liftCoeff = j.value("liftCoeff", m.liftCoeff);
			m.animDrive = j.value("animDrive", m.animDrive);
			m.friction = j.value("friction", m.friction);
			m.gravityScale = j.value("gravityScale", m.gravityScale);
			m.windScale = j.value("windScale", m.windScale);
			m.maxDistScale = j.value("maxDistScale", m.maxDistScale);
			m.tetherSlack = j.value("tetherSlack", m.tetherSlack);
			m.backstopStrength = j.value("backstopStrength", m.backstopStrength);
			m.doubleShellCoupling = j.value("doubleShellCoupling", m.doubleShellCoupling);
			if (j.contains("layerCouplingMode") && j["layerCouplingMode"].is_string())
				m.layerCouplingMode = ParseLayerCouplingMode(j["layerCouplingMode"].get<std::string>());
			m.petticoatStrength = j.value("petticoatStrength", m.petticoatStrength);
			m.petticoatFullness = j.value("petticoatFullness", m.petticoatFullness);
			if (j.contains("selfCollisionMode") && j["selfCollisionMode"].is_string())
				m.selfCollisionMode = ParseSelfCollisionMode(j["selfCollisionMode"].get<std::string>());
			m.selfCollisionThickness = j.value("selfCollisionThickness", m.selfCollisionThickness);
			m.selfCollisionFriction = j.value("selfCollisionFriction", m.selfCollisionFriction);
			m.selfCollisionStiffness = j.value("selfCollisionStiffness", m.selfCollisionStiffness);
			SanitizeMaterial(m);
			return m;
		}

		void SeedDefaultPresetsLocked()
		{
			auto addIfMissing = [](const std::string& a_name, MaterialPreset m) {
				m.name = a_name;
				if (!g_presets.contains(a_name))
					g_presets.emplace(a_name, m);
			};

			MaterialPreset silk{};
			silk.stretchCompliance = 0.00001f;
			silk.bendCompliance = 0.000090f;
			silk.damping = 0.85f;
			silk.inertiaScale = 0.85f;
			silk.dragCoeff = 2.0f;
			silk.liftCoeff = 1.6f;
			silk.animDrive = 0.0f;
			silk.friction = 0.15f;
			silk.gravityScale = 0.85f;
			silk.windScale = 1.15f;
			silk.maxDistScale = 1.80f;
			addIfMissing("Silk", silk);

			MaterialPreset linen{};
			linen.stretchCompliance = 0.00001f;
			linen.bendCompliance = 0.000030f;
			linen.damping = 1.50f;
			linen.inertiaScale = 0.72f;
			linen.dragCoeff = 1.35f;
			linen.liftCoeff = 0.90f;
			linen.animDrive = 0.6f;
			linen.friction = 0.25f;
			linen.gravityScale = 1.0f;
			linen.windScale = 0.70f;
			linen.maxDistScale = 1.45f;
			addIfMissing("Linen", linen);

			MaterialPreset wool{};
			wool.stretchCompliance = 0.000008f;
			wool.bendCompliance = 0.000015f;
			wool.damping = 2.40f;
			wool.inertiaScale = 0.62f;
			wool.dragCoeff = 0.95f;
			wool.liftCoeff = 0.55f;
			wool.animDrive = 1.5f;
			wool.friction = 0.35f;
			wool.gravityScale = 1.10f;
			wool.windScale = 0.45f;
			wool.maxDistScale = 1.25f;
			addIfMissing("Wool Cape", wool);

			MaterialPreset leather{};
			leather.stretchCompliance = 0.000005f;
			leather.bendCompliance = 0.000004f;
			leather.damping = 3.60f;
			leather.inertiaScale = 0.48f;
			leather.dragCoeff = 0.60f;
			leather.liftCoeff = 0.28f;
			leather.animDrive = 4.2f;
			leather.friction = 0.45f;
			leather.gravityScale = 1.20f;
			leather.windScale = 0.25f;
			leather.maxDistScale = 0.95f;
			addIfMissing("Heavy Leather", leather);

			MaterialPreset tasset{};
			tasset.stretchCompliance = 0.000002f;
			tasset.bendCompliance = 0.000002f;
			tasset.damping = 4.50f;
			tasset.inertiaScale = 0.38f;
			tasset.dragCoeff = 0.45f;
			tasset.liftCoeff = 0.18f;
			tasset.animDrive = 8.5f;
			tasset.friction = 0.55f;
			tasset.gravityScale = 1.30f;
			tasset.windScale = 0.15f;
			tasset.maxDistScale = 0.75f;
			addIfMissing("Armored Tasset", tasset);

			MaterialPreset hair{};
			hair.stretchCompliance = 0.00001f;
			hair.bendCompliance = 0.000050f;
			hair.damping = 1.80f;
			hair.inertiaScale = 0.75f;
			hair.dragCoeff = 1.20f;
			hair.liftCoeff = 0.70f;
			hair.animDrive = 2.0f;
			hair.friction = 0.20f;
			hair.gravityScale = 0.95f;
			hair.windScale = 0.55f;
			hair.maxDistScale = 1.20f;
			addIfMissing("Hair", hair);
		}

		const char* ModeName(Mode a_mode)
		{
			switch (a_mode) {
			case Mode::Preset:
				return "Preset";
			case Mode::Custom:
				return "Custom";
			case Mode::Disabled:
				return "Disabled";
			default:
				return "Automatic";
			}
		}

		Mode ParseMode(const std::string& a_name)
		{
			if (a_name == "Preset")
				return Mode::Preset;
			if (a_name == "Custom")
				return Mode::Custom;
			if (a_name == "Disabled")
				return Mode::Disabled;
			return Mode::Automatic;
		}

		void MarkChangedLocked()
		{
			g_dirty = true;
			g_hasOverrides = !g_overrides.empty();
			++g_generation;
			if (g_autoSave.load(std::memory_order_relaxed)) {
				g_autoSaveFrames.store(kAutoSaveDelayFrames, std::memory_order_relaxed);
			}
		}

		LookupResult ResolveKeyLocked(const std::string& a_key)
		{
			auto it = g_overrides.find(a_key);
			if (it == g_overrides.end()) {
				const auto sep = a_key.find('|');
				if (sep != std::string::npos) {
					const auto wildcard = a_key.substr(0, sep) + "|*";
					it = g_overrides.find(wildcard);
				}
			}
			LookupResult res{};
			if (it == g_overrides.end())
				return res;

			const auto& ov = it->second;
			res.pinSetup = ov.pinSetup;
			res.allowSiblingMerge = ov.allowSiblingMerge;
			switch (ov.mode) {
			case Mode::Disabled:
				res.kind = LookupKind::Disabled;
				break;
			case Mode::Preset:
				if (auto pit = g_presets.find(ov.preset); pit != g_presets.end()) {
					res.kind = LookupKind::Params;
					res.params = pit->second;
				}
				break;
			case Mode::Custom:
				res.kind = LookupKind::Params;
				res.params = ov.custom;
				break;
			default:
				break;
			}
			return res;
		}

		MeshOverride GetOverride(const std::string& a_key)
		{
			std::shared_lock lock(g_mutex);
			const auto it = g_overrides.find(a_key);
			return it != g_overrides.end() ? it->second : MeshOverride{};
		}

		void SetOverride(const std::string& a_key, MeshOverride a_ov)
		{
			std::unique_lock lock(g_mutex);
			if (a_ov.mode == Mode::Automatic && !a_ov.pinSetup.enabled && a_ov.allowSiblingMerge)
				g_overrides.erase(a_key);
			else
				g_overrides[a_key] = std::move(a_ov);
			MarkChangedLocked();
		}

		std::vector<std::string> GetMergedSiblingKeys(const std::string& a_key)
		{
			std::scoped_lock lock(g_recordsMutex);
			if (auto it = g_records.find(a_key); it != g_records.end() && it->second.mergedPartCount > 1)
				return it->second.mergedSiblingKeys;
			return {};
		}

		void SyncMergedSiblings(const std::string& a_sourceKey, const MeshOverride& a_ov)
		{
			if (!a_ov.allowSiblingMerge || a_ov.mode == Mode::Disabled)
				return;
			const auto siblingKeys = GetMergedSiblingKeys(a_sourceKey);
			if (siblingKeys.size() <= 1)
				return;
			std::unique_lock lock(g_mutex);
			bool anyChanged = false;
			for (const auto& sibKey : siblingKeys) {
				if (sibKey == a_sourceKey)
					continue;
				auto it = g_overrides.find(sibKey);
				MeshOverride sibOv = (it != g_overrides.end()) ? it->second : MeshOverride{};
				if (!sibOv.allowSiblingMerge || sibOv.mode == Mode::Disabled || sibOv.pinSetup.enabled)
					continue;
				sibOv.mode = a_ov.mode;
				sibOv.preset = a_ov.preset;
				sibOv.custom = a_ov.custom;
				if (sibOv.mode == Mode::Automatic && !sibOv.pinSetup.enabled && sibOv.allowSiblingMerge)
					g_overrides.erase(sibKey);
				else
					g_overrides[sibKey] = std::move(sibOv);
				anyChanged = true;
			}
			if (anyChanged)
				MarkChangedLocked();
		}

		std::string UniquePresetNameLocked(const std::string& a_base)
		{
			if (!a_base.empty() && !g_presets.contains(a_base))
				return a_base;
			const std::string stem = a_base.empty() ? "Preset" : a_base;
			for (int i = 2;; ++i) {
				auto candidate = std::format("{} {}", stem, i);
				if (!g_presets.contains(candidate))
					return candidate;
			}
		}

		std::string AddPreset(const std::string& a_baseName, const MaterialPreset& a_params)
		{
			std::unique_lock lock(g_mutex);
			const std::string name = UniquePresetNameLocked(a_baseName);
			MaterialPreset copy = a_params;
			copy.name = name;
			SanitizeMaterial(copy);
			g_presets[name] = std::move(copy);
			MarkChangedLocked();
			return name;
		}

		void DeletePreset(const std::string& a_name)
		{
			std::unique_lock lock(g_mutex);
			if (g_presets.erase(a_name) == 0)
				return;
			for (auto it = g_overrides.begin(); it != g_overrides.end();) {
				if (it->second.mode == Mode::Preset && it->second.preset == a_name)
					it = g_overrides.erase(it);
				else
					++it;
			}
			MarkChangedLocked();
		}

		std::string RenamePreset(const std::string& a_old, const std::string& a_new)
		{
			std::unique_lock lock(g_mutex);
			auto it = g_presets.find(a_old);
			if (it == g_presets.end() || a_new.empty() || a_new == a_old || g_presets.contains(a_new))
				return a_old;
			MaterialPreset copy = it->second;
			copy.name = a_new;
			g_presets.erase(it);
			g_presets[a_new] = std::move(copy);
			for (auto& [k, ov] : g_overrides) {
				if (ov.mode == Mode::Preset && ov.preset == a_old)
					ov.preset = a_new;
			}
			MarkChangedLocked();
			return a_new;
		}

		// --- UI State --------------------------------------------------------------------------------

		enum class EditorTarget : int
		{
			None,
			Preset,
			MeshCustom
		};

		struct UIState
		{
			char search[128]{};
			char boneSearch[64]{};
			std::unordered_set<std::string> selectedKeys;
			std::string selectedKey;
			bool highlight = false;
			bool showNonPhysics = false;
			bool hideBodyParts = true;

			bool editorOpen = false;
			EditorTarget editorTarget = EditorTarget::None;
			std::string editorKey;
			std::string editorTitle;
			char presetNameBuf[128]{};
			MaterialPreset editorDefault{};
		};
		UIState g_ui;

		void OpenEditor(EditorTarget a_target, const std::string& a_key, const std::string& a_title, const MaterialPreset& a_default)
		{
			g_ui.editorOpen = true;
			g_ui.editorTarget = a_target;
			g_ui.editorKey = a_key;
			g_ui.editorTitle = a_title;
			g_ui.editorDefault = a_default;
			std::snprintf(g_ui.presetNameBuf, sizeof(g_ui.presetNameBuf), "%s", a_key.c_str());
		}

		template <typename TValue>
		bool DrawRevert(const char* a_id, TValue& a_val, const TValue& a_def)
		{
			if constexpr (std::is_floating_point_v<TValue>) {
				if (std::abs(a_val - a_def) < 1e-6f)
					return false;
			} else {
				if (a_val == a_def)
					return false;
			}
			ImGui::SameLine();
			if (Util::IconButton(a_id, Icons::TI(ICON_TI_RESTORE), T(TKEY("mc_revert"), "Revert to initial value"))) {
				a_val = a_def;
				return true;
			}
			return false;
		}

		bool DrawMaterialSliders(MaterialPreset& a_m, const MaterialPreset& a_def)
		{
			bool changed = false;
			changed |= ImGui::SliderFloat(T(TKEY("mc_damping"), "Damping"), &a_m.damping, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_damp", a_m.damping, a_def.damping);
			changed |= ImGui::SliderFloat(T(TKEY("mc_gravity"), "Gravity Scale"), &a_m.gravityScale, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_grav", a_m.gravityScale, a_def.gravityScale);
			changed |= ImGui::SliderFloat(T(TKEY("mc_wind"), "Wind Scale"), &a_m.windScale, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_wind", a_m.windScale, a_def.windScale);
			changed |= ImGui::SliderFloat(T(TKEY("mc_inertia"), "Movement Inertia"), &a_m.inertiaScale, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_iner", a_m.inertiaScale, a_def.inertiaScale);
			changed |= ImGui::SliderFloat(T(TKEY("mc_bend"), "Bend Compliance"), &a_m.bendCompliance, 0.0f, 0.002f, "%.6f", ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic);
			changed |= DrawRevert("##rev_bend", a_m.bendCompliance, a_def.bendCompliance);
			changed |= ImGui::SliderFloat(T(TKEY("mc_stretch"), "Stretch Compliance"), &a_m.stretchCompliance, 0.0f, 0.001f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_str", a_m.stretchCompliance, a_def.stretchCompliance);
			changed |= ImGui::SliderFloat(T(TKEY("mc_drag"), "Air Drag"), &a_m.dragCoeff, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_drag", a_m.dragCoeff, a_def.dragCoeff);
			changed |= ImGui::SliderFloat(T(TKEY("mc_lift"), "Air Lift"), &a_m.liftCoeff, 0.0f, 6.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_lift", a_m.liftCoeff, a_def.liftCoeff);
			changed |= ImGui::SliderFloat(T(TKEY("mc_anim"), "Animation Drive"), &a_m.animDrive, 0.0f, 30.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_anim", a_m.animDrive, a_def.animDrive);
			changed |= ImGui::SliderFloat(T(TKEY("mc_fric"), "Contact Friction"), &a_m.friction, 0.0f, 0.95f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_fric", a_m.friction, a_def.friction);
			changed |= ImGui::SliderFloat(T(TKEY("mc_maxdist"), "Max Distance Scale"), &a_m.maxDistScale, 0.1f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_maxd", a_m.maxDistScale, a_def.maxDistScale);
			changed |= ImGui::SliderFloat(T(TKEY("mc_tether"), "Tether Slack"), &a_m.tetherSlack, 0.0f, 0.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_teth", a_m.tetherSlack, a_def.tetherSlack);
			changed |= ImGui::SliderFloat(T(TKEY("mc_backstop"), "Backstop Strength"), &a_m.backstopStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			changed |= DrawRevert("##rev_back", a_m.backstopStrength, a_def.backstopStrength);

			ImGui::SeparatorText(T(TKEY("mc_layers_section"), "Multi-Layer & Dress Support"));
			int layerIdx = static_cast<int>(a_m.layerCouplingMode);
			const char* layerLabels[3] = {
				T(TKEY("mc_layer_auto"), "Auto (Unified Proxy)"),
				T(TKEY("mc_layer_signed"), "Signed Separation"),
				T(TKEY("mc_layer_indep"), "Independent")
			};
			if (ImGui::Combo(T(TKEY("mc_layer_mode"), "Layer Coupling"), &layerIdx, layerLabels, 3)) {
				a_m.layerCouplingMode = static_cast<LayerCouplingMode>(std::clamp(layerIdx, 0, 2));
				changed = true;
			}
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("mc_layer_mode_tooltip"), "Auto (Unified Proxy) binds stacked dress tiers and inner linings to one shared proxy cage to prevent clipping. Signed Separation simulates layers separately with one-sided push-out. Independent runs legacy simulation."));
			}
			changed |= DrawRevert("##rev_lmode", a_m.layerCouplingMode, a_def.layerCouplingMode);
			if (a_m.layerCouplingMode == LayerCouplingMode::Independent) {
				changed |= ImGui::Checkbox(T(TKEY("mc_double_shell"), "Double-Shell Coupling"), &a_m.doubleShellCoupling);
				changed |= DrawRevert("##rev_ds", a_m.doubleShellCoupling, a_def.doubleShellCoupling);
			}
			changed |= ImGui::SliderFloat(T(TKEY("mc_petti_strength"), "Petticoat Support"), &a_m.petticoatStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("mc_petti_strength_tooltip"), "Activates an auto-fitted soft 2-tier tapered petticoat collider under long dresses to hold bell volume while still allowing folds and stride motion."));
			}
			changed |= DrawRevert("##rev_pstr", a_m.petticoatStrength, a_def.petticoatStrength);
			changed |= ImGui::SliderFloat(T(TKEY("mc_petti_full"), "Support Fullness"), &a_m.petticoatFullness, 0.5f, 1.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("mc_petti_full_tooltip"), "Scales the auto-fitted petticoat radius tighter (A-line) or wider (ballgown/crinoline)."));
			}
			changed |= DrawRevert("##rev_pful", a_m.petticoatFullness, a_def.petticoatFullness);

			ImGui::SeparatorText(T(TKEY("mc_selfcol_section"), "Self-Collision (Chaos-Style)"));
			int scIdx = static_cast<int>(a_m.selfCollisionMode);
			const char* scLabels[3] = {
				T(TKEY("mc_sc_off"), "Off"),
				T(TKEY("mc_sc_point"), "Point-Point (Fast)"),
				T(TKEY("mc_sc_tri"), "Point-Triangle (Accurate)")
			};
			if (ImGui::Combo(T(TKEY("mc_sc_mode"), "Self-Collision Mode"), &scIdx, scLabels, 3)) {
				a_m.selfCollisionMode = static_cast<SelfCollisionMode>(std::clamp(scIdx, 0, 2));
				changed = true;
			}
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("mc_sc_mode_tooltip"), "Point-Point runs fast LDS sphere-sphere separation (best for single-shell capes & anti-wadding). Point-Triangle runs multi-workgroup tiled triangle checks (best for sitting, heavy folds, and multi-layer gowns)."));
			}
			changed |= DrawRevert("##rev_scmode", a_m.selfCollisionMode, a_def.selfCollisionMode);
			if (a_m.selfCollisionMode != SelfCollisionMode::Off) {
				changed |= ImGui::SliderFloat(T(TKEY("mc_sc_thk"), "Self-Collision Thickness"), &a_m.selfCollisionThickness, 0.20f, 2.50f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				changed |= DrawRevert("##rev_scthk", a_m.selfCollisionThickness, a_def.selfCollisionThickness);
				changed |= ImGui::SliderFloat(T(TKEY("mc_sc_fric"), "Self-Collision Friction"), &a_m.selfCollisionFriction, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				changed |= DrawRevert("##rev_scfric", a_m.selfCollisionFriction, a_def.selfCollisionFriction);
				changed |= ImGui::SliderFloat(T(TKEY("mc_sc_stiff"), "Self-Collision Stiffness"), &a_m.selfCollisionStiffness, 0.10f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				changed |= DrawRevert("##rev_scstiff", a_m.selfCollisionStiffness, a_def.selfCollisionStiffness);
			}
			return changed;
		}

		void DrawFloatingEditorWindow()
		{
			if (!g_ui.editorOpen || g_ui.editorTarget == EditorTarget::None)
				return;

			ImGui::SetNextWindowSize(ImVec2(420.0f, 0.0f), ImGuiCond_FirstUseEver);
			const std::string title = std::format("{}###ClothMaterialEditor",
				g_ui.editorTarget == EditorTarget::Preset ?
					T(TKEY("mc_edit_preset_title"), "Edit Cloth Preset") :
					T(TKEY("mc_edit_custom_title"), "Edit Custom Mesh Cloth"));
			if (!ImGui::Begin(title.c_str(), &g_ui.editorOpen, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse)) {
				ImGui::End();
				return;
			}

			if (g_ui.editorTarget == EditorTarget::Preset) {
				ImGui::InputText(T(TKEY("mc_preset_name"), "Preset Name"), g_ui.presetNameBuf, sizeof(g_ui.presetNameBuf));
				if (ImGui::IsItemDeactivatedAfterEdit() && g_ui.presetNameBuf[0] != '\0') {
					const std::string renamed = RenamePreset(g_ui.editorKey, g_ui.presetNameBuf);
					g_ui.editorKey = renamed;
					std::snprintf(g_ui.presetNameBuf, sizeof(g_ui.presetNameBuf), "%s", renamed.c_str());
				}
				ImGui::Separator();

				MaterialPreset mat{};
				bool exists = false;
				{
					std::shared_lock lock(g_mutex);
					if (auto it = g_presets.find(g_ui.editorKey); it != g_presets.end()) {
						mat = it->second;
						exists = true;
					}
				}
				if (exists) {
					if (DrawMaterialSliders(mat, g_ui.editorDefault)) {
						SanitizeMaterial(mat);
						std::unique_lock lock(g_mutex);
						g_presets[g_ui.editorKey] = mat;
						MarkChangedLocked();
					}
				} else {
					g_ui.editorOpen = false;
				}
			} else if (g_ui.editorTarget == EditorTarget::MeshCustom) {
				ImGui::TextDisabled("%s", g_ui.editorTitle.c_str());
				ImGui::Separator();

				MeshOverride ov = GetOverride(g_ui.editorKey);
				if (ov.mode != Mode::Custom) {
					g_ui.editorOpen = false;
				} else {
					bool ovChanged = false;
					bool mergeToggledOff = false;
					const bool prevAllowMerge = ov.allowSiblingMerge;
					if (ImGui::Checkbox(T(TKEY("mc_allow_sibling_merge"), "Allow Sibling Merge"), &ov.allowSiblingMerge)) {
						ovChanged = true;
						mergeToggledOff = prevAllowMerge && !ov.allowSiblingMerge;
					}
					if (auto _tt = Util::HoverTooltipWrapper()) {
						ImGui::Text("%s", T(TKEY("mc_allow_sibling_merge_tooltip"), "When enabled, spatially overlapping parts from the same outfit merge into one continuous simulation with welded seams. Uncheck to split this shape out independently."));
					}
					const auto mergedSibs = GetMergedSiblingKeys(g_ui.editorKey);
					if (ov.allowSiblingMerge && mergedSibs.size() > 1) {
						ImGui::SameLine();
						ImGui::TextDisabled(T(TKEY("mc_synced_siblings_fmt"), "(Synced across %zu parts)"), mergedSibs.size());
					}
					const ImGuiTreeNodeFlags pinFlags = ov.pinSetup.enabled ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None;
					if (ImGui::CollapsingHeader(T(TKEY("mc_pin_header"), "Pinning & Activation"), pinFlags)) {
						ovChanged |= ImGui::Checkbox(T(TKEY("mc_pin_enabled"), "Custom Pinning (Vanilla / Non-SMP)"), &ov.pinSetup.enabled);
						if (ov.pinSetup.enabled) {
							int pmIdx = (ov.pinSetup.pinMode == PinMode::TopZ) ? 1 : 0;
							const char* pmLabels[2] = {
								T(TKEY("mc_pin_mode_bones"), "Pin Bones"),
								T(TKEY("mc_pin_mode_topz"), "Top-Z Band")
							};
							if (ImGui::Combo(T(TKEY("mc_pin_mode"), "Pin Mode"), &pmIdx, pmLabels, 2)) {
								ov.pinSetup.pinMode = (pmIdx == 1) ? PinMode::TopZ : PinMode::PinBones;
								ovChanged = true;
							}
							if (ov.pinSetup.pinMode == PinMode::PinBones) {
								std::vector<std::string> availBones;
								{
									std::scoped_lock lock(g_recordsMutex);
									if (auto it = g_records.find(g_ui.editorKey); it != g_records.end())
										availBones = it->second.skeletonBones;
								}
								if (Util::Button(T(TKEY("mc_pin_preset_cape"), "Cape / Cloak"))) {
									ApplyPinPresetBones(availBones, ov.pinSetup.pinBones, true);
									ovChanged = true;
								}
								ImGui::SameLine();
								if (Util::Button(T(TKEY("mc_pin_preset_skirt"), "Skirt / Robe"))) {
									ApplyPinPresetBones(availBones, ov.pinSetup.pinBones, false);
									ovChanged = true;
								}
								ImGui::SameLine();
								if (Util::Button(T(TKEY("mc_pin_clear"), "Clear"))) {
									ov.pinSetup.pinBones.clear();
									ovChanged = true;
								}
								ovChanged |= ImGui::SliderFloat(T(TKEY("mc_pin_thresh"), "Pin Weight Threshold"), &ov.pinSetup.pinBoneThreshold, 0.05f, 0.95f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
								ovChanged |= ImGui::Checkbox(T(TKEY("mc_pin_req_cloth"), "Require Cloth Bones"), &ov.pinSetup.requireClothBones);

								if (availBones.size() > 12) {
									ImGui::InputTextWithHint("##bonesearch", T(TKEY("mc_bone_search_hint"), "Filter bones..."), g_ui.boneSearch, sizeof(g_ui.boneSearch));
								}
								const std::string bNeedle = ToLowerStr(g_ui.boneSearch);
								if (ImGui::BeginChild("##pinbones", ImVec2(0.0f, 140.0f), ImGuiChildFlags_Borders)) {
									if (availBones.empty()) {
										ImGui::TextDisabled("%s", T(TKEY("mc_no_bones"), "No bone list captured yet. Click Refresh List."));
									} else {
										for (const auto& bn : availBones) {
											if (!bNeedle.empty() && !ToLowerStr(bn).contains(bNeedle))
												continue;
											bool pinned = ContainsBoneCI(ov.pinSetup.pinBones, bn);
											if (ImGui::Checkbox(bn.c_str(), &pinned)) {
												if (pinned) {
													if (!ContainsBoneCI(ov.pinSetup.pinBones, bn))
														ov.pinSetup.pinBones.push_back(bn);
												} else {
													const std::string target = ToLowerStr(bn);
													std::erase_if(ov.pinSetup.pinBones, [&](const std::string& x) { return ToLowerStr(x) == target; });
												}
												ovChanged = true;
											}
										}
									}
								}
								ImGui::EndChild();
							}
						}
						ImGui::Separator();
					}
					if (DrawMaterialSliders(ov.custom, g_ui.editorDefault)) {
						SanitizeMaterial(ov.custom);
						ovChanged = true;
					}
					if (ovChanged) {
						SetOverride(g_ui.editorKey, ov);
						if (!mergeToggledOff && ov.allowSiblingMerge) {
							SyncMergedSiblings(g_ui.editorKey, ov);
						}
					}
				}
			}

			ImGui::End();
		}
	}

	// --- Public API ------------------------------------------------------------------------------

	void Load()
	{
		std::unique_lock lock(g_mutex);
		g_presets.clear();
		g_overrides.clear();
		SeedDefaultPresetsLocked();
		bool migratedLegacyBend = false;

		std::error_code ec;
		if (std::filesystem::exists(kFilePath, ec)) {
			try {
				std::ifstream in(kFilePath);
				if (in.is_open()) {
					const auto j = nlohmann::json::parse(in);
					const int loadedVer = j.value("version", 1);
					auto migrateBend = [&](MaterialPreset& m, const nlohmann::json& src) {
						if (loadedVer < 2 && src.contains("bendCompliance") && src["bendCompliance"].is_number()) {
							const float raw = src["bendCompliance"].get<float>();
							if (raw > 0.0005f) {
								m.bendCompliance = std::clamp(raw * 0.004f, 0.000002f, 0.00025f);
								migratedLegacyBend = true;
							}
						}
					};
					if (j.contains("presets") && j["presets"].is_object()) {
						for (const auto& [name, val] : j["presets"].items()) {
							MaterialPreset base = g_presets.contains(name) ? g_presets[name] : MaterialPreset{};
							MaterialPreset m = MaterialFromJson(val, base);
							migrateBend(m, val);
							m.name = name;
							g_presets[name] = std::move(m);
						}
					}
					if (j.contains("overrides") && j["overrides"].is_object()) {
						for (const auto& [key, val] : j["overrides"].items()) {
							if (!val.is_object())
								continue;
							MeshOverride ov{};
							ov.mode = ParseMode(val.value("mode", "Automatic"));
							ov.preset = val.value("preset", "");
							ov.allowSiblingMerge = val.value("allowSiblingMerge", true);
							if (val.contains("custom")) {
								ov.custom = MaterialFromJson(val["custom"]);
								migrateBend(ov.custom, val["custom"]);
							}
							if (val.contains("pinSetup") && val["pinSetup"].is_object()) {
								const auto& ps = val["pinSetup"];
								ov.pinSetup.enabled = ps.value("enabled", false);
								ov.pinSetup.pinMode = ParsePinSetupMode(ps.value("pinMode", "PinBones"));
								ov.pinSetup.pinBoneThreshold = Util::ClampFinite(ps.value("pinBoneThreshold", 0.20f), 0.20f, 0.01f, 0.99f);
								ov.pinSetup.requireClothBones = ps.value("requireClothBones", false);
								if (ps.contains("pinBones") && ps["pinBones"].is_array()) {
									for (const auto& b : ps["pinBones"]) {
										if (b.is_string())
											ov.pinSetup.pinBones.push_back(b.get<std::string>());
									}
								}
							}
							if (ov.mode != Mode::Automatic || ov.pinSetup.enabled || !ov.allowSiblingMerge)
								g_overrides[key] = std::move(ov);
						}
					}
				}
			} catch (const std::exception& e) {
				logger::warn("[ClothSimulation] Failed to load '{}': {}", kFilePath, e.what());
			}
		}

		g_dirty = false;
		if (migratedLegacyBend) {
			logger::info("[ClothSimulation] Migrated legacy MeshOverrides.json bendCompliance values to active XPBD scale (v2)");
			g_dirty = true;
		}
		g_hasOverrides = !g_overrides.empty();
		++g_generation;
		g_cache.clear();
	}

	bool Save()
	{
		nlohmann::json j;
		{
			std::shared_lock lock(g_mutex);
			j["version"] = kFormatVersion;
			nlohmann::json presetsJson = nlohmann::json::object();
			for (const auto& [name, mat] : g_presets) {
				presetsJson[name] = MaterialToJson(mat);
			}
			j["presets"] = std::move(presetsJson);

			nlohmann::json ovJson = nlohmann::json::object();
			for (const auto& [key, ov] : g_overrides) {
				nlohmann::json entry = {
					{ "mode", ModeName(ov.mode) }
				};
				if (ov.mode == Mode::Preset)
					entry["preset"] = ov.preset;
				else if (ov.mode == Mode::Custom)
					entry["custom"] = MaterialToJson(ov.custom);
				if (!ov.allowSiblingMerge)
					entry["allowSiblingMerge"] = false;
				if (ov.pinSetup.enabled) {
					entry["pinSetup"] = {
						{ "enabled", true },
						{ "pinMode", PinModeJsonName(ov.pinSetup.pinMode) },
						{ "pinBones", ov.pinSetup.pinBones },
						{ "pinBoneThreshold", ov.pinSetup.pinBoneThreshold },
						{ "requireClothBones", ov.pinSetup.requireClothBones }
					};
				}
				ovJson[key] = std::move(entry);
			}
			j["overrides"] = std::move(ovJson);
		}

		try {
			std::error_code ec;
			const std::filesystem::path path(kFilePath);
			std::filesystem::create_directories(path.parent_path(), ec);
			std::ofstream out(path, std::ios::binary | std::ios::trunc);
			if (!out.is_open())
				return false;
			out << j.dump(2);
			std::unique_lock lock(g_mutex);
			g_dirty = false;
			return true;
		} catch (const std::exception& e) {
			logger::warn("[ClothSimulation] Failed to save '{}': {}", kFilePath, e.what());
			return false;
		}
	}

	bool IsDirty()
	{
		std::shared_lock lock(g_mutex);
		return g_dirty;
	}

	uint64_t GetGeneration()
	{
		return g_generation.load(std::memory_order_acquire);
	}

	MeshInfo Describe(RE::BSGeometry* a_geometry)
	{
		MeshInfo info{};
		if (!a_geometry)
			return info;
		info.geometry = a_geometry;
		info.shapeName = a_geometry->name.c_str() ? a_geometry->name.c_str() : "";

		RE::Actor* actor = nullptr;
		RE::TESObjectREFR* worldRef = nullptr;
		bool isHead = false;
		RE::FormID armaId = 0;
		int sex = 1;
		for (auto* obj = static_cast<RE::NiAVObject*>(a_geometry); obj; obj = obj->parent) {
			if (netimmerse_cast<RE::BSFaceGenNiNode*>(obj))
				isHead = true;
			if (armaId == 0 && !obj->name.empty())
				TryParseArmaNodeName(obj->name.c_str(), armaId, sex);
			if (auto* owner = obj->GetUserData()) {
				if (auto* asActor = owner->As<RE::Actor>())
					actor = asActor;
				else if (!worldRef)
					worldRef = owner;
				break;
			}
		}

		std::string path;
		if (armaId != 0) {
			if (const auto* arma = RE::TESForm::LookupByID<RE::TESObjectARMA>(armaId)) {
				const int primary = sex == 0 ? 0 : 1;
				const auto& m0 = arma->bipedModels[primary];
				const auto& m1 = arma->bipedModels[1 - primary];
				if (m0.GetModel() && *m0.GetModel())
					path = NormalizePath(m0.GetModel());
				else if (m1.GetModel() && *m1.GetModel())
					path = NormalizePath(m1.GetModel());
			}
		}

		if (actor) {
			info.owner = ReferenceName(actor);
			if (isHead && path.empty()) {
				path = "(head)";
			} else if (path.empty()) {
				const auto* npc = actor->GetActorBase();
				const auto actorSex = npc ? npc->GetSex() : RE::SEX::kMale;
				if (const auto& biped = actor->GetBiped(false)) {
					for (uint32_t slot = 0; slot < RE::BIPED_OBJECTS::kTotal; ++slot) {
						const auto& object = biped->objects[slot];
						if (!object.partClone || !Within(a_geometry, object.partClone.get()))
							continue;
						if (object.item && object.item->GetName() && *object.item->GetName())
							info.item = object.item->GetName();
						if (object.addon) {
							const size_t idx = actorSex == RE::SEX::kFemale ? 1 : 0;
							if (object.addon->bipedModels[idx].GetModel() && *object.addon->bipedModels[idx].GetModel())
								path = NormalizePath(object.addon->bipedModels[idx].GetModel());
							else if (object.addon->bipedModels[1 - idx].GetModel() && *object.addon->bipedModels[1 - idx].GetModel())
								path = NormalizePath(object.addon->bipedModels[1 - idx].GetModel());
						}
						break;
					}
				}
			}
			if (path.empty())
				path = "(actor)";
		} else if (worldRef) {
			info.owner = ReferenceName(worldRef);
			if (auto* base = worldRef->GetBaseObject()) {
				if (auto* model = base->As<RE::TESModel>(); model && model->GetModel())
					path = NormalizePath(model->GetModel());
			}
		}

		if (path.empty())
			path = "?";
		info.nifPath = path;
		info.key = path + "|" + info.shapeName;
		return info;
	}

	size_t ComputeKeyHash(RE::BSGeometry* a_geometry)
	{
		if (!a_geometry)
			return 0;
		{
			std::shared_lock lock(g_mutex);
			if (auto it = g_cache.find(a_geometry); it != g_cache.end() && it->second.name == a_geometry->name.c_str())
				return it->second.keyHash;
		}
		return HashKey(Describe(a_geometry).key);
	}

	LookupResult Lookup(RE::BSGeometry* a_geometry)
	{
		if (!a_geometry || !g_hasOverrides.load(std::memory_order_relaxed))
			return {};

		const void* name = a_geometry->name.c_str();
		const uint64_t gen = g_generation.load(std::memory_order_acquire);
		std::string knownKey;
		size_t knownHash = 0;
		{
			std::shared_lock lock(g_mutex);
			if (auto it = g_cache.find(a_geometry); it != g_cache.end() && it->second.name == name) {
				if (it->second.generation == gen)
					return it->second.result;
				knownKey = it->second.key;
				knownHash = it->second.keyHash;
			}
		}
		if (knownKey.empty()) {
			knownKey = Describe(a_geometry).key;
			knownHash = HashKey(knownKey);
		}
		std::unique_lock lock(g_mutex);
		if (g_cache.size() > kMaxCacheEntries)
			g_cache.clear();
		CacheEntry entry{ gen, name, knownHash, knownKey, ResolveKeyLocked(knownKey) };
		const LookupResult res = entry.result;
		g_cache[a_geometry] = std::move(entry);
		return res;
	}

	void RecordActiveCloth(
		RE::BSGeometry* a_geometry,
		const std::string& a_ruleName,
		const MaterialPreset& a_effectiveMaterial,
		uint32_t a_simParticles,
		bool a_usedProxy,
		uint32_t a_mergedPartCount,
		const std::vector<std::string>& a_mergedSiblingKeys)
	{
		if (!a_geometry)
			return;
		MeshInfo info = Describe(a_geometry);
		info.sourceRule = a_ruleName;
		info.effectiveMaterial = a_effectiveMaterial;
		info.simParticles = a_simParticles;
		info.mergedPartCount = std::max(1u, a_mergedPartCount);
		info.mergedSiblingKeys = a_mergedSiblingKeys;
		info.usedProxy = a_usedProxy;
		info.isPhysicsActive = true;
		info.isBodyOrHeadPart = IsBodyOrHeadMesh(info.shapeName, info.nifPath);
		info.lastWorldCenter = float3(a_geometry->worldBound.center.x, a_geometry->worldBound.center.y, a_geometry->worldBound.center.z);
		info.lastWorldRadius = a_geometry->worldBound.radius;
		if (auto* ts = a_geometry->AsTriShape())
			info.renderVerts = ts->GetTrishapeRuntimeData().vertexCount;
		std::scoped_lock lock(g_recordsMutex);
		if (auto it = g_records.find(info.key); it != g_records.end() && !it->second.skeletonBones.empty()) {
			info.skeletonBones = std::move(it->second.skeletonBones);
		} else {
			info.skeletonBones = ExtractSkeletonBones(a_geometry);
		}
		g_records[info.key] = std::move(info);
	}

	bool ShouldCaptureNonPhysics()
	{
		return g_captureNonPhysicsFrames.load(std::memory_order_relaxed) > 0;
	}

	void RecordNonPhysicsMesh(RE::BSGeometry* a_geometry)
	{
		if (!a_geometry)
			return;
		{
			std::scoped_lock lock(g_recordsMutex);
			if (!g_capturedNonPhysicsGeoms.insert(a_geometry).second)
				return;
		}
		MeshInfo info = Describe(a_geometry);
		info.isPhysicsActive = false;
		info.isBodyOrHeadPart = IsBodyOrHeadMesh(info.shapeName, info.nifPath);
		info.skeletonBones = ExtractSkeletonBones(a_geometry);
		info.lastWorldCenter = float3(a_geometry->worldBound.center.x, a_geometry->worldBound.center.y, a_geometry->worldBound.center.z);
		info.lastWorldRadius = a_geometry->worldBound.radius;
		if (auto* ts = a_geometry->AsTriShape())
			info.renderVerts = ts->GetTrishapeRuntimeData().vertexCount;
		std::scoped_lock lock(g_recordsMutex);
		if (auto it = g_records.find(info.key); it != g_records.end()) {
			if (it->second.isPhysicsActive)
				return;
		}
		g_records[info.key] = std::move(info);
	}

	bool GetHighlightWorldBounds(float3& a_outCenter, float& a_outRadius)
	{
		const size_t hash = g_highlightHash.load(std::memory_order_relaxed);
		if (hash == 0)
			return false;
		std::scoped_lock lock(g_recordsMutex);
		for (const auto& [k, info] : g_records) {
			if (HashKey(k) == hash && info.lastWorldRadius > 0.0f) {
				a_outCenter = info.lastWorldCenter;
				a_outRadius = info.lastWorldRadius;
				return true;
			}
		}
		return false;
	}

	void OnFrame()
	{
		if (const auto capFrames = g_captureNonPhysicsFrames.load(std::memory_order_relaxed); capFrames > 0) {
			g_captureNonPhysicsFrames.store(capFrames - 1, std::memory_order_relaxed);
		}
		if (const auto frames = g_autoSaveFrames.load(std::memory_order_relaxed); frames > 0) {
			if (frames == 1) {
				g_autoSaveFrames.store(0, std::memory_order_relaxed);
				if (g_autoSave.load(std::memory_order_relaxed) && IsDirty())
					Save();
			} else {
				g_autoSaveFrames.store(frames - 1, std::memory_order_relaxed);
			}
		}
	}

	void ClearCaches()
	{
		{
			std::unique_lock lock(g_mutex);
			g_cache.clear();
		}
		std::scoped_lock lock(g_recordsMutex);
		g_records.clear();
		g_capturedNonPhysicsGeoms.clear();
	}

	size_t GetHighlightKeyHash()
	{
		return g_highlightHash.load(std::memory_order_relaxed);
	}

	void DrawUI()
	{
		if (Util::LabeledButton("##RefreshClothMeshes", Icons::TI(ICON_TI_REFRESH), T(TKEY("mc_refresh"), "Refresh List"))) {
			std::scoped_lock lock(g_recordsMutex);
			g_records.clear();
			g_capturedNonPhysicsGeoms.clear();
			if (g_ui.showNonPhysics)
				g_captureNonPhysicsFrames.store(kNonPhysicsCaptureWindowFrames, std::memory_order_relaxed);
		}
		ImGui::SameLine();
		if (ImGui::Button(T(TKEY("mc_save"), "Save"))) {
			Save();
		}
		ImGui::SameLine();
		if (ImGui::Button(T(TKEY("mc_reload"), "Reload"))) {
			Load();
		}
		ImGui::SameLine();
		bool autoSave = g_autoSave.load(std::memory_order_relaxed);
		if (ImGui::Checkbox(T(TKEY("mc_autosave"), "Auto-save"), &autoSave)) {
			g_autoSave.store(autoSave, std::memory_order_relaxed);
			if (autoSave && IsDirty())
				Save();
			else if (!autoSave)
				g_autoSaveFrames.store(0, std::memory_order_relaxed);
		}
		if (IsDirty()) {
			ImGui::SameLine();
			ImGui::TextDisabled("%s", T(TKEY("mc_unsaved"), "(unsaved changes)"));
		}

		if (ImGui::BeginTabBar("##ClothMeshCfgTabs")) {
			// --- Tab 1: Scene Cloths ---
			if (ImGui::BeginTabItem(T(TKEY("mc_tab_scene"), "Scene Cloths"))) {
				if (ImGui::Checkbox(T(TKEY("mc_show_non_phys"), "Show Non-Physics Meshes"), &g_ui.showNonPhysics)) {
					if (g_ui.showNonPhysics) {
						std::scoped_lock lock(g_recordsMutex);
						g_capturedNonPhysicsGeoms.clear();
						g_captureNonPhysicsFrames.store(kNonPhysicsCaptureWindowFrames, std::memory_order_relaxed);
					}
				}
				if (g_ui.showNonPhysics) {
					ImGui::SameLine();
					ImGui::Checkbox(T(TKEY("mc_hide_body_parts"), "Hide Body Parts"), &g_ui.hideBodyParts);
				}

				std::vector<MeshInfo> records;
				{
					std::scoped_lock lock(g_recordsMutex);
					records.reserve(g_records.size());
					for (const auto& [k, v] : g_records)
						records.push_back(v);
				}
				std::sort(records.begin(), records.end(), [](const MeshInfo& a, const MeshInfo& b) {
					if (a.isPhysicsActive != b.isPhysicsActive)
						return a.isPhysicsActive;
					return a.shapeName < b.shapeName;
				});

				std::string needle = g_ui.search;
				std::ranges::transform(needle, needle.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

				std::vector<const MeshInfo*> rows;
				for (const auto& info : records) {
					if (!info.isPhysicsActive) {
						const MeshOverride ovCheck = GetOverride(info.key);
						if (!g_ui.showNonPhysics && !ovCheck.pinSetup.enabled)
							continue;
						if (g_ui.hideBodyParts && info.isBodyOrHeadPart && !ovCheck.pinSetup.enabled)
							continue;
					}
					if (!needle.empty()) {
						std::string hay = info.key + " " + info.owner + " " + info.item + " " + info.sourceRule;
						std::ranges::transform(hay, hay.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
						if (!hay.contains(needle))
							continue;
					}
					rows.push_back(&info);
				}

				const bool allSelected = !rows.empty() && std::ranges::all_of(rows, [&](const MeshInfo* r) { return g_ui.selectedKeys.contains(r->key); });
				ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x * 0.42f);
				ImGui::InputTextWithHint("##clothsearch", T(TKEY("mc_search_hint"), "Search shape / NIF / rule"), g_ui.search, sizeof(g_ui.search));
				ImGui::SameLine();
				{
					Util::DisableGuard dg(rows.empty());
					if (Util::Button(allSelected ? T(TKEY("mc_unselect_all"), "Unselect All") : T(TKEY("mc_select_all"), "Select All"))) {
						if (allSelected) {
							for (const auto* r : rows)
								g_ui.selectedKeys.erase(r->key);
							g_ui.selectedKey = g_ui.selectedKeys.empty() ? std::string{} : *g_ui.selectedKeys.begin();
						} else {
							for (const auto* r : rows)
								g_ui.selectedKeys.insert(r->key);
							if (g_ui.selectedKey.empty())
								g_ui.selectedKey = rows.front()->key;
						}
					}
				}
				ImGui::SameLine();
				ImGui::Checkbox(T(TKEY("mc_highlight"), "Highlight selected"), &g_ui.highlight);

				std::vector<std::string> presetNames;
				{
					std::shared_lock lock(g_mutex);
					presetNames.reserve(g_presets.size());
					for (const auto& [name, p] : g_presets)
						presetNames.push_back(name);
				}

				const float tableH = ImGui::GetTextLineHeightWithSpacing() * 9.0f;
				if (ImGui::BeginTable("##clothmeshes", 4, ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_Resizable, ImVec2(0.0f, tableH))) {
					ImGui::TableSetupScrollFreeze(0, 1);
					ImGui::TableSetupColumn("##csel", ImGuiTableColumnFlags_WidthFixed | ImGuiTableColumnFlags_NoResize, ImGui::GetFrameHeight() + 4.0f);
					ImGui::TableSetupColumn(T(TKEY("mc_col_shape"), "Shape"));
					ImGui::TableSetupColumn(T(TKEY("mc_col_item"), "Rule / NIF"));
					ImGui::TableSetupColumn(T(TKEY("mc_col_material"), "Material / Mode"));
					ImGui::TableHeadersRow();

					for (const auto* info : rows) {
						ImGui::TableNextRow();
						ImGui::PushID(info->key.c_str());

						ImGui::TableSetColumnIndex(0);
						bool checked = g_ui.selectedKeys.contains(info->key);
						if (ImGui::Checkbox("##sel", &checked)) {
							if (checked) {
								g_ui.selectedKeys.insert(info->key);
								g_ui.selectedKey = info->key;
							} else {
								g_ui.selectedKeys.erase(info->key);
								if (g_ui.selectedKey == info->key)
									g_ui.selectedKey = g_ui.selectedKeys.empty() ? std::string{} : *g_ui.selectedKeys.begin();
							}
						}

						ImGui::TableSetColumnIndex(1);
						const bool isSel = g_ui.selectedKeys.contains(info->key);
						const std::string baseShape = info->shapeName.empty() ? (info->nifPath.empty() ? "(unnamed)" : info->nifPath) : info->shapeName;
						const std::string displayShape = info->mergedPartCount > 1 ? std::format("{} [x{}]", baseShape, info->mergedPartCount) : baseShape;
						if (ImGui::Selectable((displayShape + "##row").c_str(), isSel, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap)) {
							g_ui.selectedKeys.clear();
							g_ui.selectedKeys.insert(info->key);
							g_ui.selectedKey = info->key;
						}

						ImGui::TableSetColumnIndex(2);
						MeshOverride ov = GetOverride(info->key);
						const bool isInactiveNonCloth = (!info->isPhysicsActive && ov.mode == Mode::Automatic && !ov.pinSetup.enabled);
						if (isInactiveNonCloth) {
							ImGui::TextDisabled("%s", T(TKEY("mc_not_cloth"), "(not cloth)"));
						} else {
							ImGui::TextUnformatted(info->sourceRule.empty() ? info->nifPath.c_str() : info->sourceRule.c_str());
						}
						if (auto _tt = Util::HoverTooltipWrapper()) {
							if (info->isPhysicsActive) {
								ImGui::Text(T(TKEY("mc_item_tooltip"), "%s\n%s (%u sim%s)"), info->nifPath.c_str(), info->owner.c_str(), info->simParticles, info->usedProxy ? ", proxy" : "");
								if (info->mergedPartCount > 1) {
									ImGui::TextDisabled(T(TKEY("mc_merged_tooltip_fmt"), "Merged group: %u sibling parts (edits sync automatically)"), info->mergedPartCount);
								}
							} else {
								ImGui::Text(T(TKEY("mc_nonphys_tooltip"), "%s\n%s (%u verts, %zu bones)"), info->nifPath.c_str(), info->owner.c_str(), info->renderVerts, info->skeletonBones.size());
							}
						}

						ImGui::TableSetColumnIndex(3);
						std::string preview;
						if (isInactiveNonCloth)
							preview = T(TKEY("mc_mode_off_noncloth"), "Off (Not Cloth)");
						else if (ov.mode == Mode::Automatic)
							preview = T(TKEY("mc_mode_auto"), "Automatic");
						else if (ov.mode == Mode::Disabled)
							preview = T(TKEY("mc_mode_disabled"), "Disabled");
						else if (ov.mode == Mode::Preset)
							preview = ov.preset;
						else
							preview = T(TKEY("mc_mode_custom"), "Custom");

						auto enableWithPinMode = [&](PinMode a_pm) {
							MeshOverride nov{};
							nov.mode = Mode::Custom;
							{
								std::shared_lock lock(g_mutex);
								if (auto pit = g_presets.find("Wool Cape"); pit != g_presets.end())
									nov.custom = pit->second;
							}
							nov.pinSetup.enabled = true;
							nov.pinSetup.pinMode = a_pm;
							nov.pinSetup.requireClothBones = false;
							if (a_pm == PinMode::PinBones) {
								ApplyPinPresetBones(info->skeletonBones, nov.pinSetup.pinBones, true);
								if (nov.pinSetup.pinBones.empty())
									ApplyPinPresetBones(info->skeletonBones, nov.pinSetup.pinBones, false);
							}
							MaterialPreset defMat = nov.custom;
							SetOverride(info->key, std::move(nov));
							OpenEditor(EditorTarget::MeshCustom, info->key, info->shapeName.empty() ? info->key : info->shapeName, defMat);
						};

						const float btnW = ImGui::GetFrameHeight() + 6.0f;
						ImGui::SetNextItemWidth(std::max(60.0f, ImGui::GetContentRegionAvail().x - btnW));
						if (ImGui::BeginCombo("##matcombo", preview.c_str())) {
							if (!info->isPhysicsActive && !ov.pinSetup.enabled) {
								if (ImGui::Selectable(T(TKEY("mc_mode_off_noncloth"), "Off (Not Cloth)"), isInactiveNonCloth)) {
									MeshOverride nov{};
									nov.mode = Mode::Automatic;
									SetOverride(info->key, std::move(nov));
								}
								if (ImGui::Selectable(T(TKEY("mc_enable_pin_bones"), "Enable (Pin Bones)..."), false)) {
									enableWithPinMode(PinMode::PinBones);
								}
								if (ImGui::Selectable(T(TKEY("mc_enable_topz"), "Enable (Top-Z Pin)..."), false)) {
									enableWithPinMode(PinMode::TopZ);
								}
							} else {
								auto applyAll = [&](Mode a_mode, const std::string& a_preset) {
									auto applyOne = [&](const MeshInfo* t) {
										MeshOverride nov = GetOverride(t->key);
										nov.mode = a_mode;
										nov.preset = a_preset;
										if (a_mode == Mode::Custom)
											nov.custom = t->effectiveMaterial;
										SetOverride(t->key, nov);
										if (a_mode != Mode::Disabled && nov.allowSiblingMerge) {
											SyncMergedSiblings(t->key, nov);
										}
									};
									if (isSel && g_ui.selectedKeys.size() > 1) {
										for (const auto* t : rows) {
											if (g_ui.selectedKeys.contains(t->key))
												applyOne(t);
										}
									} else {
										applyOne(info);
									}
								};

								if (ImGui::Selectable(T(TKEY("mc_mode_auto"), "Automatic"), ov.mode == Mode::Automatic))
									applyAll(Mode::Automatic, {});
								if (ImGui::Selectable(T(TKEY("mc_mode_disabled"), "Disabled"), ov.mode == Mode::Disabled))
									applyAll(Mode::Disabled, {});
								if (!presetNames.empty()) {
									ImGui::Separator();
									for (const auto& name : presetNames) {
										if (ImGui::Selectable(name.c_str(), ov.mode == Mode::Preset && ov.preset == name))
											applyAll(Mode::Preset, name);
									}
								}
								ImGui::Separator();
								if (ImGui::Selectable(T(TKEY("mc_new_preset_from"), "New Preset from This..."), false)) {
									const std::string created = AddPreset(info->shapeName.empty() ? "Cloth Preset" : info->shapeName, info->effectiveMaterial);
									applyAll(Mode::Preset, created);
									OpenEditor(EditorTarget::Preset, created, created, info->effectiveMaterial);
								}
								if (ImGui::Selectable(T(TKEY("mc_mode_custom"), "Custom"), ov.mode == Mode::Custom)) {
									applyAll(Mode::Custom, {});
									OpenEditor(EditorTarget::MeshCustom, info->key, info->shapeName.empty() ? info->key : info->shapeName, info->effectiveMaterial);
								}
							}
							ImGui::EndCombo();
						}
						ImGui::SameLine();
						if (Util::IconButton("##editbtn", Icons::TI(ICON_TI_PENCIL), T(TKEY("mc_edit_params"), "Edit parameters"))) {
							if (isInactiveNonCloth) {
								enableWithPinMode(PinMode::PinBones);
							} else if (ov.mode == Mode::Preset) {
								MaterialPreset base = info->effectiveMaterial;
								{
									std::shared_lock lock(g_mutex);
									if (auto pit = g_presets.find(ov.preset); pit != g_presets.end())
										base = pit->second;
								}
								OpenEditor(EditorTarget::Preset, ov.preset, ov.preset, base);
							} else if (ov.mode == Mode::Custom) {
								OpenEditor(EditorTarget::MeshCustom, info->key, info->shapeName.empty() ? info->key : info->shapeName, ov.custom);
							} else {
								// Promote Automatic mesh straight into Custom so tuning works in one click!
								MeshOverride nov = ov;
								nov.mode = Mode::Custom;
								nov.custom = info->effectiveMaterial;
								SetOverride(info->key, nov);
								if (nov.allowSiblingMerge) {
									SyncMergedSiblings(info->key, nov);
								}
								OpenEditor(EditorTarget::MeshCustom, info->key, info->shapeName.empty() ? info->key : info->shapeName, info->effectiveMaterial);
							}
						}

						ImGui::PopID();
					}
					ImGui::EndTable();
				}

				g_highlightHash = (!g_ui.selectedKey.empty() && g_ui.highlight) ? HashKey(g_ui.selectedKey) : 0;
				ImGui::EndTabItem();
			}

			// --- Tab 2: Presets ---
			if (ImGui::BeginTabItem(T(TKEY("mc_tab_presets"), "Presets"))) {
				if (Util::Button(T(TKEY("mc_add_preset"), "+ New Preset"))) {
					MaterialPreset base{};
					const std::string created = AddPreset("New Cloth Preset", base);
					OpenEditor(EditorTarget::Preset, created, created, base);
				}

				std::vector<std::pair<std::string, MaterialPreset>> snapshot;
				{
					std::shared_lock lock(g_mutex);
					snapshot.reserve(g_presets.size());
					for (const auto& kv : g_presets)
						snapshot.push_back(kv);
				}

				const float tableH = ImGui::GetTextLineHeightWithSpacing() * 9.0f;
				if (ImGui::BeginTable("##clothpresets", 3, ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders, ImVec2(0.0f, tableH))) {
					ImGui::TableSetupScrollFreeze(0, 1);
					ImGui::TableSetupColumn(T(TKEY("mc_col_preset_name"), "Preset"));
					ImGui::TableSetupColumn(T(TKEY("mc_col_summary"), "Summary"));
					ImGui::TableSetupColumn(T(TKEY("mc_col_actions"), "Actions"), ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight() * 3.0f + 24.0f);
					ImGui::TableHeadersRow();

					for (const auto& [name, mat] : snapshot) {
						ImGui::TableNextRow();
						ImGui::PushID(name.c_str());

						ImGui::TableSetColumnIndex(0);
						ImGui::TextUnformatted(name.c_str());

						ImGui::TableSetColumnIndex(1);
						ImGui::TextDisabled(T(TKEY("mc_preset_summary_fmt"), "damp %.2f | bend %.5f | wind %.2f"), mat.damping, mat.bendCompliance, mat.windScale);

						ImGui::TableSetColumnIndex(2);
						if (Util::IconButton("##edit", Icons::TI(ICON_TI_PENCIL), T(TKEY("mc_preset_edit"), "Edit"))) {
							OpenEditor(EditorTarget::Preset, name, name, mat);
						}
						ImGui::SameLine();
						if (Util::IconButton("##dup", Icons::TI(ICON_TI_COPY), T(TKEY("mc_preset_dup"), "Duplicate"))) {
							const std::string created = AddPreset(name + " Copy", mat);
							OpenEditor(EditorTarget::Preset, created, created, mat);
						}
						ImGui::SameLine();
						if (Util::IconButton("##del", Icons::TI(ICON_TI_TRASH), T(TKEY("mc_preset_del"), "Delete preset"), false, Util::DestructiveIconColor())) {
							DeletePreset(name);
						}

						ImGui::PopID();
					}
					ImGui::EndTable();
				}
				ImGui::EndTabItem();
			}

			ImGui::EndTabBar();
		}

		DrawFloatingEditorWindow();
	}
}

#undef I18N_KEY_PREFIX
