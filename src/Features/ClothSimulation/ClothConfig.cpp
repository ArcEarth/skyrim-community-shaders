#include "ClothConfig.h"

#include "ClothSmpInterop.h"
#include "ClothTopology.h"

#include <DirectXTex.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

namespace ClothSim
{
	namespace
	{
		std::string ToLowerCopy(std::string_view a_str)
		{
			std::string out(a_str);
			std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
				return static_cast<char>(std::tolower(c));
			});
			return out;
		}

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

		bool MatchesAnyPattern(std::string_view a_text, const std::vector<std::string>& a_patterns)
		{
			if (a_text.empty())
				return false;
			for (const auto& pat : a_patterns) {
				if (!pat.empty() && ContainsCaseInsensitive(a_text, pat))
					return true;
			}
			return false;
		}

		uint64_t Fnv1aMix(uint64_t a_hash, uint64_t a_val)
		{
			a_hash ^= a_val;
			return a_hash * 1099511628211ULL;
		}

		uint64_t Fnv1aString(uint64_t a_hash, std::string_view a_str)
		{
			for (unsigned char c : a_str) {
				a_hash ^= static_cast<uint64_t>(std::tolower(c));
				a_hash *= 1099511628211ULL;
			}
			return a_hash;
		}

		LayerCouplingMode ParseLayerCouplingMode(std::string_view a_str)
		{
			const std::string lower = ToLowerCopy(a_str);
			if (lower == "signed_separation" || lower == "signedseparation")
				return LayerCouplingMode::SignedSeparation;
			if (lower == "independent")
				return LayerCouplingMode::Independent;
			return LayerCouplingMode::AutoUnifiedProxy;
		}

		SelfCollisionMode ParseSelfCollisionMode(std::string_view a_str)
		{
			const std::string lower = ToLowerCopy(a_str);
			if (lower == "point" || lower == "pt" || lower == "pointpoint" || lower == "point_point")
				return SelfCollisionMode::PointPoint;
			if (lower == "triangle" || lower == "tri" || lower == "pointtriangle" || lower == "point_triangle")
				return SelfCollisionMode::PointTriangle;
			return SelfCollisionMode::Off;
		}

		uint64_t ComputeCookHash(const ResolvedClothConfig& a_cfg, std::string_view a_maskPath)
		{
			uint64_t h = 14695981039346656037ULL;
			h = Fnv1aMix(h, static_cast<uint64_t>(a_cfg.pinMode));
			h = Fnv1aMix(h, static_cast<uint64_t>(a_cfg.layerCouplingMode));
			h = Fnv1aMix(h, a_cfg.requireClothBones ? 1u : 0u);
			h = Fnv1aMix(h, a_cfg.doubleShellCoupling ? 1u : 0u);
			h = Fnv1aMix(h, a_cfg.enableProxyMesh ? 1u : 0u);
			h = Fnv1aMix(h, a_cfg.enableProxyMesh ? a_cfg.proxyTargetParticles : 0u);
			h = Fnv1aMix(h, a_cfg.minClusterSize);
			h = Fnv1aMix(h, static_cast<uint64_t>(std::lround(a_cfg.freeWeightThreshold * 1000.0f)));
			h = Fnv1aMix(h, static_cast<uint64_t>(std::lround(a_cfg.pinBoneThreshold * 1000.0f)));
			h = Fnv1aMix(h, static_cast<uint64_t>(std::lround(a_cfg.maxDistanceGeodesicScale * 1000.0f)));
			h = Fnv1aMix(h, static_cast<uint64_t>(std::lround(a_cfg.tetherGeodesicScale * 1000.0f)));
			h = Fnv1aMix(h, static_cast<uint64_t>(std::lround(a_cfg.backstopDepthScale * 1000.0f)));
			h = Fnv1aMix(h, static_cast<uint64_t>(std::lround(a_cfg.selfCollisionSeamFade * 1000.0f)));
			h = Fnv1aString(h, a_maskPath);
			h = Fnv1aString(h, a_cfg.selfCollisionMaskPath);
			for (const auto& b : a_cfg.extraClothBones)
				h = Fnv1aString(h, b);
			for (const auto& b : a_cfg.pinBones)
				h = Fnv1aString(h, b);
			for (const auto& b : a_cfg.smpDynamicBones)
				h = Fnv1aString(h, b);
			return h;
		}

		PinMode ParsePinMode(std::string_view a_str)
		{
			const std::string lower = ToLowerCopy(a_str);
			if (lower == "mask")
				return PinMode::Mask;
			if (lower == "mask_and_bones" || lower == "maskandbones")
				return PinMode::MaskAndBones;
			if (lower == "top_z" || lower == "topz")
				return PinMode::TopZ;
			if (lower == "pin_bones" || lower == "pinbones")
				return PinMode::PinBones;
			if (lower == "smp_xml" || lower == "smpxml")
				return PinMode::SmpXml;
			return PinMode::AutoBones;
		}

		ColliderGroup ParseColliderGroup(std::string_view a_str)
		{
			const std::string lower = ToLowerCopy(a_str);
			if (lower == "leg" || lower == "legs")
				return ColliderGroup::Leg;
			if (lower == "arm" || lower == "arms")
				return ColliderGroup::Arm;
			if (lower == "head")
				return ColliderGroup::Head;
			if (lower == "gear" || lower == "weapon" || lower == "shield" || lower == "quiver")
				return ColliderGroup::Gear;
			return ColliderGroup::Torso;
		}

		float3 ReadVec3(const nlohmann::json& a_j, const char* a_key, float3 a_default = { 0.0f, 0.0f, 0.0f })
		{
			if (!a_j.contains(a_key) || !a_j[a_key].is_array() || a_j[a_key].size() < 3)
				return a_default;
			return {
				a_j[a_key][0].get<float>(),
				a_j[a_key][1].get<float>(),
				a_j[a_key][2].get<float>()
			};
		}

		std::vector<std::string> ReadStringList(const nlohmann::json& a_j, const char* a_key)
		{
			std::vector<std::string> out;
			if (!a_j.contains(a_key))
				return out;
			const auto& v = a_j[a_key];
			if (v.is_string()) {
				out.push_back(v.get<std::string>());
			} else if (v.is_array()) {
				for (const auto& elem : v) {
					if (elem.is_string())
						out.push_back(elem.get<std::string>());
				}
			}
			return out;
		}

		void ApplyMaterialFields(const nlohmann::json& a_j, MaterialPreset& a_dst)
		{
			auto readFloat = [&](const char* k, float& target, float lo, float hi) {
				if (a_j.contains(k) && a_j[k].is_number())
					target = std::clamp(a_j[k].get<float>(), lo, hi);
			};
			readFloat("stretchCompliance", a_dst.stretchCompliance, 0.0f, 0.01f);
			readFloat("bendCompliance", a_dst.bendCompliance, 0.0f, 0.1f);
			readFloat("damping", a_dst.damping, 0.0f, 10.0f);
			readFloat("inertiaScale", a_dst.inertiaScale, 0.0f, 1.0f);
			readFloat("dragCoeff", a_dst.dragCoeff, 0.0f, 12.0f);
			readFloat("liftCoeff", a_dst.liftCoeff, 0.0f, 10.0f);
			readFloat("animDrive", a_dst.animDrive, 0.0f, 30.0f);
			readFloat("friction", a_dst.friction, 0.0f, 0.95f);
			readFloat("gravityScale", a_dst.gravityScale, 0.0f, 3.0f);
			readFloat("windScale", a_dst.windScale, 0.0f, 4.0f);
			readFloat("maxDistScale", a_dst.maxDistScale, 0.1f, 4.0f);
			readFloat("tetherSlack", a_dst.tetherSlack, 0.0f, 0.5f);
			readFloat("backstopStrength", a_dst.backstopStrength, 0.0f, 1.0f);
			readFloat("petticoatStrength", a_dst.petticoatStrength, 0.0f, 1.0f);
			readFloat("petticoatFullness", a_dst.petticoatFullness, 0.5f, 1.5f);
			readFloat("selfCollisionThickness", a_dst.selfCollisionThickness, 0.1f, 3.0f);
			readFloat("selfCollisionFriction", a_dst.selfCollisionFriction, 0.0f, 1.0f);
			readFloat("selfCollisionStiffness", a_dst.selfCollisionStiffness, 0.05f, 1.0f);
			if (a_j.contains("doubleShellCoupling") && a_j["doubleShellCoupling"].is_boolean())
				a_dst.doubleShellCoupling = a_j["doubleShellCoupling"].get<bool>();
			if (a_j.contains("layerCouplingMode") && a_j["layerCouplingMode"].is_string())
				a_dst.layerCouplingMode = ParseLayerCouplingMode(a_j["layerCouplingMode"].get<std::string>());
			if (a_j.contains("selfCollisionMode") && a_j["selfCollisionMode"].is_string())
				a_dst.selfCollisionMode = ParseSelfCollisionMode(a_j["selfCollisionMode"].get<std::string>());
		}

		std::string ExtractDiffusePath(const RE::BSRenderPass* a_pass)
		{
			if (!a_pass || !a_pass->shaderProperty)
				return {};
			const auto* lightingProp = netimmerse_cast<const RE::BSLightingShaderProperty*>(a_pass->shaderProperty);
			if (!lightingProp || !lightingProp->material)
				return {};
			const auto* material = static_cast<const RE::BSLightingShaderMaterialBase*>(lightingProp->material);
			if (material->diffuseTexture && !material->diffuseTexture->name.empty())
				return material->diffuseTexture->name.c_str();
			if (material->textureSet) {
				if (const char* path = material->textureSet->GetTexturePath(RE::BSTextureSet::Texture::kDiffuse))
					return path;
			}
			return {};
		}

		constexpr const char* kColliderOverridesPath = "Data/SKSE/Plugins/CommunityShaders/ClothSimulation/ColliderOverrides.json";

		void LoadColliderOverridesFile(std::unordered_map<std::string, ColliderRigDef>& a_rigs)
		{
			std::error_code ec;
			if (!std::filesystem::exists(kColliderOverridesPath, ec))
				return;
			try {
				std::ifstream in(kColliderOverridesPath);
				if (!in.is_open())
					return;
				nlohmann::json root = nlohmann::json::parse(in, nullptr, true, true);
				if (!root.is_object() || !root.contains("rigs") || !root["rigs"].is_object())
					return;
				for (auto it = root["rigs"].begin(); it != root["rigs"].end(); ++it) {
					const std::string key = ToLowerCopy(it.key());
					auto rigIt = a_rigs.find(key);
					if (rigIt == a_rigs.end() || !it.value().is_object())
						continue;
					auto& rig = rigIt->second;
					const auto& obj = it.value();
					if (obj.contains("groupScales") && obj["groupScales"].is_array()) {
						const auto& gs = obj["groupScales"];
						for (size_t g = 0; g < 5 && g < gs.size(); ++g) {
							if (gs[g].is_number())
								rig.groupScales[g] = std::clamp(gs[g].get<float>(), 0.50f, 1.60f);
						}
					}
					if (obj.contains("capsules") && obj["capsules"].is_object()) {
						const auto& caps = obj["capsules"];
						for (auto& cap : rig.capsules) {
							const std::string capKey = cap.label.empty() ? cap.boneA : cap.label;
							if (!caps.contains(capKey) || !caps[capKey].is_object())
								continue;
							const auto& cj = caps[capKey];
							if (cj.contains("enabled") && cj["enabled"].is_boolean())
								cap.enabled = cj["enabled"].get<bool>();
							if (cj.contains("radiusA") && cj["radiusA"].is_number())
								cap.radiusA = std::clamp(cj["radiusA"].get<float>(), 0.5f, 30.0f);
							if (cj.contains("radiusB") && cj["radiusB"].is_number())
								cap.radiusB = std::clamp(cj["radiusB"].get<float>(), 0.5f, 30.0f);
							if (cj.contains("offsetA") && cj["offsetA"].is_array() && cj["offsetA"].size() >= 3)
								cap.offsetA = float3(cj["offsetA"][0].get<float>(), cj["offsetA"][1].get<float>(), cj["offsetA"][2].get<float>());
							if (cj.contains("offsetB") && cj["offsetB"].is_array() && cj["offsetB"].size() >= 3)
								cap.offsetB = float3(cj["offsetB"][0].get<float>(), cj["offsetB"][1].get<float>(), cj["offsetB"][2].get<float>());
						}
					}
				}
				logger::info("[ClothSimulation] Loaded collider overrides from '{}'", kColliderOverridesPath);
			} catch (const std::exception& e) {
				logger::warn("[ClothSimulation] Failed to load '{}': {}", kColliderOverridesPath, e.what());
			}
		}

		const RE::NiStringExtraData* FindClothExtraData(const RE::BSGeometry* a_geometry)
		{
			auto checkObj = [](const RE::NiObjectNET* a_obj) -> const RE::NiStringExtraData* {
				if (!a_obj)
					return nullptr;
				for (const char* key : { "CSCloth", "ClothSimulation" }) {
					if (auto* ed = a_obj->GetExtraData<RE::NiStringExtraData>(key))
						return ed;
				}
				return nullptr;
			};
			if (auto* found = checkObj(a_geometry))
				return found;
			if (a_geometry && a_geometry->parent)
				return checkObj(a_geometry->parent);
			return nullptr;
		}
	}

	uint64_t ComputeCookConfigHash(const ResolvedClothConfig& a_cfg, std::string_view a_maskPath)
	{
		return ComputeCookHash(a_cfg, a_maskPath);
	}

	float4 UvMaskTexture::Sample(float a_u, float a_v) const
	{
		if (!IsValid())
			return { 1.0f, 0.5f, 0.5f, 1.0f };

		// Wrap UVs into [0, 1)
		float u = a_u - std::floor(a_u);
		float v = a_v - std::floor(a_v);
		if (u < 0.0f)
			u += 1.0f;
		if (v < 0.0f)
			v += 1.0f;

		const float fx = u * static_cast<float>(width) - 0.5f;
		const float fy = v * static_cast<float>(height) - 0.5f;

		const int x0 = static_cast<int>(std::floor(fx));
		const int y0 = static_cast<int>(std::floor(fy));
		const float tx = fx - static_cast<float>(x0);
		const float ty = fy - static_cast<float>(y0);

		auto wrapCoord = [](int c, uint32_t dim) -> uint32_t {
			const int d = static_cast<int>(dim);
			int r = c % d;
			if (r < 0)
				r += d;
			return static_cast<uint32_t>(r);
		};

		const uint32_t ix0 = wrapCoord(x0, width);
		const uint32_t ix1 = wrapCoord(x0 + 1, width);
		const uint32_t iy0 = wrapCoord(y0, height);
		const uint32_t iy1 = wrapCoord(y0 + 1, height);

		auto fetch = [&](uint32_t x, uint32_t y) -> float4 {
			const size_t base = (static_cast<size_t>(y) * width + x) * 4;
			constexpr float kInv255 = 1.0f / 255.0f;
			return {
				rgba[base + 0] * kInv255,
				rgba[base + 1] * kInv255,
				rgba[base + 2] * kInv255,
				rgba[base + 3] * kInv255
			};
		};

		const float4 c00 = fetch(ix0, iy0);
		const float4 c10 = fetch(ix1, iy0);
		const float4 c01 = fetch(ix0, iy1);
		const float4 c11 = fetch(ix1, iy1);

		const float w00 = (1.0f - tx) * (1.0f - ty);
		const float w10 = tx * (1.0f - ty);
		const float w01 = (1.0f - tx) * ty;
		const float w11 = tx * ty;

		return {
			c00.x * w00 + c10.x * w10 + c01.x * w01 + c11.x * w11,
			c00.y * w00 + c10.y * w10 + c01.y * w01 + c11.y * w11,
			c00.z * w00 + c10.z * w10 + c01.z * w01 + c11.z * w11,
			c00.w * w00 + c10.w * w10 + c01.w * w01 + c11.w * w11
		};
	}

	void ConfigRegistry::RegisterBuiltInDefaults()
	{
		// Built-in starter material presets (can be overridden or extended by Data/ClothSimulation/Materials/*.json)
		{
			MaterialPreset wool{};
			wool.name = "wool_cape";
			materials["wool_cape"] = wool;
		}
		{
			MaterialPreset linen{};
			linen.name = "linen";
			linen.stretchCompliance = 0.00001f;
			linen.bendCompliance = 0.00003f;
			linen.damping = 0.7f;
			linen.dragCoeff = 2.8f;
			linen.liftCoeff = 2.0f;
			materials["linen"] = linen;
		}
		{
			MaterialPreset silk{};
			silk.name = "silk";
			silk.stretchCompliance = 0.00001f;
			silk.bendCompliance = 0.00009f;
			silk.damping = 0.5f;
			silk.inertiaScale = 0.9f;
			silk.dragCoeff = 3.2f;
			silk.liftCoeff = 2.6f;
			materials["silk"] = silk;
		}
		{
			MaterialPreset leather{};
			leather.name = "leather";
			leather.stretchCompliance = 0.000005f;
			leather.bendCompliance = 0.000004f;
			leather.damping = 1.2f;
			leather.inertiaScale = 0.75f;
			leather.dragCoeff = 1.6f;
			leather.liftCoeff = 1.0f;
			materials["leather"] = leather;
		}
		{
			MaterialPreset heavyCloak{};
			heavyCloak.name = "heavy_cloak";
			heavyCloak.stretchCompliance = 0.000006f;
			heavyCloak.bendCompliance = 0.000008f;
			heavyCloak.damping = 1.0f;
			heavyCloak.inertiaScale = 0.8f;
			heavyCloak.dragCoeff = 2.0f;
			heavyCloak.liftCoeff = 1.3f;
			materials["heavy_cloak"] = heavyCloak;
		}

		// Built-in fallback collider rig
		ColliderRigDef defaultRig = BuildDefaultHumanoidColliderRig();
		colliderRigs[ToLowerCopy(defaultRig.name)] = std::move(defaultRig);
	}

	void ConfigRegistry::LoadMaterialsFromDir(const std::filesystem::path& a_dir)
	{
		std::error_code ec;
		if (!std::filesystem::exists(a_dir, ec))
			return;

		std::vector<std::filesystem::path> files;
		for (const auto& entry : std::filesystem::directory_iterator(a_dir, ec)) {
			if (entry.is_regular_file() && ToLowerCopy(entry.path().extension().string()) == ".json")
				files.push_back(entry.path());
		}
		std::sort(files.begin(), files.end());

		for (const auto& file : files) {
			try {
				std::ifstream in(file);
				if (!in.is_open())
					continue;
				nlohmann::json root = nlohmann::json::parse(in, nullptr, true, true);

				auto loadOne = [&](const std::string& keyName, const nlohmann::json& obj) {
					if (!obj.is_object())
						return;
					std::string name = obj.value("name", keyName);
					if (name.empty())
						return;
					const std::string key = ToLowerCopy(name);
					MaterialPreset preset = materials.contains(key) ? materials[key] : MaterialPreset{};
					preset.name = name;
					ApplyMaterialFields(obj, preset);
					materials[key] = std::move(preset);
				};

				if (root.contains("materials") && root["materials"].is_object()) {
					for (auto it = root["materials"].begin(); it != root["materials"].end(); ++it)
						loadOne(it.key(), it.value());
				} else if (root.is_array()) {
					for (const auto& elem : root)
						loadOne(elem.value("name", ""), elem);
				} else if (root.is_object()) {
					loadOne(file.stem().string(), root);
				}
			} catch (const std::exception& e) {
				logger::warn("[ClothSimulation] Failed to parse material JSON '{}': {}", file.string(), e.what());
			}
		}
	}

	void ConfigRegistry::LoadCollidersFromDir(const std::filesystem::path& a_dir)
	{
		std::error_code ec;
		if (!std::filesystem::exists(a_dir, ec))
			return;

		std::vector<std::filesystem::path> files;
		for (const auto& entry : std::filesystem::directory_iterator(a_dir, ec)) {
			if (entry.is_regular_file() && ToLowerCopy(entry.path().extension().string()) == ".json")
				files.push_back(entry.path());
		}
		std::sort(files.begin(), files.end());

		for (const auto& file : files) {
			try {
				std::ifstream in(file);
				if (!in.is_open())
					continue;
				nlohmann::json root = nlohmann::json::parse(in, nullptr, true, true);

				auto loadRig = [&](const std::string& keyName, const nlohmann::json& obj) {
					if (!obj.is_object() || !obj.contains("capsules") || !obj["capsules"].is_array())
						return;
					ColliderRigDef rig{};
					rig.name = obj.value("name", keyName);
					if (rig.name.empty())
						return;
					rig.floorOffset = std::clamp(obj.value("floorOffset", 3.5f), 0.0f, 20.0f);
					for (const auto& c : obj["capsules"]) {
						if (!c.is_object() || !c.contains("boneA"))
							continue;
						CapsuleSpecDef cap{};
						cap.label = c.value("label", c.value("name", ""));
						cap.boneA = c.value("boneA", "");
						cap.boneB = c.value("boneB", "");
						cap.radiusA = std::clamp(c.value("radiusA", 5.0f), 0.5f, 30.0f);
						cap.radiusB = std::clamp(c.value("radiusB", cap.radiusA), 0.5f, 30.0f);
						cap.offsetA = ReadVec3(c, "offsetA");
						cap.offsetB = ReadVec3(c, "offsetB");
						cap.group = ParseColliderGroup(c.value("group", "torso"));
						cap.requireAttached = c.value("requireAttached", false);
						cap.autoFitAttachment = c.value("autoFitAttachment", false);
						if (!cap.boneA.empty())
							rig.capsules.push_back(std::move(cap));
					}
					if (!rig.capsules.empty())
						colliderRigs[ToLowerCopy(rig.name)] = std::move(rig);
				};

				if (root.contains("rigs") && root["rigs"].is_object()) {
					for (auto it = root["rigs"].begin(); it != root["rigs"].end(); ++it)
						loadRig(it.key(), it.value());
				} else if (root.is_array()) {
					for (const auto& elem : root)
						loadRig(elem.value("name", ""), elem);
				} else if (root.is_object()) {
					loadRig(file.stem().string(), root);
				}
			} catch (const std::exception& e) {
				logger::warn("[ClothSimulation] Failed to parse collider JSON '{}': {}", file.string(), e.what());
			}
		}
	}

	void ConfigRegistry::LoadEquipmentFromDir(const std::filesystem::path& a_dir)
	{
		std::error_code ec;
		if (!std::filesystem::exists(a_dir, ec))
			return;

		std::vector<std::filesystem::path> files;
		for (const auto& entry : std::filesystem::directory_iterator(a_dir, ec)) {
			if (entry.is_regular_file() && ToLowerCopy(entry.path().extension().string()) == ".json")
				files.push_back(entry.path());
		}
		std::sort(files.begin(), files.end());

		for (const auto& file : files) {
			try {
				std::ifstream in(file);
				if (!in.is_open())
					continue;
				nlohmann::json root = nlohmann::json::parse(in, nullptr, true, true);

				auto loadRule = [&](const nlohmann::json& obj) {
					if (!obj.is_object())
						return;
					if (obj.contains("enabled") && obj["enabled"].is_boolean() && !obj["enabled"].get<bool>())
						return;

					EquipmentRule rule{};
					rule.name = obj.value("name", file.stem().string());
					rule.matchDiffuse = ReadStringList(obj, "matchDiffuse");
					rule.matchShapeName = ReadStringList(obj, "matchShapeName");
					rule.excludeDiffuse = ReadStringList(obj, "excludeDiffuse");
					rule.excludeShapeName = ReadStringList(obj, "excludeShapeName");
					rule.extraClothBones = ReadStringList(obj, "extraClothBones");
					rule.pinBones = ReadStringList(obj, "pinBones");

					if (rule.matchDiffuse.empty() && rule.matchShapeName.empty())
						return;

					rule.materialName = obj.value("material", "wool_cape");
					rule.colliderRigName = obj.value("colliderRig", "");
					rule.maskTexturePath = obj.value("maskTexture", "");
			rule.selfCollisionMaskPath = obj.value("selfCollisionMask", "");
			rule.selfCollisionSeamFade = std::clamp(obj.value("selfCollisionSeamFade", 4.0f), 0.0f, 20.0f);
					const char* defaultPinMode = !rule.pinBones.empty() ? "pin_bones" : (rule.maskTexturePath.empty() ? "auto_bones" : "mask");
					rule.pinMode = ParsePinMode(obj.value("pinMode", defaultPinMode));
					rule.requireClothBones = obj.value("requireClothBones", rule.pinMode == PinMode::AutoBones || rule.pinMode == PinMode::MaskAndBones);
					rule.doubleShellCoupling = obj.value("doubleShellCoupling", true);
					rule.freeWeightThreshold = std::clamp(obj.value("freeWeightThreshold", 0.05f), 0.01f, 0.95f);
					rule.pinBoneThreshold = std::clamp(obj.value("pinBoneThreshold", 0.20f), 0.01f, 0.99f);
					rule.minClusterSize = std::clamp(obj.value("minClusterSize", 12u), 3u, 512u);
					rule.maxDistanceGeodesicScale = std::clamp(obj.value("maxDistanceGeodesicScale", 1.50f), 0.1f, 4.0f);
					rule.tetherGeodesicScale = std::clamp(obj.value("tetherGeodesicScale", 1.08f), 1.0f, 2.0f);
					rule.backstopDepthScale = std::clamp(obj.value("backstopDepthScale", 1.0f), 0.0f, 4.0f);

					if (obj.contains("overrides") && obj["overrides"].is_object()) {
						rule.hasMaterialOverride = true;
						if (const auto* baseMat = GetMaterial(rule.materialName))
							rule.materialOverride = *baseMat;
						ApplyMaterialFields(obj["overrides"], rule.materialOverride);
					}

					equipmentRules.push_back(std::move(rule));
				};

				if (root.contains("equipment") && root["equipment"].is_array()) {
					for (const auto& elem : root["equipment"])
						loadRule(elem);
				} else if (root.is_array()) {
					for (const auto& elem : root)
						loadRule(elem);
				} else if (root.is_object()) {
					loadRule(root);
				}
			} catch (const std::exception& e) {
				logger::warn("[ClothSimulation] Failed to parse equipment JSON '{}': {}", file.string(), e.what());
			}
		}
	}

	std::shared_ptr<UvMaskTexture> ConfigRegistry::LoadOrGetMask(const std::string& a_relPath)
	{
		if (a_relPath.empty())
			return nullptr;

		const std::string key = ToLowerCopy(a_relPath);
		if (auto it = maskCache.find(key); it != maskCache.end())
			return it->second;

		std::filesystem::path fullPath = std::filesystem::path("Data") / a_relPath;
		std::error_code ec;
		if (!std::filesystem::exists(fullPath, ec)) {
			fullPath = std::filesystem::path("Data") / "ClothSimulation" / a_relPath;
			if (!std::filesystem::exists(fullPath, ec)) {
				logger::warn("[ClothSimulation] UV mask texture not found: '{}'", a_relPath);
				maskCache.emplace(key, nullptr);
				return nullptr;
			}
		}

		DirectX::ScratchImage srcImage;
		HRESULT hr = DirectX::LoadFromDDSFile(fullPath.c_str(), DirectX::DDS_FLAGS_NONE, nullptr, srcImage);
		if (FAILED(hr))
			hr = DirectX::LoadFromWICFile(fullPath.c_str(), DirectX::WIC_FLAGS_IGNORE_SRGB, nullptr, srcImage);

		if (FAILED(hr)) {
			logger::warn("[ClothSimulation] Failed to decode UV mask '{}' (HRESULT 0x{:08X})", fullPath.string(), static_cast<uint32_t>(hr));
			maskCache.emplace(key, nullptr);
			return nullptr;
		}

		const DirectX::ScratchImage* working = &srcImage;
		DirectX::ScratchImage decompressed;
		if (DirectX::IsCompressed(working->GetMetadata().format)) {
			hr = DirectX::Decompress(*working->GetImage(0, 0, 0), DXGI_FORMAT_R8G8B8A8_UNORM, decompressed);
			if (FAILED(hr)) {
				logger::warn("[ClothSimulation] Failed to decompress UV mask '{}'", fullPath.string());
				maskCache.emplace(key, nullptr);
				return nullptr;
			}
			working = &decompressed;
		}

		DirectX::ScratchImage converted;
		if (working->GetMetadata().format != DXGI_FORMAT_R8G8B8A8_UNORM) {
			hr = DirectX::Convert(*working->GetImage(0, 0, 0), DXGI_FORMAT_R8G8B8A8_UNORM, DirectX::TEX_FILTER_DEFAULT, DirectX::TEX_THRESHOLD_DEFAULT, converted);
			if (FAILED(hr)) {
				logger::warn("[ClothSimulation] Failed to convert UV mask '{}' to RGBA8", fullPath.string());
				maskCache.emplace(key, nullptr);
				return nullptr;
			}
			working = &converted;
		}

		const DirectX::Image* img = working->GetImage(0, 0, 0);
		if (!img || !img->pixels || img->width == 0 || img->height == 0) {
			maskCache.emplace(key, nullptr);
			return nullptr;
		}

		auto mask = std::make_shared<UvMaskTexture>();
		mask->width = static_cast<uint32_t>(img->width);
		mask->height = static_cast<uint32_t>(img->height);
		mask->rgba.resize(static_cast<size_t>(mask->width) * mask->height * 4);
		for (uint32_t y = 0; y < mask->height; ++y) {
			const uint8_t* srcRow = img->pixels + static_cast<size_t>(y) * img->rowPitch;
			uint8_t* dstRow = mask->rgba.data() + static_cast<size_t>(y) * mask->width * 4;
			std::memcpy(dstRow, srcRow, static_cast<size_t>(mask->width) * 4);
		}

		logger::info("[ClothSimulation] Loaded UV mask '{}' ({}x{})", fullPath.string(), mask->width, mask->height);
		maskCache.emplace(key, mask);
		return mask;
	}

	void ConfigRegistry::LoadColliderOverrides()
	{
		LoadColliderOverridesFile(colliderRigs);
	}

	bool ConfigRegistry::SaveColliderOverrides() const
	{
		nlohmann::json rigsJson = nlohmann::json::object();
		for (const auto& [key, rig] : colliderRigs) {
			const auto baseIt = baseColliderRigs.find(key);
			if (baseIt == baseColliderRigs.end())
				continue;
			const auto& baseRig = baseIt->second;

			nlohmann::json rigOut = nlohmann::json::object();
			bool groupChanged = false;
			nlohmann::json gs = nlohmann::json::array();
			for (size_t g = 0; g < 5; ++g) {
				gs.push_back(rig.groupScales[g]);
				if (std::abs(rig.groupScales[g] - baseRig.groupScales[g]) > 1e-4f)
					groupChanged = true;
			}
			if (groupChanged)
				rigOut["groupScales"] = std::move(gs);

			nlohmann::json capsOut = nlohmann::json::object();
			for (const auto& cap : rig.capsules) {
				const std::string capKey = cap.label.empty() ? cap.boneA : cap.label;
				const CapsuleSpecDef* baseCap = nullptr;
				for (const auto& bc : baseRig.capsules) {
					const std::string bcKey = bc.label.empty() ? bc.boneA : bc.label;
					if (bcKey == capKey) {
						baseCap = &bc;
						break;
					}
				}
				if (!baseCap)
					continue;
				const bool diff = (cap.enabled != baseCap->enabled) ||
				                  (std::abs(cap.radiusA - baseCap->radiusA) > 1e-3f) ||
				                  (std::abs(cap.radiusB - baseCap->radiusB) > 1e-3f) ||
				                  (std::abs(cap.offsetA.x - baseCap->offsetA.x) > 1e-3f) ||
				                  (std::abs(cap.offsetA.y - baseCap->offsetA.y) > 1e-3f) ||
				                  (std::abs(cap.offsetA.z - baseCap->offsetA.z) > 1e-3f) ||
				                  (std::abs(cap.offsetB.x - baseCap->offsetB.x) > 1e-3f) ||
				                  (std::abs(cap.offsetB.y - baseCap->offsetB.y) > 1e-3f) ||
				                  (std::abs(cap.offsetB.z - baseCap->offsetB.z) > 1e-3f);
				if (!diff)
					continue;
				capsOut[capKey] = {
					{ "enabled", cap.enabled },
					{ "radiusA", cap.radiusA },
					{ "radiusB", cap.radiusB },
					{ "offsetA", { cap.offsetA.x, cap.offsetA.y, cap.offsetA.z } },
					{ "offsetB", { cap.offsetB.x, cap.offsetB.y, cap.offsetB.z } }
				};
			}
			if (!capsOut.empty())
				rigOut["capsules"] = std::move(capsOut);
			if (!rigOut.empty())
				rigsJson[rig.name] = std::move(rigOut);
		}

		try {
			std::filesystem::path outPath(kColliderOverridesPath);
			std::error_code ec;
			if (rigsJson.empty()) {
				if (std::filesystem::exists(outPath, ec))
					std::filesystem::remove(outPath, ec);
				logger::info("[ClothSimulation] Cleared collider overrides ('{}')", kColliderOverridesPath);
				return true;
			}
			std::filesystem::create_directories(outPath.parent_path(), ec);
			std::ofstream out(outPath);
			if (!out.is_open())
				return false;
			nlohmann::json root{ { "version", 1 }, { "rigs", std::move(rigsJson) } };
			out << root.dump(2);
			logger::info("[ClothSimulation] Saved collider overrides to '{}'", kColliderOverridesPath);
			return true;
		} catch (const std::exception& e) {
			logger::warn("[ClothSimulation] Failed to save '{}': {}", kColliderOverridesPath, e.what());
			return false;
		}
	}

	void ConfigRegistry::ResetColliderRigOverrides(std::string_view a_name)
	{
		const std::string key = ToLowerCopy(a_name);
		auto baseIt = baseColliderRigs.find(key);
		auto curIt = colliderRigs.find(key);
		if (baseIt != baseColliderRigs.end() && curIt != colliderRigs.end()) {
			curIt->second = baseIt->second;
		}
		SaveColliderOverrides();
	}

	void ConfigRegistry::Reload()
	{
		materials.clear();
		colliderRigs.clear();
		baseColliderRigs.clear();
		equipmentRules.clear();
		maskCache.clear();
		colliderRigNames.clear();
		materialNames.clear();

		RegisterBuiltInDefaults();

		const std::filesystem::path baseDir = std::filesystem::path("Data") / "ClothSimulation";
		LoadMaterialsFromDir(baseDir / "Materials");
		LoadCollidersFromDir(baseDir / "Colliders");
		baseColliderRigs = colliderRigs;
		LoadColliderOverrides();
		LoadEquipmentFromDir(baseDir / "Equipment");

		// If no Equipment JSON was found on disk, register built-in Nightingale fallback rule so testing always works
		if (equipmentRules.empty()) {
			EquipmentRule nightingale{};
			nightingale.name = "Nightingale Cape (Built-in)";
			nightingale.matchDiffuse = { "nightingale" };
			nightingale.materialName = "wool_cape";
			nightingale.pinMode = PinMode::PinBones;
			nightingale.pinBones = { "Clavicle", "Upperarm", "Neck", "Head", "Pauldron" };
			nightingale.pinBoneThreshold = 0.20f;
			nightingale.requireClothBones = true;
			equipmentRules.push_back(std::move(nightingale));
		}

		for (const auto& [k, rig] : colliderRigs)
			colliderRigNames.push_back(rig.name);
		std::sort(colliderRigNames.begin(), colliderRigNames.end());

		for (const auto& [k, mat] : materials)
			materialNames.push_back(mat.name);
		std::sort(materialNames.begin(), materialNames.end());

		loaded = true;
		logger::info("[ClothSimulation] Loaded config registry: {} materials, {} collider rigs, {} equipment rules",
			materials.size(), colliderRigs.size(), equipmentRules.size());
	}

	const ColliderRigDef* ConfigRegistry::GetColliderRig(std::string_view a_name) const
	{
		if (auto it = colliderRigs.find(ToLowerCopy(a_name)); it != colliderRigs.end())
			return &it->second;
		if (auto it = colliderRigs.find("cbbe_3ba"); it != colliderRigs.end())
			return &it->second;
		if (!colliderRigs.empty())
			return &colliderRigs.begin()->second;
		return nullptr;
	}

	ColliderRigDef* ConfigRegistry::GetMutableColliderRig(std::string_view a_name)
	{
		if (auto it = colliderRigs.find(ToLowerCopy(a_name)); it != colliderRigs.end())
			return &it->second;
		if (auto it = colliderRigs.find("cbbe_3ba"); it != colliderRigs.end())
			return &it->second;
		if (!colliderRigs.empty())
			return &colliderRigs.begin()->second;
		return nullptr;
	}

	const ColliderRigDef* ConfigRegistry::GetBaseColliderRig(std::string_view a_name) const
	{
		if (auto it = baseColliderRigs.find(ToLowerCopy(a_name)); it != baseColliderRigs.end())
			return &it->second;
		if (auto it = baseColliderRigs.find("cbbe_3ba"); it != baseColliderRigs.end())
			return &it->second;
		if (!baseColliderRigs.empty())
			return &baseColliderRigs.begin()->second;
		return nullptr;
	}

	const MaterialPreset* ConfigRegistry::GetMaterial(std::string_view a_name) const
	{
		if (auto it = materials.find(ToLowerCopy(a_name)); it != materials.end())
			return &it->second;
		if (auto it = materials.find("wool_cape"); it != materials.end())
			return &it->second;
		return nullptr;
	}

	bool ConfigRegistry::ResolveForRenderPass(
		RE::BSRenderPass* a_pass,
		bool a_allowSmpImport,
		bool a_allowAutoHarvest,
		const std::string& a_defaultColliderRig,
		bool a_enableProxyMesh,
		uint32_t a_proxyTargetParticles,
		ResolvedClothConfig& a_outConfig)
	{
		if (!loaded)
			Reload();

		if (!a_pass || !a_pass->geometry)
			return false;

		const auto* geom = a_pass->geometry;
		const auto* skin = geom->GetGeometryRuntimeData().skinInstance.get();
		if (!skin || !skin->skinData || !skin->skinPartition || !skin->bones)
			return false;

		const std::string shapeName = !geom->name.empty() ? std::string(geom->name.c_str()) : std::string{};
		const std::string diffusePath = ExtractDiffusePath(a_pass);

		// 1. Check explicit NiStringExtraData ("CSCloth" / "ClothSimulation") opt-in on NIF geometry
		if (const auto* extraData = FindClothExtraData(geom); extraData && extraData->value && extraData->value[0] != '\0') {
			std::string val = extraData->value;
			ResolvedClothConfig cfg{};
			cfg.ruleName = "NIF ExtraData (" + shapeName + ")";
			cfg.colliderRigName = a_defaultColliderRig;
			std::string maskPath;

			if (val.front() == '{') {
				try {
					nlohmann::json j = nlohmann::json::parse(val);
					const std::string matName = j.value("material", "wool_cape");
					if (const auto* m = GetMaterial(matName))
						cfg.material = *m;
					ApplyMaterialFields(j, cfg.material);
					if (j.contains("colliderRig") && j["colliderRig"].is_string())
						cfg.colliderRigName = j["colliderRig"].get<std::string>();
					maskPath = j.value("maskTexture", "");
					cfg.selfCollisionMaskPath = j.value("selfCollisionMask", "");
					cfg.selfCollisionSeamFade = std::clamp(j.value("selfCollisionSeamFade", 4.0f), 0.0f, 20.0f);
					cfg.extraClothBones = ReadStringList(j, "extraClothBones");
					cfg.pinBones = ReadStringList(j, "pinBones");
					const char* defaultPinMode = !cfg.pinBones.empty() ? "pin_bones" : (maskPath.empty() ? "auto_bones" : "mask");
					cfg.pinMode = ParsePinMode(j.value("pinMode", defaultPinMode));
					cfg.requireClothBones = j.value("requireClothBones", cfg.pinMode == PinMode::AutoBones || cfg.pinMode == PinMode::MaskAndBones);
					cfg.pinBoneThreshold = std::clamp(j.value("pinBoneThreshold", 0.20f), 0.01f, 0.99f);
					cfg.doubleShellCoupling = j.value("doubleShellCoupling", cfg.material.doubleShellCoupling);
				} catch (const std::exception&) {
					if (const auto* m = GetMaterial("wool_cape"))
						cfg.material = *m;
				}
			} else {
				if (const auto* m = GetMaterial(val))
					cfg.material = *m;
			}
			cfg.maskPath = maskPath;
			cfg.maskTexture = LoadOrGetMask(maskPath);
			cfg.selfCollisionMaskTexture = LoadOrGetMask(cfg.selfCollisionMaskPath);
			cfg.layerCouplingMode = cfg.material.layerCouplingMode;
			cfg.enableProxyMesh = a_enableProxyMesh;
			cfg.proxyTargetParticles = a_proxyTargetParticles;
			cfg.cookConfigHash = ComputeCookHash(cfg, maskPath);
			a_outConfig = std::move(cfg);
			return true;
		}

		// 2. Match against Data/ClothSimulation/Equipment/*.json rules
		for (const auto& rule : equipmentRules) {
			if (!rule.excludeDiffuse.empty() && MatchesAnyPattern(diffusePath, rule.excludeDiffuse))
				continue;
			if (!rule.excludeShapeName.empty() && MatchesAnyPattern(shapeName, rule.excludeShapeName))
				continue;

			const bool diffuseMatch = rule.matchDiffuse.empty() || MatchesAnyPattern(diffusePath, rule.matchDiffuse);
			const bool shapeMatch = rule.matchShapeName.empty() || MatchesAnyPattern(shapeName, rule.matchShapeName);
			if (!diffuseMatch || !shapeMatch)
				continue;

			if (rule.requireClothBones && !HasClothCandidateBones(skin, rule.extraClothBones))
				continue;

			ResolvedClothConfig cfg{};
			cfg.ruleName = rule.name;
			if (rule.hasMaterialOverride) {
				cfg.material = rule.materialOverride;
			} else if (const auto* m = GetMaterial(rule.materialName)) {
				cfg.material = *m;
			}
			cfg.colliderRigName = rule.colliderRigName.empty() ? a_defaultColliderRig : rule.colliderRigName;
			cfg.maskPath = rule.maskTexturePath;
			cfg.maskTexture = LoadOrGetMask(rule.maskTexturePath);
			cfg.selfCollisionMaskPath = rule.selfCollisionMaskPath;
			cfg.selfCollisionMaskTexture = LoadOrGetMask(rule.selfCollisionMaskPath);
			cfg.selfCollisionSeamFade = rule.selfCollisionSeamFade;
			cfg.extraClothBones = rule.extraClothBones;
			cfg.pinBones = rule.pinBones;
			cfg.pinMode = rule.pinMode;
			cfg.layerCouplingMode = cfg.material.layerCouplingMode;
			cfg.requireClothBones = rule.requireClothBones;
			cfg.doubleShellCoupling = rule.doubleShellCoupling && cfg.material.doubleShellCoupling;
			cfg.freeWeightThreshold = rule.freeWeightThreshold;
			cfg.pinBoneThreshold = rule.pinBoneThreshold;
			cfg.minClusterSize = rule.minClusterSize;
			cfg.maxDistanceGeodesicScale = rule.maxDistanceGeodesicScale;
			cfg.tetherGeodesicScale = rule.tetherGeodesicScale;
			cfg.backstopDepthScale = rule.backstopDepthScale;
			cfg.enableProxyMesh = a_enableProxyMesh;
			cfg.proxyTargetParticles = a_proxyTargetParticles;
			cfg.cookConfigHash = ComputeCookHash(cfg, rule.maskTexturePath);
			a_outConfig = std::move(cfg);
			return true;
		}

		// 3. Optional runtime HDT-SMP XML importer (with persistent JSON cache + FSMP handoff)
		if (a_allowSmpImport && smpImporter) {
			const std::string lowerShape = ToLowerCopy(shapeName);
			const bool isCollisionProxy = ContainsCaseInsensitive(lowerShape, "virtualbody") ||
			                              ContainsCaseInsensitive(lowerShape, "virtualground") ||
			                              (lowerShape.size() >= 3 && lowerShape.ends_with("col"));
			if (!isCollisionProxy) {
				const std::string xmlPath = smpImporter->ResolveXmlPathFromGeometry(geom);
				if (!xmlPath.empty()) {
					SmpXmlProfile smpProfile{};
					if (smpImporter->LoadOrImportSmpXml(xmlPath, smpProfile) && !smpProfile.dynamicClothBones.empty()) {
						const uint32_t boneCount = skin->skinData->GetBoneCount();
						bool hasMatchingDynBone = false;
						for (uint32_t b = 0; b < boneCount; ++b) {
							if (auto* bn = skin->bones[b]; bn && !bn->name.empty() &&
								SmpImporter::MatchesAnyExactBone(bn->name.c_str(), smpProfile.dynamicClothBones)) {
								hasMatchingDynBone = true;
								break;
							}
						}
						if (hasMatchingDynBone) {
							ResolvedClothConfig cfg{};
							cfg.ruleName = smpProfile.displayName + " (" + shapeName + ")";
							cfg.material = smpProfile.material;
							cfg.colliderRigName = a_defaultColliderRig;
							cfg.smpDynamicBones = smpProfile.dynamicClothBones;
							cfg.smpXmlPath = smpProfile.sourceXmlPath;
							cfg.smpHasBodyPhysicsBones = smpProfile.hasBodyPhysicsBones;
							cfg.pinMode = PinMode::SmpXml;
							cfg.layerCouplingMode = cfg.material.layerCouplingMode;
							cfg.requireClothBones = false;
							cfg.doubleShellCoupling = cfg.material.doubleShellCoupling;
							cfg.freeWeightThreshold = smpProfile.freeWeightThreshold;
							cfg.enableProxyMesh = a_enableProxyMesh;
							cfg.proxyTargetParticles = a_proxyTargetParticles;
							cfg.cookConfigHash = ComputeCookHash(cfg, {});
							a_outConfig = std::move(cfg);
							return true;
						} else {
							logger::info("[ClothSimulation] SMP shape '{}' -> '{}' has {} bones but none matched {} dynamic XML bones",
								shapeName, xmlPath, boneCount, smpProfile.dynamicClothBones.size());
						}
					}
				} else {
					// Diagnostic: detect SMP-renamed bones when extraData wasn't found in the scene graph
					const uint32_t boneCount = skin->skinData->GetBoneCount();
					std::string firstRenamed;
					uint32_t renamedCount = 0;
					for (uint32_t b = 0; b < boneCount; ++b) {
						if (auto* bn = skin->bones[b]; bn && !bn->name.empty() &&
							ContainsCaseInsensitive(bn->name.c_str(), "hdtSSEPhysics_AutoRename_")) {
							if (firstRenamed.empty())
								firstRenamed = bn->name.c_str();
							++renamedCount;
						}
					}
					if (renamedCount > 0) {
						std::string chain;
						const RE::NiAVObject* cur = geom;
						for (int d = 0; cur && d <= 5; ++d) {
							if (!chain.empty())
								chain += " -> ";
							chain += fmt::format("'{}'[ed={}]", cur->name.empty() ? "" : cur->name.c_str(), cur->GetExtraDataSize());
							cur = cur->parent;
						}
						logger::info("[ClothSimulation] SMP bones detected on '{}' ({} renamed, e.g. '{}') but no extraData XML found! chain={}",
							shapeName, renamedCount, firstRenamed, chain);
					}
				}
			}
		}

		// 4. Optional automatic cloth/skirt bone harvesting for unconfigured equipment
		if (a_allowAutoHarvest && HasClothCandidateBones(skin, {})) {
			ResolvedClothConfig cfg{};
			cfg.ruleName = "Auto-Harvest (" + (shapeName.empty() ? diffusePath : shapeName) + ")";
			if (const auto* m = GetMaterial("wool_cape"))
				cfg.material = *m;
			cfg.colliderRigName = a_defaultColliderRig;
			cfg.pinMode = PinMode::AutoBones;
			cfg.layerCouplingMode = cfg.material.layerCouplingMode;
			cfg.doubleShellCoupling = cfg.material.doubleShellCoupling;
			cfg.enableProxyMesh = a_enableProxyMesh;
			cfg.proxyTargetParticles = a_proxyTargetParticles;
			cfg.cookConfigHash = ComputeCookHash(cfg, {});
			a_outConfig = std::move(cfg);
			return true;
		}

		return false;
	}

	bool ConfigRegistry::ResolveForSiblingGeometry(
		RE::BSGeometry* a_geometry,
		const ResolvedClothConfig& a_leaderCfg,
		bool a_allowSmpImport,
		bool a_allowAutoHarvest,
		ResolvedClothConfig& a_outConfig)
	{
		if (!a_geometry)
			return false;
		const auto* skin = a_geometry->GetGeometryRuntimeData().skinInstance.get();
		if (!skin || !skin->skinData || !skin->skinPartition || !skin->bones)
			return false;

		const std::string shapeName = !a_geometry->name.empty() ? std::string(a_geometry->name.c_str()) : std::string{};
		const std::string lowerShape = ToLowerCopy(shapeName);
		if (ContainsCaseInsensitive(lowerShape, "virtualbody") ||
			ContainsCaseInsensitive(lowerShape, "virtualground") ||
			(lowerShape.size() >= 3 && lowerShape.ends_with("col"))) {
			return false;
		}

		// SMP cloth sibling: must resolve to the exact same XML path and share at least 1 dynamic XML bone
		if (!a_leaderCfg.smpXmlPath.empty()) {
			if (!a_allowSmpImport || !smpImporter)
				return false;
			const std::string xmlPath = smpImporter->ResolveXmlPathFromGeometry(a_geometry);
			if (xmlPath.empty() || ToLowerCopy(xmlPath) != ToLowerCopy(a_leaderCfg.smpXmlPath))
				return false;
			const uint32_t bc = skin->skinData->GetBoneCount();
			bool hasDyn = false;
			for (uint32_t b = 0; b < bc; ++b) {
				if (auto* bn = skin->bones[b]; bn && !bn->name.empty() &&
					SmpImporter::MatchesAnyExactBone(bn->name.c_str(), a_leaderCfg.smpDynamicBones)) {
					hasDyn = true;
					break;
				}
			}
			if (!hasDyn)
				return false;
			a_outConfig = a_leaderCfg;
			return true;
		}

		// Non-SMP rule / auto-harvest / custom pin sibling
		if (a_leaderCfg.pinMode == PinMode::AutoBones || a_leaderCfg.pinMode == PinMode::MaskAndBones || a_leaderCfg.requireClothBones) {
			if (!HasClothCandidateBones(skin, a_leaderCfg.extraClothBones))
				return false;
		} else if (!a_allowAutoHarvest && a_leaderCfg.pinMode != PinMode::PinBones && a_leaderCfg.pinMode != PinMode::TopZ) {
			return false;
		}
		a_outConfig = a_leaderCfg;
		return true;
	}
}
