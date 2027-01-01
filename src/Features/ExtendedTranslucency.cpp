#include "ExtendedTranslucency.h"

#include "../I18n/I18n.h"
#include "../Menu/MenuIcons.h"
#include "../Util.h"
#include "../Utils/UI.h"
#include "ExtendedTranslucency/MeshConfig.h"
#include "ExtendedTranslucency/VertexStretch.h"

#define I18N_KEY_PREFIX "feature.extended_translucency."

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	ExtendedTranslucency::Settings,
	AlphaMode,
	AlphaReduction,
	AlphaIncrease,
	AlphaSoftness,
	AlphaStrength,
	ThreadThickness,
	StretchStrength,
	UseNormalMap,
	GlassIOR,
	WetnessStrength,
	FiberIOR,
	WetnessSwelling,
	SkinnedOnly);

const RE::BSFixedString ExtendedTranslucency::NiExtraDataName_AnisotropicAlphaMaterial = "AnisotropicAlphaMaterial";
const RE::BSFixedString ExtendedTranslucency::NiExtraDataName_UVScale = "ExtendedTranslucencyUVScale";

bool ExtendedTranslucency::UsesStaticStretchMode(uint32_t a_mode)
{
	return a_mode == MaterialModel::AnisotropicFabricUVStretch ||
	       a_mode == MaterialModel::IsotropicFiberWebUVStretch ||
	       a_mode == MaterialModel::AnisotropicFabricUVOnly ||
	       a_mode == MaterialModel::IsotropicFiberWebUVOnly;
}

bool ExtendedTranslucency::UsesDynamicStretchMode(uint32_t a_mode)
{
	return a_mode == MaterialModel::AnisotropicFabricDynamicStretch ||
	       a_mode == MaterialModel::IsotropicFiberWebDynamicStretch ||
	       a_mode == MaterialModel::AnisotropicFabricUVStretch ||
	       a_mode == MaterialModel::IsotropicFiberWebUVStretch;
}

bool ExtendedTranslucency::IsRefinedFabricMode(uint32_t a_mode)
{
	return (a_mode >= MaterialModel::AnisotropicFabricRefined &&
			   a_mode <= MaterialModel::IsotropicFiberWebUVStretch) ||
	       a_mode == MaterialModel::IsotropicFiberWebDynamicStretch ||
	       a_mode == MaterialModel::AnisotropicFabricUVOnly ||
	       a_mode == MaterialModel::IsotropicFiberWebUVOnly;
}

bool ExtendedTranslucency::IsRefined2DMode(uint32_t a_mode)
{
	return (a_mode >= MaterialModel::AnisotropicFabricRefined &&
			   a_mode <= MaterialModel::AnisotropicFabricDynamicStretch) ||
	       a_mode == MaterialModel::AnisotropicFabricUVOnly;
}

void ExtendedTranslucency::Reset()
{
	ETMeshConfig::OnFrame();
	ETVertexStretch::Trim();
}

void ExtendedTranslucency::ClearShaderCache()
{
	ETMeshConfig::ClearCaches();
	ETVertexStretch::Clear();
	BumpSettingsRevision();
}

void ExtendedTranslucency::FormsUnloading()
{
	ETMeshConfig::ClearCaches();
	ETVertexStretch::Clear();
	BumpSettingsRevision();
}

bool ExtendedTranslucency::DefaultAppliesTo(bool a_skinned, bool a_additive)
{
	const auto& defaults = globals::features::extendedTranslucency.settings;
	// Refined models are not meant for additive effects (fire, magic, glow); legacy modes keep their old behaviour.
	const bool skipAdditive = a_additive && defaults.AlphaMode >= MaterialModel::AnisotropicFabricRefined;
	return !skipAdditive && (!defaults.SkinnedOnly || a_skinned);
}

ExtendedTranslucency::ModelChoice ExtendedTranslucency::DecomposeModel(uint32_t a_model)
{
	switch (a_model) {
	case MaterialModel::RimLight:
		return { BaseModel::RimLight, Formulation::Legacy, StretchOption::None };
	case MaterialModel::IsotropicFabric:
		return { BaseModel::Isotropic, Formulation::Legacy, StretchOption::None };
	case MaterialModel::AnisotropicFabric:
		return { BaseModel::Anisotropic, Formulation::Legacy, StretchOption::None };
	case MaterialModel::AnisotropicFabricRefined:
		return { BaseModel::Anisotropic, Formulation::Refined, StretchOption::None };
	case MaterialModel::AnisotropicFabricUVStretch:
		return { BaseModel::Anisotropic, Formulation::Refined, StretchOption::UVAndPose };
	case MaterialModel::AnisotropicFabricDynamicStretch:
		return { BaseModel::Anisotropic, Formulation::Refined, StretchOption::PoseOnly };
	case MaterialModel::AnisotropicFabricUVOnly:
		return { BaseModel::Anisotropic, Formulation::Refined, StretchOption::UVOnly };
	case MaterialModel::IsotropicFiberWeb:
		return { BaseModel::Isotropic, Formulation::Refined, StretchOption::None };
	case MaterialModel::IsotropicFiberWebUVStretch:
		return { BaseModel::Isotropic, Formulation::Refined, StretchOption::UVAndPose };
	case MaterialModel::IsotropicFiberWebDynamicStretch:
		return { BaseModel::Isotropic, Formulation::Refined, StretchOption::PoseOnly };
	case MaterialModel::IsotropicFiberWebUVOnly:
		return { BaseModel::Isotropic, Formulation::Refined, StretchOption::UVOnly };
	case MaterialModel::BeerLambertSlab:
		return { BaseModel::BeerLambertSlab, Formulation::Refined, StretchOption::None };
	case MaterialModel::DielectricGlass:
		return { BaseModel::DielectricGlass, Formulation::Refined, StretchOption::None };
	default:
		return { BaseModel::Disabled, Formulation::Refined, StretchOption::None };
	}
}

uint32_t ExtendedTranslucency::ComposeModel(const ModelChoice& a_choice)
{
	const bool refined = a_choice.formulation == Formulation::Refined;
	switch (a_choice.base) {
	case BaseModel::RimLight:
		return MaterialModel::RimLight;
	case BaseModel::Isotropic:
		if (!refined)
			return MaterialModel::IsotropicFabric;
		return a_choice.stretch == StretchOption::UVAndPose ? MaterialModel::IsotropicFiberWebUVStretch :
		       a_choice.stretch == StretchOption::PoseOnly  ? MaterialModel::IsotropicFiberWebDynamicStretch :
		       a_choice.stretch == StretchOption::UVOnly    ? MaterialModel::IsotropicFiberWebUVOnly :
		                                                      MaterialModel::IsotropicFiberWeb;
	case BaseModel::Anisotropic:
		if (!refined)
			return MaterialModel::AnisotropicFabric;
		return a_choice.stretch == StretchOption::UVAndPose ? MaterialModel::AnisotropicFabricUVStretch :
		       a_choice.stretch == StretchOption::PoseOnly  ? MaterialModel::AnisotropicFabricDynamicStretch :
		       a_choice.stretch == StretchOption::UVOnly    ? MaterialModel::AnisotropicFabricUVOnly :
		                                                      MaterialModel::AnisotropicFabricRefined;
	case BaseModel::BeerLambertSlab:
		return MaterialModel::BeerLambertSlab;
	case BaseModel::DielectricGlass:
		return MaterialModel::DielectricGlass;
	default:
		return MaterialModel::Disabled;
	}
}

void ExtendedTranslucency::SanitizeParams(MaterialParams& a_params, const MaterialParams& a_defaults)
{
	if (a_params.AlphaMode >= MaterialModel::Count)
		a_params.AlphaMode = a_defaults.AlphaMode;
	a_params.AlphaReduction = Util::ClampFinite(a_params.AlphaReduction, a_defaults.AlphaReduction, 0.0f, 1.0f);
	a_params.AlphaIncrease = Util::ClampFinite(a_params.AlphaIncrease, a_defaults.AlphaIncrease, 0.0f, 1.0f);
	a_params.AlphaSoftness = Util::ClampFinite(a_params.AlphaSoftness, a_defaults.AlphaSoftness, 0.0f, 1.0f);
	a_params.AlphaStrength = Util::ClampFinite(a_params.AlphaStrength, a_defaults.AlphaStrength, 0.0f, 1.0f);
	a_params.ThreadThickness = Util::ClampFinite(a_params.ThreadThickness, a_defaults.ThreadThickness, 0.1f, 1.5f);
	a_params.StretchStrength = Util::ClampFinite(a_params.StretchStrength, a_defaults.StretchStrength, 0.0f, 2.0f);
	a_params.UseNormalMap = a_params.UseNormalMap ? 1u : 0u;
	a_params.GlassIOR = Util::ClampFinite(a_params.GlassIOR, a_defaults.GlassIOR, 1.1f, 2.4f);
	a_params.WetnessStrength = Util::ClampFinite(a_params.WetnessStrength, a_defaults.WetnessStrength, 0.0f, 1.0f);
	a_params.FiberIOR = Util::ClampFinite(a_params.FiberIOR, a_defaults.FiberIOR, 1.40f, 1.72f);
	a_params.WetnessSwelling = Util::ClampFinite(a_params.WetnessSwelling, a_defaults.WetnessSwelling, 0.0f, 1.0f);
}

namespace
{
	template <typename TValue>
	bool DrawRevertButton(const char* a_id, TValue& a_value, const TValue& a_default)
	{
		if (a_value == a_default)
			return false;
		ImGui::SameLine();
		if (Util::IconButton(a_id, Icons::TI(ICON_TI_RESTORE), T(TKEY("revert_to_default"), "Revert to default"))) {
			a_value = a_default;
			return true;
		}
		return false;
	}
}

bool ExtendedTranslucency::DrawMaterialParamsEditor(MaterialParams& a_params, bool a_modelOnly)
{
	constexpr MaterialParams kDefaults{};
	bool changed = false;
	auto choice = DecomposeModel(a_params.AlphaMode);

	const char* baseNames[] = {
		T(TKEY("base_disabled"), "Disabled"),
		T(TKEY("base_rim_light"), "Rim Light"),
		T(TKEY("base_isotropic"), "Isotropic Fabric"),
		T(TKEY("base_anisotropic"), "Anisotropic Fabric"),
		T(TKEY("base_beer_lambert_slab"), "Beer-Lambert Slab"),
		T(TKEY("base_dielectric_glass"), "Dielectric Glass"),
	};
	static_assert(std::size(baseNames) == static_cast<size_t>(BaseModel::Count));

	int base = static_cast<int>(choice.base);
	if (ImGui::Combo(T(TKEY("material_model"), "Material Model"), &base, baseNames, static_cast<int>(std::size(baseNames)))) {
		choice.base = static_cast<BaseModel>(base);
		changed = true;
	}
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("material_model_tooltip"),
							  "Adjusts translucent surface opacity based on your viewing angle.\n"
							  "  - Disabled: Flat alpha, no view-angle adjustment.\n"
							  "  - Rim Light: Simple edge falloff (legacy only).\n"
							  "  - Isotropic Fabric: Threads in every direction (felt, gauze, non-woven cloth).\n"
							  "  - Anisotropic Fabric: Woven threads with a warp and a weft direction (silk, nylon, lace).\n"
							  "  - Beer-Lambert Slab: Homogeneous absorbing/scattering layer.\n"
							  "  - Dielectric Glass: Thin glass/acrylic pane with refraction and Fresnel reflection."));
	}
	if (DrawRevertButton("##revert_model", a_params.AlphaMode, kDefaults.AlphaMode)) {
		choice = DecomposeModel(a_params.AlphaMode);
		changed = true;
	}

	const bool hasFormulation = choice.base == BaseModel::Isotropic || choice.base == BaseModel::Anisotropic;
	if (hasFormulation) {
		bool legacyMode = choice.formulation == Formulation::Legacy;
		if (ImGui::Checkbox(T(TKEY("legacy_mode"), "Legacy Mode"), &legacyMode)) {
			choice.formulation = legacyMode ? Formulation::Legacy : Formulation::Refined;
			changed = true;
		}
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("legacy_mode_tooltip"),
								  "Off (default): physically based refined thread model with seamless transparency increase, thread thickness and optional stretching.\n"
								  "On: original legacy formulas, kept unchanged for compatibility and comparison."));
		}
	}

	if (hasFormulation && choice.formulation == Formulation::Refined) {
		const char* stretchNames[] = {
			T(TKEY("stretch_none"), "None"),
			T(TKEY("stretch_uv_only"), "UV Only"),
			T(TKEY("stretch_pose_only"), "Pose Only"),
			T(TKEY("stretch_uv_and_pose"), "UV + Pose"),
		};
		int stretch = static_cast<int>(choice.stretch);
		if (ImGui::Combo(T(TKEY("stretch_option"), "Fabric Stretch"), &stretch, stretchNames, static_cast<int>(std::size(stretchNames)))) {
			choice.stretch = static_cast<StretchOption>(stretch);
			changed = true;
		}
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("stretch_option_tooltip"),
								  "How stretching fabric opens the weave and increases sheerness.\n"
								  "  - None: Fabric is never stretched.\n"
								  "  - UV Only: Static tension sculpted into the mesh (UV assumed unstretched), with no skeletal pose stretch.\n"
								  "  - Pose Only: Stretch caused by the skeleton animation (bending a knee, raising an arm). The bind pose is the rest state.\n"
								  "  - UV + Pose: Static UV tension combined with skeletal pose stretch."));
		}
	}

	if (changed)
		a_params.AlphaMode = ComposeModel(choice);

	if (a_modelOnly || choice.base == BaseModel::Disabled)
		return changed;

	if (ImGui::SliderFloat(T(TKEY("transparency_increase"), "Transparency Increase"), &a_params.AlphaReduction, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp))
		changed = true;
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("transparency_increase_tooltip"), "Translucent material will make the material more opaque on average, which could be different from the intent. Reduce the alpha to counter this effect and increase the dynamic range of the output."));
	changed |= DrawRevertButton("##revert_reduction", a_params.AlphaReduction, kDefaults.AlphaReduction);

	if (ImGui::SliderFloat(T(TKEY("alpha_increase"), "Alpha Increase"), &a_params.AlphaIncrease, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp))
		changed = true;
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("alpha_increase_tooltip"), "Additively increases the surface alpha before view-angle translucency is applied (clamped to [0, 1])."));
	changed |= DrawRevertButton("##revert_alpha_increase", a_params.AlphaIncrease, kDefaults.AlphaIncrease);

	if (ImGui::SliderFloat(T(TKEY("softness"), "Softness"), &a_params.AlphaSoftness, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp))
		changed = true;
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("softness_tooltip"), "Control the softness of the alpha increase. In refined fabric modes, smoothly transitions from crisp single-ply opaque threads (0) to soft multi-ply / Beer-Lambert yarns (1)."));
	changed |= DrawRevertButton("##revert_softness", a_params.AlphaSoftness, kDefaults.AlphaSoftness);

	if (ImGui::SliderFloat(T(TKEY("blend_weight"), "Blend Weight"), &a_params.AlphaStrength, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp))
		changed = true;
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("blend_weight_tooltip"), "Control the blend back toward the original flat alpha (0 = full effect, 1 = original flat alpha)."));
	changed |= DrawRevertButton("##revert_strength", a_params.AlphaStrength, kDefaults.AlphaStrength);

	if (IsRefinedFabricMode(a_params.AlphaMode)) {
		if (ImGui::SliderFloat(T(TKEY("thread_thickness"), "Thread Thickness"), &a_params.ThreadThickness, 0.1f, 1.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
			changed = true;
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::Text("%s", T(TKEY("thread_thickness_tooltip"), "Cross-sectional thickness-to-width ratio of woven threads (1.0 = circular yarn, <1.0 = flattened woven silk/nylon ribbons, >1.0 = thick knit)."));
		changed |= DrawRevertButton("##revert_thickness", a_params.ThreadThickness, kDefaults.ThreadThickness);

		if (ImGui::SliderFloat(T(TKEY("wetness_strength"), "Wetness Response"), &a_params.WetnessStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
			changed = true;
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::Text("%s", T(TKEY("wetness_strength_tooltip"), "How strongly environmental wetness (Wetness Effects rain, splashes, and water) increases fabric translucency via refractive index matching (0 = waterproof, 1 = full physical response)."));
		changed |= DrawRevertButton("##revert_wetness_strength", a_params.WetnessStrength, kDefaults.WetnessStrength);

		if (a_params.WetnessStrength > 0.0f) {
			if (ImGui::SliderFloat(T(TKEY("fiber_ior"), "Fiber IOR"), &a_params.FiberIOR, 1.40f, 1.72f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
				changed = true;
			if (auto _tt = Util::HoverTooltipWrapper())
				ImGui::Text("%s", T(TKEY("fiber_ior_tooltip"), "Fiber refractive index controlling wet index-matching transparency (1.53-1.54 = cotton/nylon/linen, 1.56 = silk, 1.62 = polyester)."));
			changed |= DrawRevertButton("##revert_fiber_ior", a_params.FiberIOR, kDefaults.FiberIOR);

			if (ImGui::SliderFloat(T(TKEY("wetness_swelling"), "Wetness Swelling"), &a_params.WetnessSwelling, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
				changed = true;
			if (auto _tt = Util::HoverTooltipWrapper())
				ImGui::Text("%s", T(TKEY("wetness_swelling_tooltip"), "Hydrophilic radial yarn swelling when wet (0.0 = nylon/polyester, 0.35-0.50 = cotton/linen)."));
			changed |= DrawRevertButton("##revert_wetness_swelling", a_params.WetnessSwelling, kDefaults.WetnessSwelling);
		}
	}

	if (IsRefined2DMode(a_params.AlphaMode)) {
		bool useNormalMap = a_params.UseNormalMap != 0;
		if (ImGui::Checkbox(T(TKEY("use_normal_map"), "Use Normal Map"), &useNormalMap)) {
			a_params.UseNormalMap = useNormalMap ? 1u : 0u;
			changed = true;
		}
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::Text("%s", T(TKEY("use_normal_map_tooltip"), "Align the 2D fabric tangent basis to the normal-mapped surface normal so cloth folds and wrinkles increase local opacity."));
		changed |= DrawRevertButton("##revert_normal_map", a_params.UseNormalMap, kDefaults.UseNormalMap);
	}

	if (UsesStaticStretchMode(a_params.AlphaMode) || UsesDynamicStretchMode(a_params.AlphaMode)) {
		if (ImGui::SliderFloat(T(TKEY("stretch_strength"), "Stretch Strength"), &a_params.StretchStrength, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
			changed = true;
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::Text("%s", T(TKEY("stretch_strength_tooltip"), "Controls how strongly fabric stretching opens thread gaps and increases sheerness (1.0 = geometric pitch opening, >1.0 = adds yarn thinning)."));
		changed |= DrawRevertButton("##revert_stretch", a_params.StretchStrength, kDefaults.StretchStrength);
	}

	if (a_params.AlphaMode == MaterialModel::DielectricGlass) {
		if (ImGui::SliderFloat(T(TKEY("glass_ior"), "Glass IOR"), &a_params.GlassIOR, 1.1f, 2.4f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
			changed = true;
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::Text("%s", T(TKEY("glass_ior_tooltip"), "Refractive index for Dielectric Glass mode (1.33 = water, 1.49 = acrylic, 1.52 = crown glass, 1.8+ = crystal)."));
		changed |= DrawRevertButton("##revert_glass_ior", a_params.GlassIOR, kDefaults.GlassIOR);
	}
	return changed;
}

void ExtendedTranslucency::DrawSettings()
{
	constexpr Settings kDefaults{};
	bool changed = false;
	if (ImGui::CollapsingHeader(T(TKEY("default_material_header"), "Default Material"), ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("ETDefaultMaterial");
		// The default material's controls are bound to `settings` directly so scenes can override them.
		changed |= DrawMaterialParamsEditor(settings, true);
		if (settings.AlphaMode != MaterialModel::Disabled) {
			changed |= ImGui::SliderFloat(T(TKEY("transparency_increase"), "Transparency Increase"), &settings.AlphaReduction, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper())
				ImGui::Text("%s", T(TKEY("transparency_increase_tooltip"), "Translucent material will make the material more opaque on average, which could be different from the intent. Reduce the alpha to counter this effect and increase the dynamic range of the output."));
			changed |= DrawRevertButton("##revert_reduction", settings.AlphaReduction, kDefaults.AlphaReduction);

			changed |= ImGui::SliderFloat(T(TKEY("alpha_increase"), "Alpha Increase"), &settings.AlphaIncrease, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper())
				ImGui::Text("%s", T(TKEY("alpha_increase_tooltip"), "Additively increases the surface alpha before view-angle translucency is applied (clamped to [0, 1])."));
			changed |= DrawRevertButton("##revert_alpha_increase", settings.AlphaIncrease, kDefaults.AlphaIncrease);

			changed |= ImGui::SliderFloat(T(TKEY("softness"), "Softness"), &settings.AlphaSoftness, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper())
				ImGui::Text("%s", T(TKEY("softness_tooltip"), "Control the softness of the alpha increase. In refined fabric modes, smoothly transitions from crisp single-ply opaque threads (0) to soft multi-ply / Beer-Lambert yarns (1)."));
			changed |= DrawRevertButton("##revert_softness", settings.AlphaSoftness, kDefaults.AlphaSoftness);

			changed |= ImGui::SliderFloat(T(TKEY("blend_weight"), "Blend Weight"), &settings.AlphaStrength, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper())
				ImGui::Text("%s", T(TKEY("blend_weight_tooltip"), "Control the blend back toward the original flat alpha (0 = full effect, 1 = original flat alpha)."));
			changed |= DrawRevertButton("##revert_strength", settings.AlphaStrength, kDefaults.AlphaStrength);

			if (IsRefinedFabricMode(settings.AlphaMode)) {
				changed |= ImGui::SliderFloat(T(TKEY("thread_thickness"), "Thread Thickness"), &settings.ThreadThickness, 0.1f, 1.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				if (auto _tt = Util::HoverTooltipWrapper())
					ImGui::Text("%s", T(TKEY("thread_thickness_tooltip"), "Cross-sectional thickness-to-width ratio of woven threads (1.0 = circular yarn, <1.0 = flattened woven silk/nylon ribbons, >1.0 = thick knit)."));
				changed |= DrawRevertButton("##revert_thickness", settings.ThreadThickness, kDefaults.ThreadThickness);

				changed |= ImGui::SliderFloat(T(TKEY("wetness_strength"), "Wetness Response"), &settings.WetnessStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				if (auto _tt = Util::HoverTooltipWrapper())
					ImGui::Text("%s", T(TKEY("wetness_strength_tooltip"), "How strongly environmental wetness (Wetness Effects rain, splashes, and water) increases fabric translucency via refractive index matching (0 = waterproof, 1 = full physical response)."));
				changed |= DrawRevertButton("##revert_wetness_strength", settings.WetnessStrength, kDefaults.WetnessStrength);

				if (settings.WetnessStrength > 0.0f) {
					changed |= ImGui::SliderFloat(T(TKEY("fiber_ior"), "Fiber IOR"), &settings.FiberIOR, 1.40f, 1.72f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
					if (auto _tt = Util::HoverTooltipWrapper())
						ImGui::Text("%s", T(TKEY("fiber_ior_tooltip"), "Fiber refractive index controlling wet index-matching transparency (1.53-1.54 = cotton/nylon/linen, 1.56 = silk, 1.62 = polyester)."));
					changed |= DrawRevertButton("##revert_fiber_ior", settings.FiberIOR, kDefaults.FiberIOR);

					changed |= ImGui::SliderFloat(T(TKEY("wetness_swelling"), "Wetness Swelling"), &settings.WetnessSwelling, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
					if (auto _tt = Util::HoverTooltipWrapper())
						ImGui::Text("%s", T(TKEY("wetness_swelling_tooltip"), "Hydrophilic radial yarn swelling when wet (0.0 = nylon/polyester, 0.35-0.50 = cotton/linen)."));
					changed |= DrawRevertButton("##revert_wetness_swelling", settings.WetnessSwelling, kDefaults.WetnessSwelling);
				}
			}

			if (IsRefined2DMode(settings.AlphaMode)) {
				bool useNormalMap = settings.UseNormalMap != 0;
				if (ImGui::Checkbox(T(TKEY("use_normal_map"), "Use Normal Map"), &useNormalMap)) {
					settings.UseNormalMap = useNormalMap ? 1u : 0u;
					changed = true;
				}
				if (auto _tt = Util::HoverTooltipWrapper())
					ImGui::Text("%s", T(TKEY("use_normal_map_tooltip"), "Align the 2D fabric tangent basis to the normal-mapped surface normal so cloth folds and wrinkles increase local opacity."));
				changed |= DrawRevertButton("##revert_normal_map", settings.UseNormalMap, kDefaults.UseNormalMap);
			}

			if (UsesStaticStretchMode(settings.AlphaMode) || UsesDynamicStretchMode(settings.AlphaMode)) {
				changed |= ImGui::SliderFloat(T(TKEY("stretch_strength"), "Stretch Strength"), &settings.StretchStrength, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				if (auto _tt = Util::HoverTooltipWrapper())
					ImGui::Text("%s", T(TKEY("stretch_strength_tooltip"), "Controls how strongly fabric stretching opens thread gaps and increases sheerness (1.0 = geometric pitch opening, >1.0 = adds yarn thinning)."));
				changed |= DrawRevertButton("##revert_stretch", settings.StretchStrength, kDefaults.StretchStrength);
			}

			if (settings.AlphaMode == MaterialModel::DielectricGlass) {
				changed |= ImGui::SliderFloat(T(TKEY("glass_ior"), "Glass IOR"), &settings.GlassIOR, 1.1f, 2.4f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				if (auto _tt = Util::HoverTooltipWrapper())
					ImGui::Text("%s", T(TKEY("glass_ior_tooltip"), "Refractive index for Dielectric Glass mode (1.33 = water, 1.49 = acrylic, 1.52 = crown glass, 1.8+ = crystal)."));
				changed |= DrawRevertButton("##revert_glass_ior", settings.GlassIOR, kDefaults.GlassIOR);
			}
		}
		changed |= ImGui::Checkbox(T(TKEY("skinned_mesh_only"), "Skinned Mesh Only"), &settings.SkinnedOnly);
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::Text("%s", T(TKEY("skinned_mesh_only_tooltip"), "Only meshes without a per-mesh override or NIF setting that are skinned use the default material. Meshes forced to \"Use Default\" in the scene browser ignore this filter."));
		changed |= DrawRevertButton("##revert_skinned_only", settings.SkinnedOnly, kDefaults.SkinnedOnly);
		ImGui::PopID();
	}
	if (changed)
		BumpSettingsRevision();
	ETMeshConfig::DrawUI();
}

void ExtendedTranslucency::LoadSettings(json& o_json)
{
	settings = o_json;
	SanitizeParams(settings, Settings{});
	ETMeshConfig::Load();
	BumpSettingsRevision();
}

void ExtendedTranslucency::SaveSettings(json& o_json)
{
	o_json = settings;
}

void ExtendedTranslucency::RestoreDefaultSettings()
{
	settings = {};
	BumpSettingsRevision();
}

#undef I18N_KEY_PREFIX
