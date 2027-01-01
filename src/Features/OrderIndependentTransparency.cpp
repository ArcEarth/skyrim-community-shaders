#include "OrderIndependentTransparency.h"

#include "Features/OrderIndependentTransparency/OrderIndependentTransparencyPasses.h"
#include "I18n/I18n.h"
#include "SceneRenderer/Api/OrderIndependentTransparency.h"
#include "Utils/DebugSection.h"
#include "Utils/UI.h"

#include <algorithm>
#include <cmath>
#include <format>

#define I18N_KEY_PREFIX "feature.oit."

namespace
{
	constexpr std::uint32_t kOitCaptureMultiplicativeFlag = 1u << 0;
	constexpr std::uint32_t kOitEnabledFlag = 1u << 1;

	OrderIndependentTransparency::Method SanitizeMethod(int a_raw)
	{
		if (a_raw < static_cast<int>(OrderIndependentTransparency::OIT_DISABLED) ||
			a_raw > static_cast<int>(OrderIndependentTransparency::OIT_RVO)) {
			return OrderIndependentTransparency::OIT_AT;
		}
		if (a_raw == static_cast<int>(OrderIndependentTransparency::OIT_RVO)) {
			logger::warn("[OIT] Method 'RVO' (MLAB/ROV) is unavailable on the OpenRenderGraph backend (no fragment shader interlock/ROV); falling back to 'AT'.");
			return OrderIndependentTransparency::OIT_AT;
		}
		return static_cast<OrderIndependentTransparency::Method>(a_raw);
	}

	std::uint32_t SanitizeBufferSize(std::uint32_t a_size)
	{
		return std::clamp(a_size, 2u, 16u);
	}

	std::uint32_t SanitizeMaxLayers(std::uint32_t a_layers)
	{
		const std::uint32_t clamped = std::clamp(a_layers, 4u, 32u);
		return std::clamp(((clamped + 2u) / 4u) * 4u, 4u, 32u);
	}

	const char* MethodLabel(OrderIndependentTransparency::Method a_method)
	{
		switch (a_method) {
		case OrderIndependentTransparency::OIT_DISABLED:
			return "Disabled";
		case OrderIndependentTransparency::OIT_VISUALIZE:
			return "Visualize";
		case OrderIndependentTransparency::OIT_AT:
			return "AT (PPLL)";
		case OrderIndependentTransparency::OIT_BLENDED:
			return "Blended (WBOIT)";
		case OrderIndependentTransparency::OIT_RVO:
			return "RVO (Unavailable)";
		default:
			return "Unknown";
		}
	}
}

OrderIndependentTransparency::OrderIndependentTransparency()
{
	settings.Method.Bind(CS::SettingRegistry::Declare("OrderIndependentTransparency.Method"));
	settings.BufferSize.Bind(CS::SettingRegistry::Declare("OrderIndependentTransparency.BufferSize"));
	settings.MaxLayers.Bind(CS::SettingRegistry::Declare("OrderIndependentTransparency.MaxLayers"));
	settings.WriteDepth.Bind(CS::SettingRegistry::Declare("OrderIndependentTransparency.WriteDepth"));
}

void OrderIndependentTransparency::SetupResources()
{
	OrderIndependentTransparencyPasses::Get().Setup();
	UpdateShaderConstantBuffer();
}

void OrderIndependentTransparency::BeginRender()
{
	UpdateShaderConstantBuffer();
}

void OrderIndependentTransparency::UpdateShaderConstantBuffer()
{
	const auto info = OrderIndependentTransparencyPasses::Get().CurrentBufferInfo();
	const auto method = SanitizeMethod(settings.Method.Get());
	const bool enabled = loaded && method != Method::OIT_DISABLED;

	featureCB.MaxListNodes = info.maxListNodes;
	featureCB.Flags = (settings.CaptureMultiplicativeLayer ? kOitCaptureMultiplicativeFlag : 0u) | (enabled ? kOitEnabledFlag : 0u);
	featureCB.AlphaThreshold = std::clamp(settings.AlphaThreshold, 0.0f, 0.1f);
	featureCB.DepthThreshold = std::clamp(settings.DepthThreshold, 0.9f, 1.0f);
	featureCB.WBOITAdditiveAlphaScale = std::clamp(settings.WBOITAdditiveAlphaScale, 0.0f, 1.0f);
	featureCB.WBOITMinProjectedDistance = std::clamp(settings.WBOITMinProjectedDistance, 0.0f, 1.0f);
	featureCB.WBOITWeightMin = std::clamp(settings.WBOITWeightMin, 0.0f, 10.0f);
	featureCB.WBOITWeightMax = std::clamp(settings.WBOITWeightMax, featureCB.WBOITWeightMin, 10.0f);
	featureCB.SSRAlphaScale = std::max(0.0f, settings.SSRAlphaScale);
	featureCB.HeaderRefSlot = info.headerRefSlot;
	featureCB.NodesRefSlot = info.nodesRefSlot;
	featureCB.RenderWidth = info.renderWidth;
}

void OrderIndependentTransparency::LoadSettings(json& o_json)
{
	Settings defaults{};
	int method = defaults.Method.Get();
	std::uint32_t bufferSize = defaults.BufferSize.Get();
	std::uint32_t maxLayers = defaults.MaxLayers.Get();
	bool writeDepth = defaults.WriteDepth.Get();

	if (o_json.contains("Method")) {
		const auto& m = o_json["Method"];
		if (m.is_string()) {
			const auto s = m.get<std::string>();
			if (s == "Disabled")
				method = OIT_DISABLED;
			else if (s == "Visualize")
				method = OIT_VISUALIZE;
			else if (s == "AT")
				method = OIT_AT;
			else if (s == "Blended")
				method = OIT_BLENDED;
			else if (s == "RVO")
				method = OIT_RVO;
		} else if (m.is_number_integer()) {
			method = m.get<int>();
		}
	}
	if (o_json.contains("BufferSize") && o_json["BufferSize"].is_number_integer())
		bufferSize = o_json["BufferSize"].get<std::uint32_t>();
	if (o_json.contains("MaxLayers") && o_json["MaxLayers"].is_number_integer())
		maxLayers = o_json["MaxLayers"].get<std::uint32_t>();
	if (o_json.contains("WriteDepth") && o_json["WriteDepth"].is_boolean())
		writeDepth = o_json["WriteDepth"].get<bool>();

	settings.Method = static_cast<int>(SanitizeMethod(method));
	settings.BufferSize = SanitizeBufferSize(bufferSize);
	settings.MaxLayers = SanitizeMaxLayers(maxLayers);
	settings.WriteDepth = writeDepth;

	if (o_json.contains("AlphaThreshold") && o_json["AlphaThreshold"].is_number())
		settings.AlphaThreshold = std::clamp(o_json["AlphaThreshold"].get<float>(), 0.0f, 0.1f);
	if (o_json.contains("DepthThreshold") && o_json["DepthThreshold"].is_number())
		settings.DepthThreshold = std::clamp(o_json["DepthThreshold"].get<float>(), 0.9f, 1.0f);
	if (o_json.contains("DistanceThreshold") && o_json["DistanceThreshold"].is_number())
		settings.DistanceThreshold = std::clamp(o_json["DistanceThreshold"].get<float>(), 0.0f, Settings::InfDistanceThreshold);
	if (o_json.contains("CaptureMultiplicativeLayer") && o_json["CaptureMultiplicativeLayer"].is_boolean())
		settings.CaptureMultiplicativeLayer = o_json["CaptureMultiplicativeLayer"].get<bool>();
	if (o_json.contains("OverrideRenderTargets") && o_json["OverrideRenderTargets"].is_boolean())
		settings.OverrideRenderTargets = o_json["OverrideRenderTargets"].get<bool>();
	if (o_json.contains("WriteDepthThreshold") && o_json["WriteDepthThreshold"].is_number())
		settings.WriteDepthThreshold = std::clamp(o_json["WriteDepthThreshold"].get<float>(), 0.0f, 1.0f);
	if (o_json.contains("WBOITAdditiveAlphaScale") && o_json["WBOITAdditiveAlphaScale"].is_number())
		settings.WBOITAdditiveAlphaScale = std::clamp(o_json["WBOITAdditiveAlphaScale"].get<float>(), 0.0f, 1.0f);
	if (o_json.contains("WBOITMinProjectedDistance") && o_json["WBOITMinProjectedDistance"].is_number())
		settings.WBOITMinProjectedDistance = std::clamp(o_json["WBOITMinProjectedDistance"].get<float>(), 0.0f, 1.0f);
	if (o_json.contains("WBOITWeightMin") && o_json["WBOITWeightMin"].is_number())
		settings.WBOITWeightMin = std::clamp(o_json["WBOITWeightMin"].get<float>(), 0.0f, 10.0f);
	if (o_json.contains("WBOITWeightMax") && o_json["WBOITWeightMax"].is_number())
		settings.WBOITWeightMax = std::clamp(o_json["WBOITWeightMax"].get<float>(), settings.WBOITWeightMin, 10.0f);
	if (o_json.contains("SSRAlphaScale") && o_json["SSRAlphaScale"].is_number())
		settings.SSRAlphaScale = std::max(0.0f, o_json["SSRAlphaScale"].get<float>());

	UpdateShaderConstantBuffer();
}

void OrderIndependentTransparency::SaveSettings(json& o_json)
{
	const auto methodName = [](int a_method) {
		switch (a_method) {
		case OIT_DISABLED:
			return "Disabled";
		case OIT_VISUALIZE:
			return "Visualize";
		case OIT_AT:
			return "AT";
		case OIT_BLENDED:
			return "Blended";
		case OIT_RVO:
			return "RVO";
		default:
			return "AT";
		}
	};
	o_json = json{
		{ "Method", methodName(settings.Method.Get()) },
		{ "BufferSize", settings.BufferSize.Get() },
		{ "MaxLayers", settings.MaxLayers.Get() },
		{ "AlphaThreshold", settings.AlphaThreshold },
		{ "DepthThreshold", settings.DepthThreshold },
		{ "DistanceThreshold", settings.DistanceThreshold },
		{ "CaptureMultiplicativeLayer", settings.CaptureMultiplicativeLayer },
		{ "OverrideRenderTargets", settings.OverrideRenderTargets },
		{ "WriteDepth", settings.WriteDepth.Get() },
		{ "WriteDepthThreshold", settings.WriteDepthThreshold },
		{ "WBOITAdditiveAlphaScale", settings.WBOITAdditiveAlphaScale },
		{ "WBOITMinProjectedDistance", settings.WBOITMinProjectedDistance },
		{ "WBOITWeightMin", settings.WBOITWeightMin },
		{ "WBOITWeightMax", settings.WBOITWeightMax },
		{ "SSRAlphaScale", settings.SSRAlphaScale },
	};
}

void OrderIndependentTransparency::RestoreDefaultSettings()
{
	const Settings defaults{};
	settings.Method = defaults.Method.Get();
	settings.BufferSize = defaults.BufferSize.Get();
	settings.MaxLayers = defaults.MaxLayers.Get();
	settings.AlphaThreshold = defaults.AlphaThreshold;
	settings.DepthThreshold = defaults.DepthThreshold;
	settings.DistanceThreshold = defaults.DistanceThreshold;
	settings.CaptureMultiplicativeLayer = defaults.CaptureMultiplicativeLayer;
	settings.OverrideRenderTargets = defaults.OverrideRenderTargets;
	settings.WriteDepth = defaults.WriteDepth.Get();
	settings.WriteDepthThreshold = defaults.WriteDepthThreshold;
	settings.WBOITAdditiveAlphaScale = defaults.WBOITAdditiveAlphaScale;
	settings.WBOITMinProjectedDistance = defaults.WBOITMinProjectedDistance;
	settings.WBOITWeightMin = defaults.WBOITWeightMin;
	settings.WBOITWeightMax = defaults.WBOITWeightMax;
	settings.SSRAlphaScale = defaults.SSRAlphaScale;
	UpdateShaderConstantBuffer();
}

void OrderIndependentTransparency::DrawSettings()
{
	bool cbDirty = false;
	const int currentMethod = settings.Method.Get();

	if (ImGui::TreeNodeEx(T(TKEY("method"), "Method"), ImGuiTreeNodeFlags_DefaultOpen)) {
		int editedMethod = currentMethod;
		ImGui::RadioButton(T(TKEY("method_disabled"), "Disabled"), &editedMethod, Method::OIT_DISABLED);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("method_disabled_tooltip"), "Disable OIT without unloading the feature."));
		}
		ImGui::RadioButton(T(TKEY("method_visualize"), "Visualize (Performance Tuning)"), &editedMethod, Method::OIT_VISUALIZE);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("method_visualize_tooltip"),
								  "Visualizes the number of transparent layers blended per pixel.\n"
								  "Use this to tune performance settings.\n"
								  "Layer counts progress from blue through cyan, green, yellow, orange, red, purple, and white."));
		}
		ImGui::RadioButton(T(TKEY("method_blended"), "Fast Approximation (Fog, Hair, Grass, ...)"), &editedMethod, Method::OIT_BLENDED);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("method_blended_tooltip"),
								  "Uses weighted, blended OIT.\n"
								  "Fast, but approximate: dense or highly opaque layers can appear overbright.\n"
								  "Best for volumetric fog, hair, and grass with many overlapping layers.\n"
								  "Has a negligible to minimal performance cost."));
		}
		ImGui::RadioButton(T(TKEY("method_adaptive"), "Balanced (Characters, Clothing, ...)"), &editedMethod, Method::OIT_AT);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("method_adaptive_tooltip"),
								  "Uses adaptive transparency.\n"
								  "Accurate up to the configured maximum layer count; additional layers use an error approximation.\n"
								  "Fast, but may flicker or show artifacts beyond the layer limit.\n"
								  "Typically uses about 10% more GPU time and is memory-bound."));
		}
		{
			Util::DisableGuard disabled(true);
			int rvoDummy = currentMethod;
			ImGui::RadioButton(T(TKEY("method_stable"), "Stable (Slow)"), &rvoDummy, Method::OIT_RVO);
		}
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("method_stable_unavailable_tooltip"),
								  "Unavailable on OpenRenderGraph (BasicRHI does not expose VK_EXT_fragment_shader_interlock / Rasterizer Ordered Views). Use Balanced (AT) or Fast Approximation (WBOIT)."));
		}

		if (editedMethod != currentMethod && editedMethod != Method::OIT_RVO) {
			settings.Method = editedMethod;
			cbDirty = true;
		}
		ImGui::TreePop();
	}

	ImGui::Spacing();
	if (settings.Method.Get() == Method::OIT_BLENDED && ImGui::TreeNodeEx(T(TKEY("wboit_parameters"), "Tuning"), ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::TextWrapped("%s", T(TKEY("wboit_advanced_tuning"), "For advanced tuning, edit WBOITWeight.hlsli directly."));
		cbDirty |= ImGui::SliderFloat(T(TKEY("wboit_additive_alpha_scale"), "Additive Alpha Scale"), &settings.WBOITAdditiveAlphaScale, 0.f, 1.f, "%.3f");
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("wboit_additive_alpha_scale_tooltip"), "Adjust this when additive Lighting or Particle effects have sharp visible boundaries."));
		}
		cbDirty |= ImGui::SliderFloat(T(TKEY("wboit_min_projected_distance"), "Minimum Projected Distance"), &settings.WBOITMinProjectedDistance, 0.f, 1.f, "%.3f");
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("wboit_min_projected_distance_tooltip"), "Increase this when rain or snow particles appear overbright."));
		}
		cbDirty |= ImGui::SliderFloat(T(TKEY("wboit_min_final_weight"), "Minimum Final Weight"), &settings.WBOITWeightMin, 0.f, settings.WBOITWeightMax, "%.3f");
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("wboit_final_weight_tooltip"),
								  "Controls the final WBOIT weight range.\n"
								  "A wider range improves close-layer accuracy, favoring clothing.\n"
								  "A narrower range reduces overbright distant layers, favoring fog."));
		}
		cbDirty |= ImGui::SliderFloat(T(TKEY("wboit_max_final_weight"), "Maximum Final Weight"), &settings.WBOITWeightMax, settings.WBOITWeightMin, 10.f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("wboit_final_weight_tooltip"),
								  "Controls the final WBOIT weight range.\n"
								  "A wider range improves close-layer accuracy, favoring clothing.\n"
								  "A narrower range reduces overbright distant layers, favoring fog."));
		}
		ImGui::TreePop();
	}

	ImGui::Spacing();
	if (ImGui::TreeNodeEx(T(TKEY("compatibility"), "Compatibility"), ImGuiTreeNodeFlags_DefaultOpen)) {
		cbDirty |= ImGui::Checkbox(T(TKEY("multiplicative_blend_support"), "Multiplicative Blend Support"), &settings.CaptureMultiplicativeLayer);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("multiplicative_blend_support_tooltip"),
								  "Captures grayscale multiplicative blend layers in OIT.\n"
								  "Colored multiplicative blend layers are not supported."));
		}
		bool writeDepth = settings.WriteDepth.Get();
		if (ImGui::Checkbox(T(TKEY("write_depth"), "Write Depth"), &writeDepth)) {
			settings.WriteDepth = writeDepth;
			cbDirty = true;
		}
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("write_depth_tooltip"),
								  "Allows OIT composition to write depth for meshes with the Write Depth flag.\n"
								  "Requires pixel shader resolve.\n"
								  "Applies to all Lighting shader materials, excluding Effect shaders."));
		}
		cbDirty |= ImGui::SliderFloat(T(TKEY("ssr_alpha_scale"), "SSR Alpha Scale"), &settings.SSRAlphaScale, 0.f, 1.f, "%.3f");
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("ssr_alpha_scale_tooltip"),
								  "Scales the alpha value used for screen space reflections (SSR).\n"
								  "Adjusting this can affect the visibility and intensity of reflections.\n"
								  "Use Ctrl+Click to input value beyond 1.0\n"));
		}
		ImGui::TreePop();
	}

	ImGui::Spacing();
	if (ImGui::TreeNodeEx(T(TKEY("performance"), "Performance"), ImGuiTreeNodeFlags_DefaultOpen)) {
		{
			Util::DisableGuard disabled(settings.Method.Get() != Method::OIT_AT && settings.Method.Get() != Method::OIT_VISUALIZE);
			int bufferSize = static_cast<int>(settings.BufferSize.Get());
			if (ImGui::SliderInt(T(TKEY("pixel_buffer_size"), "Pixel Buffer Size"), &bufferSize, 2, 16, "%d", ImGuiSliderFlags_AlwaysClamp)) {
				settings.BufferSize = SanitizeBufferSize(static_cast<std::uint32_t>(bufferSize));
				cbDirty = true;
			}
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("pixel_buffer_size_tooltip"),
									  "Multiplier of the back-buffer size reserved for transparent layers.\n"
									  "Buffer overflow can cause flickering.\n"
									  "Adjust for your system's available performance and memory."));
			}
		}
		{
			Util::DisableGuard disabled(settings.Method.Get() != Method::OIT_AT);
			int maxLayers = static_cast<int>(settings.MaxLayers.Get());
			if (ImGui::SliderInt(T(TKEY("max_layers"), "Maximum Layers"), &maxLayers, 4, 32, "%d", ImGuiSliderFlags_AlwaysClamp)) {
				const std::uint32_t rounded = SanitizeMaxLayers(static_cast<std::uint32_t>(maxLayers));
				if (rounded != settings.MaxLayers.Get()) {
					settings.MaxLayers = rounded;
					cbDirty = true;
				}
			}
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("max_layers_tooltip"),
									  "Maximum number of layers blended during OIT composition.\n"
									  "Layers beyond this limit can introduce artifacts.\n"
									  "Increasing this value can reduce performance."));
			}
		}
		cbDirty |= ImGui::SliderFloat(T(TKEY("alpha_cutoff"), "Alpha Cutoff"), &settings.AlphaThreshold, 0.0f, 0.1f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("alpha_cutoff_tooltip"),
								  "Pixels below this alpha value are discarded.\n"
								  "Increasing it can slightly improve performance but may introduce visible artifacts.\n"
								  "For example, values above 0.01 can fade rain particles."));
		}
		cbDirty |= ImGui::SliderFloat(T(TKEY("depth_cutoff"), "Depth Cutoff"), &settings.DepthThreshold, 0.9f, 1.0f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("depth_cutoff_tooltip"),
								  "Screen-space depth threshold used to avoid z-fighting from 32-bit floating-point precision limits.\n"
								  "Decrease it if overlapping transparent surfaces z-fight.\n"
								  "Values that are too low can make surfaces disappear."));
		}
		{
			Util::DisableGuard disabled(settings.Method.Get() == Method::OIT_BLENDED);
			ImGui::SliderFloat(T(TKEY("distance_threshold"), "Distance Threshold"), &settings.DistanceThreshold, 0.f, Settings::InfDistanceThreshold, "%.0f units");
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("distance_threshold_tooltip"),
									  "Starts capturing OIT at this camera distance to exclude distant, complex volumetric fog.\n"
									  "Decrease it if distant fog reduces performance or flickers.\n"
									  "Use Visualize mode to tune the threshold.\n"
									  "1 unit = 1.428 cm or 0.5625 in."));
			}
		}
		ImGui::TreePop();
	}

	if (cbDirty)
		UpdateShaderConstantBuffer();
}

void OrderIndependentTransparency::DrawDebugSection()
{
	Util::DebugSection section;
	if (!section)
		return;
	const auto info = OrderIndependentTransparencyPasses::Get().CurrentBufferInfo();
	const auto activeMode = OrderIndependentTransparencyPasses::Get().ActiveMode();
	const char* activeLabel = "Off";
	switch (activeMode) {
	case SceneRenderer::Api::OitMode::At:
		activeLabel = "AT (PPLL)";
		break;
	case SceneRenderer::Api::OitMode::Blended:
		activeLabel = "Blended (WBOIT)";
		break;
	case SceneRenderer::Api::OitMode::Visualize:
		activeLabel = "Visualize";
		break;
	default:
		break;
	}
	ImGui::Text("Configured Method: %s", MethodLabel(static_cast<Method>(settings.Method.Get())));                                              // i18n-ignore
	ImGui::Text("Active Graph Mode: %s", activeLabel);                                                                                         // i18n-ignore
	ImGui::Text("Render Extent: %u x %u", info.renderWidth, info.renderHeight);                                                                // i18n-ignore
	ImGui::Text("PPLL Max Nodes: %u", info.maxListNodes);                                                                                      // i18n-ignore
	ImGui::Text("Header Buffer: %.2f MB (SRV slot %u)", static_cast<double>(info.headerBytes) / (1024.0 * 1024.0), info.headerRefSlot);        // i18n-ignore
	ImGui::Text("Nodes Buffer: %.2f MB (SRV slot %u)", static_cast<double>(info.nodesBytes) / (1024.0 * 1024.0), info.nodesRefSlot);           // i18n-ignore
}

#undef I18N_KEY_PREFIX
