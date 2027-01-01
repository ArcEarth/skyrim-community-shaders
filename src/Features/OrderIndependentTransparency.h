#pragma once

#include "Feature.h"
#include "Utils/Setting.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

struct OrderIndependentTransparency final : Feature
{
	static constexpr std::string_view MOD_ID = "187431";

	virtual inline std::string GetName() override { return "Order Independent Transparency"; }
	virtual std::string GetDisplayName() override { return T("feature.oit.name", "Order Independent Transparency"); }
	virtual inline std::string GetShortName() override { return "OrderIndependentTransparency"; }
	virtual inline std::string GetFeatureModLink() override { return MakeNexusModURL(MOD_ID); }
	virtual inline std::string_view GetShaderDefineName() override { return {}; }
	virtual std::string_view GetCategory() const override { return FeatureCategories::kTransparency; }
	virtual bool IsDisabledByDefault() const override { return false; }
	virtual bool IsCore() const override { return false; }
	virtual bool HasShaderDefine(RE::BSShader::Type) override { return false; }

	virtual std::pair<std::string, std::vector<std::string>> GetFeatureSummary() override
	{
		return {
			T("feature.oit.description",
				"Order Independent Transparency (OIT) correctly blends overlapping transparent surfaces, such as water, hair, glass, foliage, and smoke."),
			{ T("feature.oit.key_feature_1", "Corrects water reflections and refraction") }
		};
	}

	// Enum values preserved for JSON compatibility across D3D11 and ORG builds.
	// OIT_RVO is not available on BasicRHI (no VK_EXT_fragment_shader_interlock / ROV support).
	enum Method : int
	{
		OIT_DISABLED = 0,
		OIT_VISUALIZE = 1,
		OIT_AT = 2,
		OIT_BLENDED = 3,
		OIT_RVO = 4,
	};

	struct Settings
	{
		static constexpr float InfDistanceThreshold = 200'000.f;
		CS::Setting<int> Method = static_cast<int>(OrderIndependentTransparency::OIT_AT);
		CS::Setting<std::uint32_t> BufferSize = 8u;
		CS::Setting<std::uint32_t> MaxLayers = 8u;
		float AlphaThreshold = 0.f;
		float DepthThreshold = 1.f;
		float DistanceThreshold = InfDistanceThreshold;
		bool CaptureMultiplicativeLayer = true;
		bool OverrideRenderTargets = false;  // Legacy D3D11 key retained for JSON compatibility
		CS::Setting<bool> WriteDepth = true;
		float WriteDepthThreshold = 0.f;
		float WBOITAdditiveAlphaScale = 0.1f;
		float WBOITMinProjectedDistance = 0.2f;
		float WBOITWeightMin = 0.1f;
		float WBOITWeightMax = 1.f;
		float SSRAlphaScale = 1.f;
	};

	struct alignas(16) FeatureCB
	{
		std::uint32_t MaxListNodes = 0;
		std::uint32_t Flags = 0;
		float AlphaThreshold = 0.f;
		float DepthThreshold = 1.f;
		float WBOITAdditiveAlphaScale = 0.1f;
		float WBOITMinProjectedDistance = 0.2f;
		float WBOITWeightMin = 0.1f;
		float WBOITWeightMax = 1.f;
		float SSRAlphaScale = 1.f;
		std::uint32_t HeaderRefSlot = 0;
		std::uint32_t NodesRefSlot = 0;
		std::uint32_t RenderWidth = 0;
	};
	static_assert(sizeof(FeatureCB) == 48);

	FeatureCB featureCB{};
	Settings settings{};

	OrderIndependentTransparency();

	const FeatureCB& GetCommonBufferData() const { return featureCB; }
	void UpdateShaderConstantBuffer();

	virtual void SetupResources() override;
	virtual void BeginRender() override;
	virtual void DrawSettings() override;
	virtual void LoadSettings(json& o_json) override;
	virtual void SaveSettings(json& o_json) override;
	virtual void RestoreDefaultSettings() override;
	virtual bool HasDebugSection() const override { return true; }
	virtual void DrawDebugSection() override;
};
