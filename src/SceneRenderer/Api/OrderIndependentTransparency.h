#pragma once

// Public contract for Order Independent Transparency between Features/* and SceneRenderer/*.
// No Features/* includes here: Features/OrderIndependentTransparency and the DCLF integration install hooks through this header.

#include <array>
#include <cstdint>

namespace org
{
	class RenderPassBuilder;
	struct DeclaredViewToken;
}

namespace SceneRenderer::Api
{
	/** @brief OIT capture/resolve mode active for the current frame/revision. */
	enum class OitMode : std::uint8_t
	{
		Off = 0,
		At = 1,         // Per-pixel linked list (adaptive transparency)
		Blended = 2,    // Weighted blended OIT (3 MRT targets)
		Visualize = 3,  // Per-pixel linked list layer-count heatmap
	};

	/** @brief Declared WBOIT MRT views and pre-water depth resolved by ForwardSite during recording. */
	struct OitForwardTokens
	{
		std::array<org::DeclaredViewToken, 3> colours{};
		org::DeclaredViewToken preWaterDepth{};
		bool hasWaterDepthCopy = false;
	};

	/** @brief Hooks installed by the OIT DCLF integration; read by SceneRenderer without depending on Features/. */
	struct OitForwardHooks
	{
		OitMode (*activeMode)() = nullptr;
		bool (*activeWriteDepth)() = nullptr;
		float (*distanceThreshold)() = nullptr;
		void (*declareForward)(org::RenderPassBuilder& a_builder, OitMode a_mode, OitForwardTokens& a_out) = nullptr;
	};

	void SetOitForwardHooks(const OitForwardHooks& a_hooks);
	const OitForwardHooks& GetOitForwardHooks();

	/** @brief Maps OitMode to the pipeline stage key value (0 = Off, 1 = PPLL, 2 = WBOIT). */
	inline constexpr std::uint8_t OitStageModeOf(OitMode a_mode)
	{
		switch (a_mode) {
		case OitMode::At:
		case OitMode::Visualize:
			return 1;
		case OitMode::Blended:
			return 2;
		case OitMode::Off:
		default:
			return 0;
		}
	}
}
