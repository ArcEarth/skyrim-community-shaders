#pragma once

#include "RenderGraph/Port.h"

#include <cstdint>
#include <memory>
#include <string_view>

namespace FrameAnchors
{
	class Texture;
}

namespace org
{
	class RenderPassBuilder;
	class RenderPass;
}

namespace SceneRenderer::Api
{
	enum class OitMode : std::uint8_t;
	struct OitForwardTokens;
}

/**
 * @brief Render-graph resources and passes for Order Independent Transparency.
 *
 * Publishes alpha-only, alpha-depth, and pre-water depth copy textures once at setup so Water and SSR
 * can bind them across epochs. Declares persistent PPLL buffers and transient WBOIT MRT targets whose
 * sizes follow RenderSize and OIT settings via Frame revisions.
 */
class OrderIndependentTransparencyPasses : public RenderGraph::Port<OrderIndependentTransparencyPasses>
{
public:
	static constexpr std::string_view kName = "Order Independent Transparency";

	static constexpr std::string_view kAlphaOnlyId = "cs.oit.alpha-only";
	static constexpr std::string_view kAlphaDepthId = "cs.oit.alpha-depth";
	static constexpr std::string_view kWaterDepthCopyId = "cs.oit.water-depth-copy";

	struct BufferInfo
	{
		std::uint32_t headerRefSlot = 0;
		std::uint32_t nodesRefSlot = 0;
		std::uint32_t maxListNodes = 0;
		std::uint32_t renderWidth = 0;
		std::uint32_t renderHeight = 0;
		std::uint64_t headerBytes = 0;
		std::uint64_t nodesBytes = 0;
	};

	/** @brief Once, at SetupResources. */
	void Setup();

	/** @brief Current PPLL buffer metadata and descriptor slots for SharedData. Render thread. */
	BufferInfo CurrentBufferInfo() const;

	/** @brief Active OIT mode for the adopted frame revision. */
	SceneRenderer::Api::OitMode ActiveMode() const;

	/** @brief Whether depth resolve writes are enabled for the adopted frame revision. */
	bool ActiveWriteDepth() const;

	/** @brief Declares PPLL UAV buffers or WBOIT MRT RTs + water depth copy SRV on the forward draw pass. */
	void DeclareForwardOitResources(org::RenderPassBuilder& a_builder, SceneRenderer::Api::OitMode a_mode, SceneRenderer::Api::OitForwardTokens& a_out) const;

	/** @brief Copies main depth into kWaterDepthCopyId and (for PPLL/Visualize) clears header and allocator. */
	std::shared_ptr<org::RenderPass> MakePreparePass(FrameAnchors::Texture a_mainDepth, SceneRenderer::Api::OitMode a_mode) const;

	/** @brief Resolves captured OIT layers onto mainColour, kAlphaOnlyId, and optionally kAlphaDepthId + mainDepth. */
	std::shared_ptr<org::RenderPass> MakeResolvePass(FrameAnchors::Texture a_mainColour, FrameAnchors::Texture a_mainDepth,
		SceneRenderer::Api::OitMode a_mode, bool a_writeDepth) const;

	struct Impl;

	~OrderIndependentTransparencyPasses();

private:
	friend class RenderGraph::Port<OrderIndependentTransparencyPasses>;
	OrderIndependentTransparencyPasses();

	std::unique_ptr<Impl> impl;
};
