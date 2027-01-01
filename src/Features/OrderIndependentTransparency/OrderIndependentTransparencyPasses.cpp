#include "OrderIndependentTransparencyPasses.h"

#include "EnginePorts/Targets/EngineTargetSet.h"
#include "Features/OrderIndependentTransparency.h"
#include "Globals.h"
#include "RenderGraph/BufferRefs.h"
#include "RenderGraph/ComputeProgram.h"
#include "RenderGraph/Fatal.h"
#include "RenderGraph/Frame/Declare.h"
#include "RenderGraph/Frame/Variables.h"
#include "RenderGraph/FrameAnchors.h"
#include "RenderGraph/GraphResources.h"
#include "RenderGraph/ProgramService.h"
#include "RenderGraph/PublishedResources.h"
#include "RenderGraph/RasterProgram.h"
#include "RenderGraph/ShaderBindings.h"
#include "SceneRenderer/Api/OrderIndependentTransparency.h"

#include <Render/PassBuilders.h>
#include <RenderPasses/Base/TypedRenderGraphPass.h>
#include <Resources/Buffers/Buffer.h>
#include <Resources/Buffers/VersionedBuffer.h>
#include <Resources/VersionedTexture.h>
#include <rhi_helpers.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace
{
	using OitMode = SceneRenderer::Api::OitMode;

	constexpr std::uint64_t kMaxListNodeElements = 0x0FFFFFF0ull;  // Caps structured buffer below 4 GiB (16B stride)
	constexpr std::uint32_t kHeaderStride = 4u;
	constexpr std::uint32_t kNodeStride = 16u;
	constexpr UINT kTextureViews = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;

	struct PreparePushPlain
	{
		ShaderBindings::Handle nativeDepth;
		ShaderBindings::Handle waterDepthCopy;
		std::uint32_t handlePad0 = 0;
		std::uint32_t handlePad1 = 0;
		std::uint32_t width;
		std::uint32_t height;
		std::uint32_t clearPpll;
		std::uint32_t pad;
	};
	static_assert(offsetof(PreparePushPlain, width) == 16);
	static_assert(sizeof(PreparePushPlain) == 32);

	struct PreparePushClear
	{
		ShaderBindings::Handle nativeDepth;
		ShaderBindings::Handle waterDepthCopy;
		ShaderBindings::Handle oitHeader;
		ShaderBindings::Handle oitNodes;
		std::uint32_t width;
		std::uint32_t height;
		std::uint32_t clearPpll;
		std::uint32_t pad;
	};
	static_assert(offsetof(PreparePushClear, width) == 16);
	static_assert(sizeof(PreparePushClear) == 32);

	struct ResolvePushPpll
	{
		ShaderBindings::Handle texWaterDepth;
		ShaderBindings::Handle oitHeader;
		ShaderBindings::Handle oitNodes;
		std::uint32_t handlePad = 0;
		std::uint32_t renderWidth;
		std::uint32_t pad0;
		std::uint32_t pad1;
		std::uint32_t pad2;
	};
	static_assert(offsetof(ResolvePushPpll, renderWidth) == 16);
	static_assert(sizeof(ResolvePushPpll) == 32);

	struct ResolvePushWboit
	{
		ShaderBindings::Handle texWaterDepth;
		ShaderBindings::Handle texFrontAccum;
		ShaderBindings::Handle texAllAccum;
		ShaderBindings::Handle texRevealage;
		std::uint32_t renderWidth;
		std::uint32_t pad0;
		std::uint32_t pad1;
		std::uint32_t pad2;
	};
	static_assert(offsetof(ResolvePushWboit, renderWidth) == 16);
	static_assert(sizeof(ResolvePushWboit) == 32);

	OitMode ModeFromSetting(int a_method)
	{
		switch (static_cast<OrderIndependentTransparency::Method>(a_method)) {
		case OrderIndependentTransparency::OIT_AT:
			return OitMode::At;
		case OrderIndependentTransparency::OIT_BLENDED:
			return OitMode::Blended;
		case OrderIndependentTransparency::OIT_VISUALIZE:
			return OitMode::Visualize;
		case OrderIndependentTransparency::OIT_DISABLED:
		case OrderIndependentTransparency::OIT_RVO:
		default:
			return OitMode::Off;
		}
	}

	bool UsesPpll(OitMode a_mode)
	{
		return a_mode == OitMode::At || a_mode == OitMode::Visualize;
	}

	std::uint32_t ClampedNodes(std::uint32_t a_width, std::uint32_t a_height, std::uint32_t a_multiplier)
	{
		const std::uint64_t pixels = std::uint64_t(std::max(1u, a_width)) * std::max(1u, a_height);
		const std::uint64_t nodes = pixels * std::clamp(a_multiplier, 2u, 16u);
		return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(nodes, 4ull, kMaxListNodeElements));
	}

	D3D11_BUFFER_DESC RawBufferDesc(std::uint32_t a_elements, std::uint32_t a_stride)
	{
		const std::uint64_t bytes = std::uint64_t(std::max(1u, a_elements)) * a_stride;
		D3D11_BUFFER_DESC desc{};
		desc.ByteWidth = static_cast<UINT>(bytes);
		desc.Usage = D3D11_USAGE_DEFAULT;
		desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
		desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
		desc.StructureByteStride = a_stride;
		return desc;
	}

	/** @brief kMAIN's RTV format, fixed for the session. */
	rhi::Format MainFormat()
	{
		namespace Targets = RenderGraph::Engine::Targets;
		const auto format = rhi::helpers::ToRHI(Targets::ViewFormat(Targets::Colour(static_cast<std::uint32_t>(RE::RENDER_TARGETS::kMAIN), Targets::View::Rtv)));
		return format != rhi::Format::Unknown ? format : rhi::Format::R16G16B16A16_Float;
	}

	/** @brief kMAIN's DSV format, fixed for the session. */
	rhi::Format MainDepthFormat()
	{
		namespace Targets = RenderGraph::Engine::Targets;
		const auto format = rhi::helpers::ToRHI(Targets::ViewFormat(Targets::Depth(static_cast<std::uint32_t>(RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN), Targets::View::Dsv)));
		return format != rhi::Format::Unknown ? format : rhi::Format::D24_UNorm_S8_UInt;
	}

	struct ResolveKey
	{
		OitMode mode = OitMode::Off;
		std::uint32_t maxLayers = 8;
		bool writeDepth = false;
		rhi::Format mainFormat = rhi::Format::R16G16B16A16_Float;
		rhi::Format depthFormat = rhi::Format::D24_UNorm_S8_UInt;

		bool operator==(const ResolveKey&) const = default;
	};

	std::shared_ptr<const RasterProgram> BuildResolveProgram(const ResolveKey& a_key)
	{
		// DeclareProgram treats a null return as fatal; fall back to the AT program when disabled.
		const OitMode mode = a_key.mode == OitMode::Off ? OitMode::At : a_key.mode;

		RasterProgram::Desc desc{};
		desc.pixelSource = "OIT/OITResolve.ps.hlsl";
		desc.vertexSource = RasterProgram::kFullscreenVertexShader;
		desc.constantWords = 8u;
		desc.defines.emplace_back(L"OIT_WRITE_DEPTH", a_key.writeDepth ? L"1" : L"0");
		if (mode == OitMode::Blended) {
			desc.defines.emplace_back(L"OIT_BLENDED", L"1");
		} else {
			desc.defines.emplace_back(L"OIT_NODE_COUNT", std::to_wstring(a_key.maxLayers));
			if (mode == OitMode::Visualize)
				desc.defines.emplace_back(L"OIT_DEBUG", L"1");
		}

		// RT0: main colour, premultiplied over blend RGB, preserve dest alpha.
		RasterProgram::Target rt0{};
		rt0.format = a_key.mainFormat;
		rt0.blend.enable = true;
		rt0.blend.srcColor = rhi::BlendFactor::One;
		rt0.blend.dstColor = rhi::BlendFactor::InvSrcAlpha;
		rt0.blend.colorOp = rhi::BlendOp::Add;
		rt0.blend.srcAlpha = rhi::BlendFactor::One;
		rt0.blend.dstAlpha = rhi::BlendFactor::Zero;
		rt0.blend.alphaOp = rhi::BlendOp::Add;
		rt0.blend.writeMask = rhi::ColorWriteEnable::All;

		// RT1: alphaOnly (SSR/water composite), replaced each frame.
		RasterProgram::Target rt1{};
		rt1.format = rhi::Format::R16G16B16A16_Float;
		rt1.blend.enable = false;
		rt1.blend.writeMask = rhi::ColorWriteEnable::All;

		desc.targets = { rt0, rt1 };

		if (a_key.writeDepth) {
			RasterProgram::Target rt2{};
			rt2.format = rhi::Format::R16_Float;
			rt2.blend.enable = false;
			rt2.blend.writeMask = rhi::ColorWriteEnable::R;
			desc.targets.push_back(rt2);
			desc.depthFormat = a_key.depthFormat;
			desc.depth = { .depthEnable = true, .depthWrite = true, .depthFunc = rhi::CompareOp::Always };
		} else {
			desc.depthFormat = rhi::Format::Unknown;
			desc.depth = { .depthEnable = false, .depthWrite = false, .depthFunc = rhi::CompareOp::Always };
		}

		return RenderGraph::Programs::Load(desc);
	}
}

struct OrderIndependentTransparencyPasses::Impl
{
	RenderGraph::Programs::Fixed<ComputeProgram> preparePlain;
	RenderGraph::Programs::Fixed<ComputeProgram> prepareClearPpll;
	RenderGraph::Frame::DeclaredProgram<RasterProgram> resolveProgram;

	RenderGraph::Frame::DeclaredTexture2D alphaOnly;
	RenderGraph::Frame::DeclaredTexture2D alphaDepth;
	RenderGraph::Frame::DeclaredTexture2D waterDepthCopy;

	RenderGraph::Frame::DeclaredTexture2D accumFront;
	RenderGraph::Frame::DeclaredTexture2D accumAll;
	RenderGraph::Frame::DeclaredTexture2D revealage;

	RenderGraph::Frame::DeclaredBuffer headerBuffer;
	RenderGraph::Frame::DeclaredBuffer nodesBuffer;
};

namespace
{
	struct PrepareBindings
	{
		org::DeclaredViewToken nativeDepth;
		org::DeclaredViewToken waterDepthCopy;
		org::DeclaredViewToken header;
		org::DeclaredViewToken nodes;
		bool clearPpll = false;
	};

	struct PrepareData
	{
		std::shared_ptr<const ComputeProgram> program;
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		bool clearPpll = false;
	};

	class PreparePass final : public org::TypedRenderGraphPass<PreparePass, PrepareData, PrepareBindings>
	{
	public:
		PreparePass(const OrderIndependentTransparencyPasses::Impl* a_impl, FrameAnchors::Texture a_mainDepth, OitMode a_mode) :
			impl(a_impl), mainDepth(std::move(a_mainDepth)), mode(a_mode) {}

		PrepareBindings Declare(org::PassBuilder& a_builder)
		{
			a_builder.PreferQueue(org::QueueKind::Graphics);
			PrepareBindings bindings{};
			bindings.nativeDepth = a_builder.ShaderResource(mainDepth).View();
			bindings.waterDepthCopy = a_builder.UnorderedAccess(org::ResourceResolverAndRange(*impl->waterDepthCopy->Versioned())).View();
			bindings.clearPpll = UsesPpll(mode);
			if (bindings.clearPpll) {
				bindings.header = a_builder.UnorderedAccess(org::ResourceResolverAndRange(*impl->headerBuffer->BufferVersions())).View();
				bindings.nodes = a_builder.UnorderedAccess(org::ResourceResolverAndRange(*impl->nodesBuffer->BufferVersions())).View();
			}
			return bindings;
		}

		void Revision(std::vector<std::uint64_t>& a_out) const
		{
			a_out.push_back(static_cast<std::uint64_t>(mode));
		}

		PrepareData Prepare(const PrepareBindings&, const org::PassPrepareContext&) const
		{
			const auto extent = RenderGraph::Frame::Revision::Adopted().Extent(impl->waterDepthCopy);
			const bool clearPpll = UsesPpll(mode);
			return PrepareData{
				.program = (clearPpll ? impl->prepareClearPpll : impl->preparePlain).Get(),
				.width = extent[0],
				.height = extent[1],
				.clearPpll = clearPpll,
			};
		}

		static void Record(const PrepareBindings& a_bindings, const PrepareData& a_frame, org::PassRecordContext& a_recording)
		{
			if (!a_frame.program || !a_frame.width || !a_frame.height)
				return;

			const std::uint32_t groupsX = (a_frame.width + 7u) / 8u;
			const std::uint32_t groupsY = (a_frame.height + 7u) / 8u;
			if (a_bindings.clearPpll) {
				const PreparePushClear push{
					.nativeDepth = a_recording.Index(a_bindings.nativeDepth),
					.waterDepthCopy = a_recording.Index(a_bindings.waterDepthCopy),
					.oitHeader = a_recording.Index(a_bindings.header),
					.oitNodes = a_recording.Index(a_bindings.nodes),
					.width = a_frame.width,
					.height = a_frame.height,
					.clearPpll = 1u,
					.pad = 0u,
				};
				a_frame.program->Dispatch(a_recording, ShaderBindings::Data(push), groupsX, groupsY, 1u);
			} else {
				const PreparePushPlain push{
					.nativeDepth = a_recording.Index(a_bindings.nativeDepth),
					.waterDepthCopy = a_recording.Index(a_bindings.waterDepthCopy),
					.handlePad0 = 0u,
					.handlePad1 = 0u,
					.width = a_frame.width,
					.height = a_frame.height,
					.clearPpll = 0u,
					.pad = 0u,
				};
				a_frame.program->Dispatch(a_recording, ShaderBindings::Data(push), groupsX, groupsY, 1u);
			}
		}

	private:
		const OrderIndependentTransparencyPasses::Impl* impl;
		FrameAnchors::Texture mainDepth;
		OitMode mode;
	};

	struct ResolveBindings
	{
		org::DeclaredViewToken waterDepthCopy;
		org::DeclaredViewToken header;
		org::DeclaredViewToken nodes;
		org::DeclaredViewToken accumFront;
		org::DeclaredViewToken accumAll;
		org::DeclaredViewToken revealage;
		org::DeclaredViewToken mainColour;
		org::DeclaredViewToken alphaOnly;
		org::DeclaredViewToken alphaDepth;
		org::DeclaredViewToken mainDepth;
		bool writeDepth = false;
		OitMode mode = OitMode::Off;
	};

	struct ResolveData
	{
		std::shared_ptr<const RasterProgram> program;
		std::uint32_t width = 0;
		std::uint32_t height = 0;
	};

	class ResolvePass final : public org::TypedRenderGraphPass<ResolvePass, ResolveData, ResolveBindings>
	{
	public:
		ResolvePass(const OrderIndependentTransparencyPasses::Impl* a_impl, FrameAnchors::Texture a_mainColour,
			FrameAnchors::Texture a_mainDepth, OitMode a_mode, bool a_writeDepth) :
			impl(a_impl), mainColour(std::move(a_mainColour)), mainDepth(std::move(a_mainDepth)), mode(a_mode), writeDepth(a_writeDepth) {}

		ResolveBindings Declare(org::PassBuilder& a_builder)
		{
			a_builder.PreferQueue(org::QueueKind::Graphics);
			ResolveBindings bindings{};
			bindings.mode = mode;
			bindings.writeDepth = writeDepth;
			bindings.waterDepthCopy = a_builder.ShaderResource(org::ResourceResolverAndRange(*impl->waterDepthCopy->Versioned())).View();
			if (mode == OitMode::Blended) {
				bindings.accumFront = a_builder.ShaderResource(org::ResourceResolverAndRange(*impl->accumFront->Versioned())).View();
				bindings.accumAll = a_builder.ShaderResource(org::ResourceResolverAndRange(*impl->accumAll->Versioned())).View();
				bindings.revealage = a_builder.ShaderResource(org::ResourceResolverAndRange(*impl->revealage->Versioned())).View();
			} else {
				bindings.header = a_builder.ShaderResource(org::ResourceResolverAndRange(*impl->headerBuffer->BufferVersions())).View();
				bindings.nodes = a_builder.ShaderResource(org::ResourceResolverAndRange(*impl->nodesBuffer->BufferVersions())).View();
			}
			bindings.mainColour = a_builder.RenderTarget(mainColour).View();
			bindings.alphaOnly = a_builder.RenderTarget(org::ResourceResolverAndRange(*impl->alphaOnly->Versioned())).View();
			if (writeDepth) {
				bindings.alphaDepth = a_builder.RenderTarget(org::ResourceResolverAndRange(*impl->alphaDepth->Versioned())).View();
				bindings.mainDepth = a_builder.DepthReadWrite(mainDepth).View();
			}
			return bindings;
		}

		void Revision(std::vector<std::uint64_t>& a_out) const
		{
			a_out.push_back(static_cast<std::uint64_t>(mode));
			a_out.push_back(writeDepth ? 1ull : 0ull);
		}

		ResolveData Prepare(const ResolveBindings&, const org::PassPrepareContext&) const
		{
			const auto& adopted = RenderGraph::Frame::Revision::Adopted();
			const auto extent = adopted.Extent(impl->waterDepthCopy);
			auto program = adopted.Program(impl->resolveProgram);
			return ResolveData{ .program = std::move(program), .width = extent[0], .height = extent[1] };
		}

		static void Record(const ResolveBindings& a_bindings, const ResolveData& a_frame, org::PassRecordContext& a_recording)
		{
			if (!a_frame.program || !a_frame.width || !a_frame.height)
				return;

			std::array<RasterProgram::Colour, 3> colours{};
			std::uint32_t colourCount = 2;
			colours[0] = { .view = &a_bindings.mainColour, .load = rhi::LoadOp::Load };
			colours[1] = { .view = &a_bindings.alphaOnly, .load = rhi::LoadOp::Clear, .clear = { 0.0f, 0.0f, 0.0f, 0.0f } };
			if (a_bindings.writeDepth) {
				colours[2] = { .view = &a_bindings.alphaDepth, .load = rhi::LoadOp::Clear, .clear = { 0.0f, 0.0f, 0.0f, 0.0f } };
				colourCount = 3;
			}

			RasterProgram::Depth depth{};
			const RasterProgram::Depth* depthPtr = nullptr;
			if (a_bindings.writeDepth) {
				depth = { .view = &a_bindings.mainDepth, .readOnly = false, .load = rhi::LoadOp::Load };
				depthPtr = &depth;
			}

			const RasterProgram::Viewport viewport{ .width = a_frame.width, .height = a_frame.height };
			if (a_bindings.mode == OitMode::Blended) {
				const ResolvePushWboit push{
					.texWaterDepth = a_recording.Index(a_bindings.waterDepthCopy),
					.texFrontAccum = a_recording.Index(a_bindings.accumFront),
					.texAllAccum = a_recording.Index(a_bindings.accumAll),
					.texRevealage = a_recording.Index(a_bindings.revealage),
					.renderWidth = a_frame.width,
					.pad0 = 0u,
					.pad1 = 0u,
					.pad2 = 0u,
				};
				a_frame.program->Draw(a_recording, {
					.colours = std::span(colours.data(), colourCount),
					.depth = depthPtr,
					.viewport = viewport,
					.constants = ShaderBindings::Data(push),
					.debugName = "OIT Resolve WBOIT",
				});
			} else {
				const ResolvePushPpll push{
					.texWaterDepth = a_recording.Index(a_bindings.waterDepthCopy),
					.oitHeader = a_recording.Index(a_bindings.header),
					.oitNodes = a_recording.Index(a_bindings.nodes),
					.handlePad = 0u,
					.renderWidth = a_frame.width,
					.pad0 = 0u,
					.pad1 = 0u,
					.pad2 = 0u,
				};
				a_frame.program->Draw(a_recording, {
					.colours = std::span(colours.data(), colourCount),
					.depth = depthPtr,
					.viewport = viewport,
					.constants = ShaderBindings::Data(push),
					.debugName = "OIT Resolve PPLL",
				});
			}
		}

	private:
		const OrderIndependentTransparencyPasses::Impl* impl;
		FrameAnchors::Texture mainColour;
		FrameAnchors::Texture mainDepth;
		OitMode mode;
		bool writeDepth;
	};
}

OrderIndependentTransparencyPasses::OrderIndependentTransparencyPasses() = default;
OrderIndependentTransparencyPasses::~OrderIndependentTransparencyPasses() = default;

void OrderIndependentTransparencyPasses::Setup()
{
	if (!BeginSetup())
		return;

	using namespace RenderGraph::Frame;
	auto& settings = globals::features::orderIndependentTransparency.settings;
	auto made = std::make_unique<Impl>();

	made->preparePlain = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "OIT/OITPrepareCS.hlsl", .constantWords = 8u });
	made->prepareClearPpll = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "OIT/OITPrepareCS.hlsl",
			.constantWords = 8u,
			.defines = { { L"CLEAR_PPLL", L"1" } } });

	const auto oitOn = ExistsWhen(DependsOn(settings.Method), [](const Inputs& a_in) {
		return ModeFromSetting(a_in.Get(globals::features::orderIndependentTransparency.settings.Method)) != OitMode::Off;
	});
	const auto wboitOn = ExistsWhen(DependsOn(settings.Method), [](const Inputs& a_in) {
		return ModeFromSetting(a_in.Get(globals::features::orderIndependentTransparency.settings.Method)) == OitMode::Blended;
	});
	const auto depthOn = ExistsWhen(DependsOn(settings.Method, settings.WriteDepth), [](const Inputs& a_in) {
		const auto& s = globals::features::orderIndependentTransparency.settings;
		return ModeFromSetting(a_in.Get(s.Method)) != OitMode::Off && a_in.Get(s.WriteDepth);
	});

	const GraphResources::Options historyOpts{ .lifetime = GraphResources::Lifetime::History, .birth = Birth::Value({ 0.0f, 0.0f, 0.0f, 0.0f }) };
	const GraphResources::Options persistentOpts{ .lifetime = GraphResources::Lifetime::Persistent };
	const GraphResources::Options transientOpts{ .lifetime = GraphResources::Lifetime::Transient };

	made->alphaOnly = DeclareTexture2D(std::string(kAlphaOnlyId),
		RenderSized(CD3D11_TEXTURE2D_DESC(DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1, 1, 1, kTextureViews)),
		historyOpts, oitOn);
	made->alphaDepth = DeclareTexture2D(std::string(kAlphaDepthId),
		RenderSized(CD3D11_TEXTURE2D_DESC(DXGI_FORMAT_R16_FLOAT, 1, 1, 1, 1, kTextureViews)),
		historyOpts, depthOn);
	made->waterDepthCopy = DeclareTexture2D(std::string(kWaterDepthCopyId),
		RenderSized(CD3D11_TEXTURE2D_DESC(DXGI_FORMAT_R32_FLOAT, 1, 1, 1, 1, kTextureViews)),
		persistentOpts, oitOn);

	PublishedResources::Publish(*made->alphaOnly);
	PublishedResources::Publish(*made->alphaDepth);
	PublishedResources::Publish(*made->waterDepthCopy);

	made->accumFront = DeclareTexture2D("OIT::WBOITFrontAccum",
		RenderSized(CD3D11_TEXTURE2D_DESC(DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1, 1, 1, kTextureViews)),
		transientOpts, wboitOn);
	made->accumAll = DeclareTexture2D("OIT::WBOITAllAccum",
		RenderSized(CD3D11_TEXTURE2D_DESC(DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1, 1, 1, kTextureViews)),
		transientOpts, wboitOn);
	made->revealage = DeclareTexture2D("OIT::WBOITRevealage",
		RenderSized(CD3D11_TEXTURE2D_DESC(DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1, 1, 1, kTextureViews)),
		transientOpts, wboitOn);

	made->headerBuffer = DeclareBuffer("OIT::HeaderBuffer",
		DependsOn(Vars::RenderSize(), settings.Method),
		[](const Inputs& a_in) {
			const auto& s = globals::features::orderIndependentTransparency.settings;
			if (!UsesPpll(ModeFromSetting(a_in.Get(s.Method))))
				return RawBufferDesc(1u, kHeaderStride);
			const auto size = a_in.Get(Vars::RenderSize());
			const std::uint64_t count = std::max<std::uint64_t>(1ull, std::uint64_t(size.width) * std::uint64_t(size.height));
			return RawBufferDesc(static_cast<std::uint32_t>(std::min<std::uint64_t>(count, kMaxListNodeElements)), kHeaderStride);
		},
		persistentOpts);

	made->nodesBuffer = DeclareBuffer("OIT::NodesBuffer",
		DependsOn(Vars::RenderSize(), settings.Method, settings.BufferSize),
		[](const Inputs& a_in) {
			const auto& s = globals::features::orderIndependentTransparency.settings;
			if (!UsesPpll(ModeFromSetting(a_in.Get(s.Method))))
				return RawBufferDesc(4u, kNodeStride);
			const auto size = a_in.Get(Vars::RenderSize());
			return RawBufferDesc(ClampedNodes(size.width, size.height, a_in.Get(s.BufferSize)), kNodeStride);
		},
		persistentOpts);

	const rhi::Format sessionMainFormat = MainFormat();
	const rhi::Format sessionDepthFormat = MainDepthFormat();

	made->resolveProgram = DeclareProgram(
		"OIT::Resolve",
		DependsOn(settings.Method, settings.MaxLayers, settings.WriteDepth),
		[sessionMainFormat, sessionDepthFormat](const Inputs& a_in) {
			const auto& s = globals::features::orderIndependentTransparency.settings;
			OitMode mode = ModeFromSetting(a_in.Get(s.Method));
			if (mode == OitMode::Off)
				mode = OitMode::At;
			return ResolveKey{
				.mode = mode,
				.maxLayers = std::clamp(a_in.Get(s.MaxLayers), 4u, 32u),
				.writeDepth = a_in.Get(s.WriteDepth),
				.mainFormat = sessionMainFormat,
				.depthFormat = sessionDepthFormat,
			};
		},
		&BuildResolveProgram);

	impl = std::move(made);
	logger::info("[ORG] Order Independent Transparency: graph resources and programs registered");
}

OrderIndependentTransparencyPasses::BufferInfo OrderIndependentTransparencyPasses::CurrentBufferInfo() const
{
	BufferInfo info{};
	if (!impl)
		return info;

	const auto& adopted = RenderGraph::Frame::Revision::Adopted();
	const auto depthExtent = adopted.Extent(impl->waterDepthCopy);
	info.renderWidth = depthExtent[0];
	info.renderHeight = depthExtent[1];

	const auto headerExtent = adopted.Extent(impl->headerBuffer);
	const auto nodesExtent = adopted.Extent(impl->nodesBuffer);
	info.maxListNodes = nodesExtent[0];
	info.headerBytes = std::uint64_t(headerExtent[0]) * kHeaderStride;
	info.nodesBytes = std::uint64_t(nodesExtent[0]) * kNodeStride;

	if (const auto h = impl->headerBuffer->BufferVersions() ? impl->headerBuffer->BufferVersions()->Current() : nullptr; h && h->buffer)
		info.headerRefSlot = RenderGraph::DeclaredRefOf(*h->buffer).viewSlot;
	if (const auto n = impl->nodesBuffer->BufferVersions() ? impl->nodesBuffer->BufferVersions()->Current() : nullptr; n && n->buffer)
		info.nodesRefSlot = RenderGraph::DeclaredRefOf(*n->buffer).viewSlot;

	return info;
}

OitMode OrderIndependentTransparencyPasses::ActiveMode() const
{
	if (!globals::features::orderIndependentTransparency.loaded || !impl)
		return OitMode::Off;
	return ModeFromSetting(RenderGraph::Frame::Revision::Adopted().Get(globals::features::orderIndependentTransparency.settings.Method));
}

bool OrderIndependentTransparencyPasses::ActiveWriteDepth() const
{
	if (!globals::features::orderIndependentTransparency.loaded || !impl)
		return false;
	const auto& adopted = RenderGraph::Frame::Revision::Adopted();
	const auto& s = globals::features::orderIndependentTransparency.settings;
	return ModeFromSetting(adopted.Get(s.Method)) != OitMode::Off && adopted.Get(s.WriteDepth);
}

void OrderIndependentTransparencyPasses::DeclareForwardOitResources(org::PassBuilder& a_builder, OitMode a_mode,
	SceneRenderer::Api::OitForwardTokens& a_out) const
{
	if (!impl || a_mode == OitMode::Off)
		return;
	a_builder.ShaderResource(org::ResourceResolverAndRange(*impl->waterDepthCopy->Versioned()));
	a_out.hasWaterDepthCopy = true;
	if (const auto preWaterDepth = FrameAnchors::EngineTexture(FrameAnchors::Depth(RE::RENDER_TARGETS_DEPTHSTENCIL::kPOST_ZPREPASS_COPY)))
		a_out.preWaterDepth = a_builder.DepthRead(preWaterDepth).View();
	if (a_mode == OitMode::Blended) {
		a_out.colours[0] = a_builder.RenderTarget(org::ResourceResolverAndRange(*impl->accumFront->Versioned())).View();
		a_out.colours[1] = a_builder.RenderTarget(org::ResourceResolverAndRange(*impl->accumAll->Versioned())).View();
		a_out.colours[2] = a_builder.RenderTarget(org::ResourceResolverAndRange(*impl->revealage->Versioned())).View();
	} else {
		a_builder.UnorderedAccess(org::ResourceResolverAndRange(*impl->headerBuffer->BufferVersions()));
		a_builder.UnorderedAccess(org::ResourceResolverAndRange(*impl->nodesBuffer->BufferVersions()));
	}
}

std::shared_ptr<org::RenderPass> OrderIndependentTransparencyPasses::MakePreparePass(FrameAnchors::Texture a_mainDepth, OitMode a_mode) const
{
	if (!impl || a_mode == OitMode::Off || !a_mainDepth)
		return nullptr;
	return std::make_shared<PreparePass>(impl.get(), std::move(a_mainDepth), a_mode);
}

std::shared_ptr<org::RenderPass> OrderIndependentTransparencyPasses::MakeResolvePass(FrameAnchors::Texture a_mainColour,
	FrameAnchors::Texture a_mainDepth, OitMode a_mode, bool a_writeDepth) const
{
	if (!impl || a_mode == OitMode::Off || !a_mainColour || (a_writeDepth && !a_mainDepth))
		return nullptr;
	return std::make_shared<ResolvePass>(impl.get(), std::move(a_mainColour), std::move(a_mainDepth), a_mode, a_writeDepth);
}
