#include "ClothSimulationPasses.h"

#include "RenderGraph/ComputeProgram.h"
#include "RenderGraph/Frame/Declare.h"
#include "RenderGraph/FrameAnchors.h"
#include "RenderGraph/GraphResources.h"
#include "RenderGraph/ProgramService.h"
#include "RenderGraph/PublishedResources.h"
#include "RenderGraph/ShaderBindings.h"

#include <Render/LatchBlock.h>
#include <Render/PassBuilders.h>
#include <Render/RunReadback.h>
#include <RenderPasses/Base/TypedRenderGraphPass.h>
#include <Resources/Buffers/Buffer.h>
#include <Resources/Buffers/VersionedBuffer.h>
#include <rhi.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <utility>

namespace
{
	constexpr std::uint32_t kInitialBoneFloat4s = 1536u;       // 512 bones * 3 float4 rows
	constexpr std::uint32_t kInitialScratchParticles = 2048u;  // 2K particles
	constexpr std::uint32_t kSimFrameStride = (static_cast<std::uint32_t>(sizeof(ClothSim::SimFrameCB)) + 255u) & ~255u;
	constexpr std::uint32_t kLatchBytes = ClothSimulationPasses::kMaxSimulatedCloths * kSimFrameStride;
	constexpr std::uint32_t kDebugReadbackRegions = 4u;
	constexpr std::uint32_t kDebugMaxParticles = 1024u;
	constexpr std::uint32_t kDebugReadbackBytes = kDebugMaxParticles * static_cast<std::uint32_t>(sizeof(ClothSim::SimParticleStateGPU));

	struct FusedPushBlock
	{
		ShaderBindings::Handle clothFrame;
		ShaderBindings::Handle simRestParticles;
		ShaderBindings::Handle curBones;
		ShaderBindings::Handle stretchConstraints;
		ShaderBindings::Handle bendConstraints;
		ShaderBindings::Handle stretchBatches;
		ShaderBindings::Handle bendBatches;
		ShaderBindings::Handle layerConstraints;
		ShaderBindings::Handle simTriangles;
		ShaderBindings::Handle selfColData;
		ShaderBindings::Handle particles;
	};
	static_assert(sizeof(FusedPushBlock) == 44);

	struct SelfColTriPushBlock
	{
		ShaderBindings::Handle clothFrame;
		ShaderBindings::Handle particlesIn;
		ShaderBindings::Handle simRestParticles;
		ShaderBindings::Handle simTriangles;
		ShaderBindings::Handle selfColData;
		ShaderBindings::Handle scratchOut;
	};
	static_assert(sizeof(SelfColTriPushBlock) == 24);

	struct SelfColApplyPushBlock
	{
		ShaderBindings::Handle clothFrame;
		ShaderBindings::Handle scratchIn;
		ShaderBindings::Handle particles;
	};
	static_assert(sizeof(SelfColApplyPushBlock) == 12);

	struct ProxyNormalsPushBlock
	{
		ShaderBindings::Handle clothFrame;
		ShaderBindings::Handle simRestParticles;
		ShaderBindings::Handle particles;
		ShaderBindings::Handle clothTriangles;
		ShaderBindings::Handle proxyAdjTris;
		ShaderBindings::Handle proxyFrames;
	};
	static_assert(sizeof(ProxyNormalsPushBlock) == 24);

	struct FinalizePushBlock
	{
		ShaderBindings::Handle clothFrame;
		ShaderBindings::Handle renderRestVertices;
		ShaderBindings::Handle particles;
		ShaderBindings::Handle clothTriangles;
		ShaderBindings::Handle renderAdjTris;
		ShaderBindings::Handle curBones;
		ShaderBindings::Handle activeRenderIndices;
		ShaderBindings::Handle simRestParticles;
		ShaderBindings::Handle proxyFrames;
		ShaderBindings::Handle outVertices;
	};
	static_assert(sizeof(FinalizePushBlock) == 40);

	std::shared_ptr<org::Buffer> MakeStructured(std::uint32_t a_count, std::uint32_t a_stride, bool a_uav, rhi::HeapType a_heap, const char* a_name)
	{
		const std::uint32_t safeCount = std::max(a_count, 1u);
		auto buf = org::Buffer::CreateUnmaterializedStructuredBuffer(rhi::ContentLifetime::Persistent, safeCount, a_stride, a_uav, false, false, a_heap);
		if (!buf)
			return nullptr;
		buf->SetName(a_name);
		buf->Materialize();
		return buf;
	}

	std::uint32_t SrvIndexOrDummy(const std::shared_ptr<org::Buffer>& a_buf, std::uint32_t a_dummy)
	{
		return (a_buf && a_buf->IsMaterialized()) ? a_buf->GetSRVInfo(0).slot.index : a_dummy;
	}

	std::uint32_t UavIndexOf(const std::shared_ptr<org::Buffer>& a_buf)
	{
		return (a_buf && a_buf->IsMaterialized()) ? a_buf->GetUAVShaderVisibleInfo(0).slot.index : 0u;
	}

	struct FreeRange
	{
		std::uint32_t offset = 0;
		std::uint32_t count = 0;
	};

	D3D11_BUFFER_DESC OutputArenaDesc()
	{
		D3D11_BUFFER_DESC desc{};
		desc.ByteWidth = ClothSimulationPasses::kArenaMaxVertices * static_cast<UINT>(sizeof(ClothSim::OutputVertexGPU));
		desc.Usage = D3D11_USAGE_DEFAULT;
		desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
		desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
		desc.StructureByteStride = static_cast<UINT>(sizeof(ClothSim::OutputVertexGPU));
		return desc;
	}
}

struct ClothSimulationPasses::Impl
{
	RenderGraph::Programs::Fixed<ComputeProgram> simulateFused;
	RenderGraph::Programs::Fixed<ComputeProgram> selfCollideTri;
	RenderGraph::Programs::Fixed<ComputeProgram> selfCollideApply;
	RenderGraph::Programs::Fixed<ComputeProgram> proxyNormals;
	RenderGraph::Programs::Fixed<ComputeProgram> finalize;

	RenderGraph::Frame::DeclaredBuffer outputVertices;
	std::shared_ptr<org::LatchBlock> frameLatch;
	std::shared_ptr<org::Buffer> dummyBuffer;
	std::shared_ptr<org::RunReadback> debugReadback;

	mutable std::mutex bonesMutex;
	mutable std::shared_ptr<org::Buffer> curBonesBuffer;
	mutable std::uint32_t boneFloat4Capacity = 0;

	mutable std::mutex scratchMutex;
	mutable std::shared_ptr<org::Buffer> selfColScratchBuffer;
	mutable std::uint32_t scratchParticleCapacity = 0;

	mutable std::mutex packetMutex;
	std::shared_ptr<const ClothSim::FramePacket> pendingPacket;

	mutable std::mutex arenaMutex;
	std::vector<FreeRange> freeList{ { 0u, ClothSimulationPasses::kArenaMaxVertices } };

	void EnsureBoneCapacity(std::uint32_t a_requiredFloat4s) const
	{
		std::scoped_lock lock(bonesMutex);
		if (curBonesBuffer && a_requiredFloat4s <= boneFloat4Capacity)
			return;
		boneFloat4Capacity = std::max({ a_requiredFloat4s, boneFloat4Capacity * 2u, kInitialBoneFloat4s });
		curBonesBuffer = MakeStructured(boneFloat4Capacity, sizeof(float4), false, rhi::HeapType::HostVisibleCoherent, "ClothSimulation::CurBones");
	}

	void EnsureScratchCapacity(std::uint32_t a_requiredParticles) const
	{
		std::scoped_lock lock(scratchMutex);
		if (selfColScratchBuffer && a_requiredParticles <= scratchParticleCapacity)
			return;
		scratchParticleCapacity = std::max({ a_requiredParticles, scratchParticleCapacity * 2u, kInitialScratchParticles });
		selfColScratchBuffer = MakeStructured(scratchParticleCapacity, sizeof(ClothSim::SelfColScratchGPU), true, rhi::HeapType::DeviceLocal, "ClothSimulation::SelfColScratch");
	}

	std::shared_ptr<const ClothSim::FramePacket> TakePacket() const
	{
		std::scoped_lock lock(packetMutex);
		return pendingPacket;
	}
};

namespace
{
	struct SimulateBindings
	{
		org::DeclaredViewToken outputVertices;
	};

	struct SimulateFrame
	{
		std::shared_ptr<const ClothSim::FramePacket> packet;
		std::shared_ptr<org::LatchBlock> latchRef;
		std::shared_ptr<org::RunReadback> debugReadback;
		std::shared_ptr<org::Buffer> curBones;
		std::shared_ptr<org::Buffer> selfColScratch;
		std::shared_ptr<org::Buffer> dummy;
		std::shared_ptr<const ComputeProgram> simulateFused;
		std::shared_ptr<const ComputeProgram> selfCollideTri;
		std::shared_ptr<const ComputeProgram> selfCollideApply;
		std::shared_ptr<const ComputeProgram> proxyNormals;
		std::shared_ptr<const ComputeProgram> finalize;
		std::uint32_t latchHandleOffsetCount = 0;

		bool operator==(const SimulateFrame& a_other) const
		{
			return packet == a_other.packet &&
			       latchRef == a_other.latchRef &&
			       debugReadback == a_other.debugReadback &&
			       curBones == a_other.curBones &&
			       selfColScratch == a_other.selfColScratch &&
			       simulateFused == a_other.simulateFused &&
			       finalize == a_other.finalize;
		}
	};

	class ClothSimulatePass final : public org::TypedRenderGraphPass<ClothSimulatePass, SimulateFrame, SimulateBindings>
	{
	public:
		explicit ClothSimulatePass(const ClothSimulationPasses::Impl* a_impl) :
			impl(a_impl) {}

		SimulateBindings Declare(org::PassBuilder& a_builder)
		{
			a_builder.PreferQueue(org::QueueKind::Compute);
			a_builder.KeepOrder();
			SimulateBindings bindings{};
			bindings.outputVertices = a_builder.UnorderedAccess(org::ResourceResolverAndRange(*impl->outputVertices->BufferVersions())).View();
			return bindings;
		}

		void Revision(std::vector<std::uint64_t>& a_out) const
		{
			FrameAnchors::RevisionOf(a_out, impl->simulateFused.Get().get());
			FrameAnchors::RevisionOf(a_out, impl->selfCollideTri.Get().get());
			FrameAnchors::RevisionOf(a_out, impl->selfCollideApply.Get().get());
			FrameAnchors::RevisionOf(a_out, impl->proxyNormals.Get().get());
			FrameAnchors::RevisionOf(a_out, impl->finalize.Get().get());
			if (const auto pkt = impl->TakePacket()) {
				a_out.push_back(pkt->instanceSetGen);
				a_out.push_back(static_cast<std::uint64_t>(pkt->items.size()));
			} else {
				a_out.push_back(0ull);
				a_out.push_back(0ull);
			}
		}

		SimulateFrame Prepare(const SimulateBindings&, const org::PassPrepareContext&) const
		{
			SimulateFrame frame{};
			frame.packet = impl->TakePacket();
			frame.latchRef = impl->frameLatch;
			frame.debugReadback = impl->debugReadback;
			frame.dummy = impl->dummyBuffer;
			frame.simulateFused = impl->simulateFused.Get();
			frame.selfCollideTri = impl->selfCollideTri.Get();
			frame.selfCollideApply = impl->selfCollideApply.Get();
			frame.proxyNormals = impl->proxyNormals.Get();
			frame.finalize = impl->finalize.Get();

			if (!frame.packet || frame.packet->items.empty())
				return frame;

			{
				std::scoped_lock lock(impl->bonesMutex);
				frame.curBones = impl->curBonesBuffer;
			}
			{
				std::scoped_lock lock(impl->scratchMutex);
				frame.selfColScratch = impl->selfColScratchBuffer;
			}
			frame.latchHandleOffsetCount = std::min<std::uint32_t>(
				static_cast<std::uint32_t>(frame.packet->items.size()),
				ClothSimulationPasses::kMaxSimulatedCloths);
			return frame;
		}

		static void Record(const SimulateBindings& a_bindings, const SimulateFrame& a_frame, org::PassRecordContext& a_recording)
		{
			if (!a_frame.packet || a_frame.packet->items.empty() || !a_frame.simulateFused || !a_frame.finalize || !a_frame.dummy)
				return;
			if (!a_frame.latchHandleOffsetCount)
				return;

			const auto& pkt = *a_frame.packet;
			const org::RunRef run = a_recording.Run();
			const std::uint32_t dummySrv = a_frame.dummy->GetSRVInfo(0).slot.index;
			const std::uint32_t bonesSrv = SrvIndexOrDummy(a_frame.curBones, dummySrv);
			const std::uint32_t outUav = a_recording.Index(a_bindings.outputVertices);

			a_recording.Retain(a_frame.packet);
			a_recording.Retain(a_frame.dummy);
			if (a_frame.curBones)
				a_recording.Retain(a_frame.curBones);
			if (a_frame.selfColScratch)
				a_recording.Retain(a_frame.selfColScratch);

			const std::uint32_t count = a_frame.latchHandleOffsetCount;
			bool anySim = false;
			bool anySelfColTri = false;
			bool anyProxy = false;

			// 1. Fused LDS XPBD Solver (1 dispatch per cloth)
			for (std::uint32_t i = 0; i < count; ++i) {
				const auto& item = pkt.items[i];
				if (item.pausedFrozen || !item.topology || !item.particleStateBuffer)
					continue;
				const auto& topo = *item.topology;
				if (!topo.simRestBuffer || !topo.stretchConstraintBuffer || !topo.bendConstraintBuffer || !topo.stretchBatchBuffer || !topo.bendBatchBuffer)
					continue;

				const FusedPushBlock push{
					.clothFrame = ShaderBindings::ConstantsOf(*a_frame.latchRef, run, i * kSimFrameStride),
					.simRestParticles = SrvIndexOrDummy(topo.simRestBuffer, dummySrv),
					.curBones = bonesSrv,
					.stretchConstraints = SrvIndexOrDummy(topo.stretchConstraintBuffer, dummySrv),
					.bendConstraints = SrvIndexOrDummy(topo.bendConstraintBuffer, dummySrv),
					.stretchBatches = SrvIndexOrDummy(topo.stretchBatchBuffer, dummySrv),
					.bendBatches = SrvIndexOrDummy(topo.bendBatchBuffer, dummySrv),
					.layerConstraints = SrvIndexOrDummy(topo.signedLayerConstraintBuffer, dummySrv),
					.simTriangles = SrvIndexOrDummy(topo.clothTriangleBuffer, dummySrv),
					.selfColData = SrvIndexOrDummy(topo.selfColDataBuffer, dummySrv),
					.particles = UavIndexOf(item.particleStateBuffer),
				};
				a_frame.simulateFused->Dispatch(a_recording, ShaderBindings::Data(push), 1u, 1u, 1u);
				anySim = true;
				if (!item.resetSim && item.selfColMode == 2u)
					anySelfColTri = true;
				if (topo.usedProxyMesh && item.proxyFrameBuffer && topo.proxyAdjTriBuffer)
					anyProxy = true;
			}

			if (!anySim)
				return;

			a_recording.UavBarrier();

			// 2. Optional multi-workgroup Point-Triangle Self-Collision (2 iterations)
			if (anySelfColTri && a_frame.selfCollideTri && a_frame.selfCollideApply && a_frame.selfColScratch) {
				const std::uint32_t scratchSrv = SrvIndexOrDummy(a_frame.selfColScratch, dummySrv);
				const std::uint32_t scratchUav = UavIndexOf(a_frame.selfColScratch);
				for (std::uint32_t iter = 0; iter < 2u; ++iter) {
					bool dispatchedTri = false;
					for (std::uint32_t i = 0; i < count; ++i) {
						const auto& item = pkt.items[i];
						if (item.pausedFrozen || item.resetSim || item.selfColMode != 2u || !item.topology || !item.particleStateBuffer)
							continue;
						const auto& topo = *item.topology;
						if (topo.clothTriangleCount == 0u || !topo.clothTriangleBuffer || !topo.selfColDataBuffer)
							continue;
						const std::uint32_t groups = (topo.activeSimCount + 63u) / 64u;
						const SelfColTriPushBlock push{
							.clothFrame = ShaderBindings::ConstantsOf(*a_frame.latchRef, run, i * kSimFrameStride),
							.particlesIn = SrvIndexOrDummy(item.particleStateBuffer, dummySrv),
							.simRestParticles = SrvIndexOrDummy(topo.simRestBuffer, dummySrv),
							.simTriangles = SrvIndexOrDummy(topo.clothTriangleBuffer, dummySrv),
							.selfColData = SrvIndexOrDummy(topo.selfColDataBuffer, dummySrv),
							.scratchOut = scratchUav,
						};
						a_frame.selfCollideTri->Dispatch(a_recording, ShaderBindings::Data(push), groups, 1u, 1u);
						dispatchedTri = true;
					}
					if (!dispatchedTri)
						break;
					a_recording.UavBarrier();

					for (std::uint32_t i = 0; i < count; ++i) {
						const auto& item = pkt.items[i];
						if (item.pausedFrozen || item.resetSim || item.selfColMode != 2u || !item.topology || !item.particleStateBuffer)
							continue;
						const auto& topo = *item.topology;
						if (topo.clothTriangleCount == 0u || !topo.clothTriangleBuffer || !topo.selfColDataBuffer)
							continue;
						const std::uint32_t groups = (topo.activeSimCount + 63u) / 64u;
						const SelfColApplyPushBlock push{
							.clothFrame = ShaderBindings::ConstantsOf(*a_frame.latchRef, run, i * kSimFrameStride),
							.scratchIn = scratchSrv,
							.particles = UavIndexOf(item.particleStateBuffer),
						};
						a_frame.selfCollideApply->Dispatch(a_recording, ShaderBindings::Data(push), groups, 1u, 1u);
					}
					a_recording.UavBarrier();
				}
			}

			// 3. Optional smooth per-proxy-vertex normals & deformation quaternions
			if (anyProxy && a_frame.proxyNormals) {
				for (std::uint32_t i = 0; i < count; ++i) {
					const auto& item = pkt.items[i];
					if (item.pausedFrozen || !item.topology || !item.particleStateBuffer || !item.proxyFrameBuffer)
						continue;
					const auto& topo = *item.topology;
					if (!topo.usedProxyMesh || !topo.proxyAdjTriBuffer)
						continue;
					const std::uint32_t groups = (topo.activeSimCount + 63u) / 64u;
					const ProxyNormalsPushBlock push{
						.clothFrame = ShaderBindings::ConstantsOf(*a_frame.latchRef, run, i * kSimFrameStride),
						.simRestParticles = SrvIndexOrDummy(topo.simRestBuffer, dummySrv),
						.particles = SrvIndexOrDummy(item.particleStateBuffer, dummySrv),
						.clothTriangles = SrvIndexOrDummy(topo.clothTriangleBuffer, dummySrv),
						.proxyAdjTris = SrvIndexOrDummy(topo.proxyAdjTriBuffer, dummySrv),
						.proxyFrames = UavIndexOf(item.proxyFrameBuffer),
					};
					a_frame.proxyNormals->Dispatch(a_recording, ShaderBindings::Data(push), groups, 1u, 1u);
				}
				a_recording.UavBarrier();
			}

			// 4. FinalizeTBN into shared ClothOutputVertices arena (t66)
			for (std::uint32_t i = 0; i < count; ++i) {
				const auto& item = pkt.items[i];
				if (item.pausedFrozen || !item.topology || !item.particleStateBuffer)
					continue;
				const auto& topo = *item.topology;
				const bool compact = item.frameData.Flags[3] != 0u;
				const std::uint32_t vertCount = compact ? topo.activeRenderVertexCount : topo.renderVertexCount;
				const std::uint32_t groups = (vertCount + 63u) / 64u;
				if (groups == 0u)
					continue;
				const FinalizePushBlock push{
					.clothFrame = ShaderBindings::ConstantsOf(*a_frame.latchRef, run, i * kSimFrameStride),
					.renderRestVertices = SrvIndexOrDummy(topo.renderRestBuffer, dummySrv),
					.particles = SrvIndexOrDummy(item.particleStateBuffer, dummySrv),
					.clothTriangles = SrvIndexOrDummy(topo.clothTriangleBuffer, dummySrv),
					.renderAdjTris = SrvIndexOrDummy(topo.renderAdjTriBuffer, dummySrv),
					.curBones = bonesSrv,
					.activeRenderIndices = SrvIndexOrDummy(topo.activeRenderIndexBuffer, dummySrv),
					.simRestParticles = SrvIndexOrDummy(topo.simRestBuffer, dummySrv),
					.proxyFrames = SrvIndexOrDummy(item.proxyFrameBuffer, dummySrv),
					.outVertices = outUav,
				};
				a_frame.finalize->Dispatch(a_recording, ShaderBindings::Data(push), groups, 1u, 1u);
			}

			// 5. Optional non-blocking async debug readback (for live 3D wireframe / tether overlay)
			if (a_frame.debugReadback) {
				const std::uint32_t region = a_frame.debugReadback->RegionOf(run);
				if (region != org::RunReadback::kNoRegion) {
					for (std::uint32_t i = 0; i < count; ++i) {
						const auto& item = pkt.items[i];
						if (!item.readbackDebug || !item.particleStateBuffer || !item.topology || item.debugReadbackSlot > 0u)
							continue;
						const std::uint32_t pCount = std::min(item.topology->activeSimCount, kDebugMaxParticles);
						if (pCount == 0u)
							continue;
						a_frame.debugReadback->RecordCopy(
							a_recording.Commands(),
							region,
							0ull,
							item.particleStateBuffer->GetAPIResource().GetHandle(),
							0ull,
							std::uint64_t(pCount) * sizeof(ClothSim::SimParticleStateGPU));
					}
				}
			}
		}

		// Stashed in SimulateFrame below — kept explicit so Record stays strictly static.
		const ClothSimulationPasses::Impl* impl;
	};
}

ClothSimulationPasses::ClothSimulationPasses() = default;
ClothSimulationPasses::~ClothSimulationPasses() = default;

void ClothSimulationPasses::Setup()
{
	if (!BeginSetup())
		return;

	auto made = std::make_unique<Impl>();

	made->simulateFused = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "ClothSimulation/ClothSimulateFusedCS.hlsl", .constantWords = ShaderBindings::Words<FusedPushBlock>() });
	made->selfCollideTri = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "ClothSimulation/ClothSelfCollideTriCS.hlsl", .constantWords = ShaderBindings::Words<SelfColTriPushBlock>() });
	made->selfCollideApply = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "ClothSimulation/ClothSelfCollideApplyCS.hlsl", .constantWords = ShaderBindings::Words<SelfColApplyPushBlock>() });
	made->proxyNormals = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "ClothSimulation/ClothProxyNormalsCS.hlsl", .constantWords = ShaderBindings::Words<ProxyNormalsPushBlock>() });
	made->finalize = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "ClothSimulation/ClothFinalizeCS.hlsl", .constantWords = ShaderBindings::Words<FinalizePushBlock>() });

	const GraphResources::Options persistentOpts{ .lifetime = GraphResources::Lifetime::Persistent };
	made->outputVertices = RenderGraph::Frame::DeclareBuffer(
		std::string(kOutputVerticesId),
		RenderGraph::Frame::DependsOn(),
		[](const RenderGraph::Frame::Inputs&) { return OutputArenaDesc(); },
		persistentOpts);
	PublishedResources::Publish(*made->outputVertices);

	made->frameLatch = RenderGraph::MakeLatch("ClothSimulation::SimFrameLatch", kLatchBytes);
	made->dummyBuffer = MakeStructured(1u, sizeof(ClothSim::RenderRestVertexGPU), false, rhi::HeapType::HostVisibleCoherent, "ClothSimulation::DummySRV");
	if (made->dummyBuffer) {
		auto resource = made->dummyBuffer->GetAPIResource();
		void* mapped = nullptr;
		resource.Map(&mapped);
		if (mapped) {
			std::memset(mapped, 0, sizeof(ClothSim::RenderRestVertexGPU));
			resource.Unmap(0, sizeof(ClothSim::RenderRestVertexGPU));
		}
	}

	made->EnsureBoneCapacity(kInitialBoneFloat4s);
	made->EnsureScratchCapacity(kInitialScratchParticles);

	made->debugReadback = org::RunReadback::CreateRegions(
		"ClothSimulation::DebugParticles",
		kDebugReadbackBytes,
		kDebugReadbackRegions,
		[](std::string_view a_err) { logger::warn("[ClothSimulation] Debug readback error: {}", a_err); });

	impl = std::move(made);
	logger::info("[ClothSimulation] ORG compute passes initialized (output arena: {} vertices, {} MiB)",
		kArenaMaxVertices, (kArenaMaxVertices * sizeof(ClothSim::OutputVertexGPU)) / (1024u * 1024u));
}

std::uint32_t ClothSimulationPasses::AllocateOutputSlice(std::uint32_t a_vertexCount)
{
	if (!impl || a_vertexCount == 0u)
		return UINT32_MAX;
	std::scoped_lock lock(impl->arenaMutex);
	for (auto it = impl->freeList.begin(); it != impl->freeList.end(); ++it) {
		if (it->count >= a_vertexCount) {
			const std::uint32_t offset = it->offset;
			it->offset += a_vertexCount;
			it->count -= a_vertexCount;
			if (it->count == 0u)
				impl->freeList.erase(it);
			return offset;
		}
	}
	return UINT32_MAX;
}

void ClothSimulationPasses::FreeOutputSlice(std::uint32_t a_offset, std::uint32_t a_vertexCount)
{
	if (!impl || a_vertexCount == 0u || a_offset == UINT32_MAX)
		return;
	std::scoped_lock lock(impl->arenaMutex);
	impl->freeList.push_back({ a_offset, a_vertexCount });
	std::sort(impl->freeList.begin(), impl->freeList.end(), [](const FreeRange& a, const FreeRange& b) {
		return a.offset < b.offset;
	});
	// Coalesce adjacent free blocks
	std::size_t write = 0;
	for (std::size_t read = 0; read < impl->freeList.size(); ++read) {
		if (write > 0 && impl->freeList[write - 1].offset + impl->freeList[write - 1].count == impl->freeList[read].offset) {
			impl->freeList[write - 1].count += impl->freeList[read].count;
		} else {
			impl->freeList[write++] = impl->freeList[read];
		}
	}
	impl->freeList.resize(write);
}

std::shared_ptr<org::Buffer> ClothSimulationPasses::CreateParticleStateBuffer(std::uint32_t a_activeSimCount) const
{
	return MakeStructured(a_activeSimCount, sizeof(ClothSim::SimParticleStateGPU), true, rhi::HeapType::DeviceLocal, "ClothSimulation::ParticleState");
}

std::shared_ptr<org::Buffer> ClothSimulationPasses::CreateProxyFrameBuffer(std::uint32_t a_activeSimCount) const
{
	return MakeStructured(a_activeSimCount, sizeof(ClothSim::ProxyVertexFrameGPU), true, rhi::HeapType::DeviceLocal, "ClothSimulation::ProxyFrames");
}

void ClothSimulationPasses::SubmitFramePacket(std::shared_ptr<const ClothSim::FramePacket> a_packet)
{
	if (!impl)
		return;
	std::scoped_lock lock(impl->packetMutex);
	impl->pendingPacket = std::move(a_packet);
}

void ClothSimulationPasses::CommitShadow(const org::RunRef& a_run)
{
	if (!impl)
		return;
	const auto pkt = impl->TakePacket();
	if (!pkt || pkt->items.empty())
		return;

	if (!pkt->bones.empty()) {
		impl->EnsureBoneCapacity(static_cast<std::uint32_t>(pkt->bones.size()));
		std::scoped_lock lock(impl->bonesMutex);
		if (impl->curBonesBuffer && impl->curBonesBuffer->IsMaterialized()) {
			auto resource = impl->curBonesBuffer->GetAPIResource();
			void* mapped = nullptr;
			resource.Map(&mapped);
			if (mapped) {
				const std::uint64_t bytes = std::uint64_t(pkt->bones.size()) * sizeof(float4);
				std::memcpy(mapped, pkt->bones.data(), static_cast<std::size_t>(bytes));
				resource.Unmap(0, bytes);
			}
		}
	}

	if (pkt->requiredScratchParticles > 0u)
		impl->EnsureScratchCapacity(pkt->requiredScratchParticles);

	const std::uint32_t count = std::min<std::uint32_t>(static_cast<std::uint32_t>(pkt->items.size()), kMaxSimulatedCloths);
	if (impl->frameLatch) {
		for (std::uint32_t i = 0; i < count; ++i)
			impl->frameLatch->WriteValue(a_run, i * kSimFrameStride, pkt->items[i].frameData);
	}

	if (impl->debugReadback) {
		const std::uint32_t region = impl->debugReadback->RegionOf(a_run);
		if (region != org::RunReadback::kNoRegion) {
			for (std::uint32_t i = 0; i < count; ++i) {
				const auto& item = pkt->items[i];
				if (!item.readbackDebug || !item.debugParticlesOut || !item.topology || item.debugReadbackSlot > 0u)
					continue;
				const std::uint32_t pCount = std::min(item.topology->activeSimCount, kDebugMaxParticles);
				if (pCount == 0u)
					continue;
				impl->debugReadback->ReadRegion(region, [&](const std::byte* a_data) {
					if (!a_data)
						return;
					item.debugParticlesOut->resize(pCount);
					std::memcpy(item.debugParticlesOut->data(), a_data, pCount * sizeof(ClothSim::SimParticleStateGPU));
				});
			}
		}
	}
}

std::shared_ptr<org::RenderPass> ClothSimulationPasses::MakeSimulatePass() const
{
	if (!impl)
		return nullptr;
	return std::make_shared<ClothSimulatePass>(impl.get());
}
