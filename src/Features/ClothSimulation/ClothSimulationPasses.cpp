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
#include <Render/RunSlots.h>
#include <RenderPasses/Base/TypedRenderGraphPass.h>
#include <Resources/Buffers/Buffer.h>
#include <Resources/Buffers/VersionedBuffer.h>
#include <rhi.h>

#include <algorithm>
#include <array>
#include <atomic>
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
	constexpr std::size_t kBoneRingSize = 4u;

	struct RunPayload
	{
		std::shared_ptr<const ClothSim::FramePacket> packet;
		std::shared_ptr<org::Buffer> curBones;
		std::shared_ptr<org::Buffer> selfColScratch;
		std::uint32_t count = 0;
	};

	struct ReadbackRegionState
	{
		std::weak_ptr<ClothSim::DebugParticlesBox> target;
		std::uint32_t count = 0;
		bool pending = false;
	};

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
	org::RunSlots<RunPayload> runs;
	mutable std::atomic<bool> loggedFirstDispatch{ false };

	mutable std::mutex readbackMutex;
	mutable std::array<ReadbackRegionState, kDebugReadbackRegions> readbackRegions{};

	mutable std::mutex bonesMutex;
	mutable std::array<std::shared_ptr<org::Buffer>, kBoneRingSize> boneRing{};
	mutable std::array<std::uint32_t, kBoneRingSize> boneRingCapacity{};
	mutable std::size_t boneRingNext = 0;

	mutable std::mutex scratchMutex;
	mutable std::shared_ptr<org::Buffer> selfColScratchBuffer;
	mutable std::uint32_t scratchParticleCapacity = 0;

	mutable std::mutex packetMutex;
	std::shared_ptr<const ClothSim::FramePacket> pendingPacket;

	mutable std::mutex arenaMutex;
	std::vector<FreeRange> freeList{ { 0u, ClothSimulationPasses::kArenaMaxVertices } };

	std::shared_ptr<org::Buffer> AcquireBoneBuffer(std::uint32_t a_requiredFloat4s) const
	{
		std::scoped_lock lock(bonesMutex);
		const std::size_t slot = boneRingNext++ % kBoneRingSize;
		auto& buf = boneRing[slot];
		auto& cap = boneRingCapacity[slot];
		if (!buf || a_requiredFloat4s > cap) {
			cap = std::max({ a_requiredFloat4s, cap * 2u, kInitialBoneFloat4s });
			buf = MakeStructured(cap, sizeof(float4), false, rhi::HeapType::HostVisibleCoherent, "ClothSimulation::CurBones");
		}
		return buf;
	}

	std::shared_ptr<org::Buffer> EnsureScratchCapacity(std::uint32_t a_requiredParticles) const
	{
		std::scoped_lock lock(scratchMutex);
		if (!selfColScratchBuffer || a_requiredParticles > scratchParticleCapacity) {
			scratchParticleCapacity = std::max({ a_requiredParticles, scratchParticleCapacity * 2u, kInitialScratchParticles });
			selfColScratchBuffer = MakeStructured(scratchParticleCapacity, sizeof(ClothSim::SelfColScratchGPU), true, rhi::HeapType::DeviceLocal, "ClothSimulation::SelfColScratch");
		}
		return selfColScratchBuffer;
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
		const ClothSimulationPasses::Impl* impl = nullptr;
		std::shared_ptr<org::LatchBlock> latchRef;
		std::shared_ptr<org::RunReadback> debugReadback;
		std::shared_ptr<org::Buffer> dummy;
		std::shared_ptr<const ComputeProgram> simulateFused;
		std::shared_ptr<const ComputeProgram> selfCollideTri;
		std::shared_ptr<const ComputeProgram> selfCollideApply;
		std::shared_ptr<const ComputeProgram> proxyNormals;
		std::shared_ptr<const ComputeProgram> finalize;

		bool operator==(const SimulateFrame& a_other) const
		{
			return impl == a_other.impl &&
			       latchRef == a_other.latchRef &&
			       debugReadback == a_other.debugReadback &&
			       dummy == a_other.dummy &&
			       simulateFused == a_other.simulateFused &&
			       selfCollideTri == a_other.selfCollideTri &&
			       selfCollideApply == a_other.selfCollideApply &&
			       proxyNormals == a_other.proxyNormals &&
			       finalize == a_other.finalize;
		}
	};

	class ClothSimulatePass final : public org::TypedRenderGraphPass<ClothSimulatePass, SimulateFrame, SimulateBindings>
	{
	public:
		static constexpr bool kRecordOnWorker = true;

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
		}

		SimulateFrame Prepare(const SimulateBindings&, const org::PassPrepareContext&) const
		{
			SimulateFrame frame{};
			frame.impl = impl;
			frame.latchRef = impl->frameLatch;
			frame.debugReadback = impl->debugReadback;
			frame.dummy = impl->dummyBuffer;
			frame.simulateFused = impl->simulateFused.Get();
			frame.selfCollideTri = impl->selfCollideTri.Get();
			frame.selfCollideApply = impl->selfCollideApply.Get();
			frame.proxyNormals = impl->proxyNormals.Get();
			frame.finalize = impl->finalize.Get();
			return frame;
		}

		static bool SkipsAtExecution(const SimulateBindings&, const SimulateFrame& a_frame, const org::PassRecordContext& a_recording)
		{
			return !a_frame.impl || !a_frame.simulateFused || !a_frame.finalize || !a_frame.dummy || !a_frame.impl->runs.Holds(a_recording.Run());
		}

		static void Record(const SimulateBindings& a_bindings, const SimulateFrame& a_frame, org::PassRecordContext& a_recording)
		{
			if (!a_frame.impl || !a_frame.simulateFused || !a_frame.finalize || !a_frame.dummy)
				return;

			const org::RunRef run = a_recording.Run();
			const auto runData = a_frame.impl->runs.Find(run);
			if (!runData || !runData->packet || runData->packet->items.empty() || !runData->count)
				return;

			const auto& pkt = *runData->packet;
			const std::uint32_t dummySrv = a_frame.dummy->GetSRVInfo(0).slot.index;
			const std::uint32_t bonesSrv = SrvIndexOrDummy(runData->curBones, dummySrv);
			const std::uint32_t outUav = a_recording.Index(a_bindings.outputVertices);

			a_recording.Retain(runData);
			a_recording.Retain(a_frame.dummy);
			if (runData->curBones)
				a_recording.Retain(runData->curBones);
			if (runData->selfColScratch)
				a_recording.Retain(runData->selfColScratch);

			const std::uint32_t count = runData->count;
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
			if (anySelfColTri && a_frame.selfCollideTri && a_frame.selfCollideApply && runData->selfColScratch) {
				const std::uint32_t scratchSrv = SrvIndexOrDummy(runData->selfColScratch, dummySrv);
				const std::uint32_t scratchUav = UavIndexOf(runData->selfColScratch);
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

			// 4. FinalizeTBN into shared ClothOutputVertices arena (t16)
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

			if (!a_frame.impl->loggedFirstDispatch.exchange(true, std::memory_order_relaxed)) {
				const auto& firstItem = pkt.items[0];
				const bool compact0 = firstItem.frameData.Flags[3] != 0u;
				const std::uint32_t vc0 = firstItem.topology ? (compact0 ? firstItem.topology->activeRenderVertexCount : firstItem.topology->renderVertexCount) : 0u;
				logger::info("[ClothSimulation] First GPU simulate dispatch executed ({} cloths, {} bone rows, selfColTri={}, proxy={}, outUav={}, item0: outOff={}, verts={}, compact={})",
					count, pkt.bones.size(), anySelfColTri, anyProxy, outUav, firstItem.frameData.OutputSlice[0], vc0, compact0);
			}

			// 5. Optional non-blocking async debug readback (for live 3D wireframe / tether overlay)
			if (a_frame.debugReadback) {
				const std::uint32_t region = a_frame.debugReadback->RegionOf(run);
				if (region != org::RunReadback::kNoRegion && region < kDebugReadbackRegions) {
					for (std::uint32_t i = 0; i < count; ++i) {
						const auto& item = pkt.items[i];
						if (!item.readbackDebug || !item.debugParticlesOut || !item.particleStateBuffer || !item.topology || item.debugReadbackSlot > 0u)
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
						std::scoped_lock lock(a_frame.impl->readbackMutex);
						a_frame.impl->readbackRegions[region] = { item.debugParticlesOut, pCount, true };
						break;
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

	(void)made->AcquireBoneBuffer(kInitialBoneFloat4s);
	(void)made->EnsureScratchCapacity(kInitialScratchParticles);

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

	// Complete any previous async debug particle readback whose staging region is now idle.
	if (impl->debugReadback) {
		const std::uint32_t region = impl->debugReadback->RegionOf(a_run);
		if (region != org::RunReadback::kNoRegion && region < kDebugReadbackRegions) {
			ReadbackRegionState done{};
			{
				std::scoped_lock lock(impl->readbackMutex);
				if (impl->readbackRegions[region].pending) {
					done = std::exchange(impl->readbackRegions[region], {});
				}
			}
			if (done.pending && done.count > 0u) {
				if (auto box = done.target.lock()) {
					impl->debugReadback->ReadRegion(region, [&](const std::byte* a_data) {
						if (!a_data)
							return;
						std::scoped_lock lock(box->mutex);
						box->particles.resize(done.count);
						std::memcpy(box->particles.data(), a_data, done.count * sizeof(ClothSim::SimParticleStateGPU));
					});
				}
			}
		}
	}

	const auto pkt = impl->TakePacket();
	if (!pkt || pkt->items.empty())
		return;

	std::shared_ptr<org::Buffer> curBones;
	if (!pkt->bones.empty()) {
		curBones = impl->AcquireBoneBuffer(static_cast<std::uint32_t>(pkt->bones.size()));
		if (curBones && curBones->IsMaterialized()) {
			auto resource = curBones->GetAPIResource();
			void* mapped = nullptr;
			resource.Map(&mapped);
			if (mapped) {
				const std::uint64_t bytes = std::uint64_t(pkt->bones.size()) * sizeof(float4);
				std::memcpy(mapped, pkt->bones.data(), static_cast<std::size_t>(bytes));
				resource.Unmap(0, bytes);
			}
		}
	}

	auto selfColScratch = impl->EnsureScratchCapacity(pkt->requiredScratchParticles);

	const std::uint32_t count = std::min<std::uint32_t>(static_cast<std::uint32_t>(pkt->items.size()), kMaxSimulatedCloths);
	if (impl->frameLatch) {
		for (std::uint32_t i = 0; i < count; ++i)
			impl->frameLatch->WriteValue(a_run, i * kSimFrameStride, pkt->items[i].frameData);
	}

	auto payload = std::make_shared<RunPayload>();
	payload->packet = pkt;
	payload->curBones = std::move(curBones);
	payload->selfColScratch = std::move(selfColScratch);
	payload->count = count;
	impl->runs.Store(a_run, std::move(payload));
}

std::shared_ptr<org::RenderPass> ClothSimulationPasses::MakeSimulatePass() const
{
	if (!impl)
		return nullptr;
	return std::make_shared<ClothSimulatePass>(impl.get());
}
