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
#include <cstddef>
#include <cstring>
#include <mutex>
#include <utility>

namespace
{
	constexpr std::uint32_t kInitialBoneFloat4s = 1536u;       // 512 bones * 3 float4 rows
	constexpr std::uint32_t kInitialScratchParticles = 2048u;  // 2K particles
	constexpr std::uint32_t kSimFrameStride = (static_cast<std::uint32_t>(sizeof(ClothSim::SimFrameCB)) + 255u) & ~255u;
	constexpr std::uint32_t kLatchBytes = ClothSimulationPasses::kMaxSimulatedCloths * kSimFrameStride;
	constexpr std::uint32_t kDebugReadbackRegions = 8u;
	constexpr std::uint32_t kDebugMaxParticles = 16384u;
	constexpr std::uint32_t kDebugReadbackBytes = kDebugMaxParticles * static_cast<std::uint32_t>(sizeof(ClothSim::SimParticleStateGPU));
	constexpr std::size_t kBoneRingSize = 8u;

	struct RunPayload
	{
		std::shared_ptr<const ClothSim::FramePacket> packet;
		std::shared_ptr<org::Buffer> curBones;
		std::shared_ptr<org::Buffer> selfColScratch;
		std::uint32_t count = 0;
	};

	struct ReadbackEntry
	{
		std::weak_ptr<ClothSim::DebugParticlesBox> target;
		std::uint64_t byteOffset = 0;
		std::uint32_t count = 0;
	};

	struct ReadbackRegionState
	{
		std::vector<ReadbackEntry> entries;
		bool pending = false;
	};

	struct alignas(16) SubstepCB
	{
		std::uint32_t BatchOffset = 0;
		std::uint32_t BatchCount = 0;
		float BatchCompliance = 0.0f;
		float SubstepAlpha = 0.0f;
	};
	static_assert(sizeof(SubstepCB) == 16);

	struct SkinTargetPushBlock
	{
		ShaderBindings::Handle clothFrame;
		ShaderBindings::Handle simRestParticles;
		ShaderBindings::Handle curBones;
		ShaderBindings::Handle particles;
	};
	static_assert(sizeof(SkinTargetPushBlock) == 16);

	struct PredictPushBlock
	{
		ShaderBindings::Handle clothFrame;
		ShaderBindings::Handle simRestParticles;
		ShaderBindings::Handle particles;
		std::uint32_t _pad0 = 0;
		alignas(16) SubstepCB substep{};
	};
	static_assert(offsetof(PredictPushBlock, substep) == 16);
	static_assert(sizeof(PredictPushBlock) == 32);

	struct SolveConstraintsPushBlock
	{
		ShaderBindings::Handle clothFrame;
		ShaderBindings::Handle constraints;
		ShaderBindings::Handle particles;
		std::uint32_t _pad0 = 0;
		alignas(16) SubstepCB substep{};
	};
	static_assert(offsetof(SolveConstraintsPushBlock, substep) == 16);
	static_assert(sizeof(SolveConstraintsPushBlock) == 32);

	struct CollidePushBlock
	{
		ShaderBindings::Handle clothFrame;
		ShaderBindings::Handle simRestParticles;
		ShaderBindings::Handle layerConstraints;
		ShaderBindings::Handle particles;
		alignas(16) SubstepCB substep{};
	};
	static_assert(offsetof(CollidePushBlock, substep) == 16);
	static_assert(sizeof(CollidePushBlock) == 32);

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

	void EmitParticleUavBarriers(rhi::CommandList& a_commands, rhi::BufferBarrier* a_barriers, std::size_t a_count)
	{
		if (a_count == 0u)
			return;
		rhi::BarrierBatch batch{};
		batch.buffers = rhi::Span<rhi::BufferBarrier>(a_barriers, a_count);
		a_commands.Barriers(batch);
	}

	rhi::BufferBarrier MakeParticleUavBarrier(rhi::ResourceHandle a_buffer)
	{
		rhi::BufferBarrier barrier{};
		barrier.buffer = a_buffer;
		barrier.beforeAccess = rhi::ResourceAccessType::UnorderedAccess;
		barrier.afterAccess = rhi::ResourceAccessType::UnorderedAccess;
		barrier.beforeSync = rhi::ResourceSyncState::ComputeShading;
		barrier.afterSync = rhi::ResourceSyncState::ComputeShading;
		return barrier;
	}

	void BufferCopyBarrier(
		rhi::CommandList& a_commands,
		rhi::ResourceHandle a_buffer,
		rhi::ResourceSyncState a_beforeSync,
		rhi::ResourceAccessType a_beforeAccess,
		rhi::ResourceSyncState a_afterSync,
		rhi::ResourceAccessType a_afterAccess)
	{
		rhi::BufferBarrier barrier{};
		barrier.buffer = a_buffer;
		barrier.beforeSync = a_beforeSync;
		barrier.beforeAccess = a_beforeAccess;
		barrier.afterSync = a_afterSync;
		barrier.afterAccess = a_afterAccess;
		rhi::BarrierBatch batch{};
		batch.buffers = rhi::Span<rhi::BufferBarrier>(&barrier, 1u);
		a_commands.Barriers(batch);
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
	RenderGraph::Programs::Fixed<ComputeProgram> skinTarget;
	RenderGraph::Programs::Fixed<ComputeProgram> predict;
	RenderGraph::Programs::Fixed<ComputeProgram> solveConstraints;
	RenderGraph::Programs::Fixed<ComputeProgram> collide;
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
	mutable std::atomic<bool> loggedFirstMultiDispatch{ false };
	std::uint64_t lastSubmittedSerial = 0;
	std::uint32_t loggedRepeatSkips = 0;

	mutable std::mutex readbackMutex;
	mutable std::array<ReadbackRegionState, kDebugReadbackRegions> readbackRegions{};

	// Host-visible ring matching in-flight GPU frames so CPU bone palette writes never race GPU reads.
	mutable std::mutex bonesMutex;
	mutable std::array<std::shared_ptr<org::Buffer>, kBoneRingSize> boneRing{};
	mutable std::array<std::uint32_t, kBoneRingSize> boneRingCapacity{};
	mutable std::size_t boneRingNext = 0;

	mutable std::mutex scratchMutex;
	mutable std::shared_ptr<org::Buffer> selfColScratchBuffer;
	mutable std::uint32_t scratchParticleCapacity = 0;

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
			buf = MakeStructured(cap, sizeof(float4), false, rhi::HeapType::HostVisibleDeviceLocal, "ClothSimulation::CurBones");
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
		std::shared_ptr<const ComputeProgram> skinTarget;
		std::shared_ptr<const ComputeProgram> predict;
		std::shared_ptr<const ComputeProgram> solveConstraints;
		std::shared_ptr<const ComputeProgram> collide;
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
			       skinTarget == a_other.skinTarget &&
			       predict == a_other.predict &&
			       solveConstraints == a_other.solveConstraints &&
			       collide == a_other.collide &&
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
			// Keep on the graphics queue with shadows/depth/opaque/forward so the persistent
			// cs.cloth.output-vertices arena is strictly ordered across frames in flight.
			a_builder.KeepOrder();
			SimulateBindings bindings{};
			bindings.outputVertices = a_builder.UnorderedAccess(org::ResourceResolverAndRange(*impl->outputVertices->BufferVersions())).View();
			return bindings;
		}

		void Revision(std::vector<std::uint64_t>& a_out) const
		{
			FrameAnchors::RevisionOf(a_out, impl->simulateFused.Get().get());
			FrameAnchors::RevisionOf(a_out, impl->skinTarget.Get().get());
			FrameAnchors::RevisionOf(a_out, impl->predict.Get().get());
			FrameAnchors::RevisionOf(a_out, impl->solveConstraints.Get().get());
			FrameAnchors::RevisionOf(a_out, impl->collide.Get().get());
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
			frame.skinTarget = impl->skinTarget.Get();
			frame.predict = impl->predict.Get();
			frame.solveConstraints = impl->solveConstraints.Get();
			frame.collide = impl->collide.Get();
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

			struct MultiDispatchItem
			{
				const ClothSim::CookedTopology* topo = nullptr;
				ShaderBindings::Handle clothFrameHandle{};
				std::uint32_t simRestSrv = 0;
				std::uint32_t particlesUav = 0;
				std::uint32_t stretchSrv = 0;
				std::uint32_t bendSrv = 0;
				std::uint32_t layerSrv = 0;
				std::uint32_t simGroups = 0;
				std::uint32_t substeps = 0;
				float stretchComp = 0.0f;
				float bendComp = 0.0f;
				rhi::ResourceHandle particleHandle{};
				bool runSubsteps = false;
			};
			std::array<MultiDispatchItem, ClothSimulationPasses::kMaxSimulatedCloths> multiItems{};
			std::size_t multiCount = 0;

			// 1. XPBD Solver: Fused LDS (<=1024 particles) or interleaved multi-dispatch fallback (>1024 particles)
			for (std::uint32_t i = 0; i < count; ++i) {
				const auto& item = pkt.items[i];
				const bool needsGpuInit = item.gpuInitialized && !item.gpuInitialized->load(std::memory_order_acquire);
				const bool pausedFrozen = item.pausedFrozen && !needsGpuInit;
				const bool resetSim = item.resetSim || needsGpuInit;
				if (pausedFrozen || !item.topology || !item.particleStateBuffer)
					continue;
				const auto& topo = *item.topology;
				if (!topo.simRestBuffer)
					continue;

				const auto clothFrameHandle = ShaderBindings::ConstantsOf(*a_frame.latchRef, run, i * kSimFrameStride);
				const std::uint32_t simRestSrv = SrvIndexOrDummy(topo.simRestBuffer, dummySrv);
				const std::uint32_t particlesUav = UavIndexOf(item.particleStateBuffer);

				if (item.useFused) {
					if (!topo.stretchConstraintBuffer || !topo.bendConstraintBuffer || !topo.stretchBatchBuffer || !topo.bendBatchBuffer)
						continue;

					const FusedPushBlock push{
						.clothFrame = clothFrameHandle,
						.simRestParticles = simRestSrv,
						.curBones = bonesSrv,
						.stretchConstraints = SrvIndexOrDummy(topo.stretchConstraintBuffer, dummySrv),
						.bendConstraints = SrvIndexOrDummy(topo.bendConstraintBuffer, dummySrv),
						.stretchBatches = SrvIndexOrDummy(topo.stretchBatchBuffer, dummySrv),
						.bendBatches = SrvIndexOrDummy(topo.bendBatchBuffer, dummySrv),
						.layerConstraints = SrvIndexOrDummy(topo.signedLayerConstraintBuffer, dummySrv),
						.simTriangles = SrvIndexOrDummy(topo.clothTriangleBuffer, dummySrv),
						.selfColData = SrvIndexOrDummy(topo.selfColDataBuffer, dummySrv),
						.particles = particlesUav,
					};
					a_frame.simulateFused->Dispatch(a_recording, ShaderBindings::Data(push), 1u, 1u, 1u);
				} else {
					if (!a_frame.skinTarget || !a_frame.predict || !a_frame.solveConstraints || !a_frame.collide)
						continue;
					const std::uint32_t simGroups = (topo.activeSimCount + 63u) / 64u;
					if (simGroups == 0u || multiCount >= multiItems.size())
						continue;

					const bool debugBypassSim = item.frameData.Flags[1] != 0u;
					const bool runSubsteps = !resetSim && !debugBypassSim && item.frameData.SolverParams0.y > 1e-6f;
					multiItems[multiCount++] = MultiDispatchItem{
						.topo = &topo,
						.clothFrameHandle = clothFrameHandle,
						.simRestSrv = simRestSrv,
						.particlesUav = particlesUav,
						.stretchSrv = SrvIndexOrDummy(topo.stretchConstraintBuffer, dummySrv),
						.bendSrv = SrvIndexOrDummy(topo.bendConstraintBuffer, dummySrv),
						.layerSrv = SrvIndexOrDummy(topo.signedLayerConstraintBuffer, dummySrv),
						.simGroups = simGroups,
						.substeps = runSubsteps ? std::max(item.frameData.BatchCounts[3], 1u) : 0u,
						.stretchComp = item.frameData.FusedParams.x,
						.bendComp = item.frameData.FusedParams.y,
						.particleHandle = item.particleStateBuffer->GetAPIResource().GetHandle(),
						.runSubsteps = runSubsteps,
					};
				}

				anySim = true;
				if (!resetSim && item.selfColMode == 2u)
					anySelfColTri = true;
				if (topo.usedProxyMesh && item.proxyFrameBuffer && topo.proxyAdjTriBuffer)
					anyProxy = true;
			}

			if (multiCount > 0u) {
				auto& commands = a_recording.Commands();
				std::array<rhi::BufferBarrier, ClothSimulationPasses::kMaxSimulatedCloths> barriers{};
				std::uint32_t maxSubsteps = 0u;

				for (std::size_t mi = 0; mi < multiCount; ++mi) {
					const auto& m = multiItems[mi];
					const SkinTargetPushBlock skinPush{
						.clothFrame = m.clothFrameHandle,
						.simRestParticles = m.simRestSrv,
						.curBones = bonesSrv,
						.particles = m.particlesUav,
					};
					a_frame.skinTarget->Dispatch(a_recording, ShaderBindings::Data(skinPush), m.simGroups, 1u, 1u);
					barriers[mi] = MakeParticleUavBarrier(m.particleHandle);
					if (m.runSubsteps)
						maxSubsteps = std::max(maxSubsteps, m.substeps);
				}
				EmitParticleUavBarriers(commands, barriers.data(), multiCount);

				for (std::uint32_t s = 0; s < maxSubsteps; ++s) {
					std::size_t predictBarriers = 0u;
					std::size_t maxStretch = 0u;
					std::size_t maxBend = 0u;
					for (std::size_t mi = 0; mi < multiCount; ++mi) {
						const auto& m = multiItems[mi];
						if (!m.runSubsteps || s >= m.substeps)
							continue;
						const float alpha = static_cast<float>(s + 1u) / static_cast<float>(m.substeps);
						const PredictPushBlock predictPush{
							.clothFrame = m.clothFrameHandle,
							.simRestParticles = m.simRestSrv,
							.particles = m.particlesUav,
							.substep = { 0u, 0u, 0.0f, alpha },
						};
						a_frame.predict->Dispatch(a_recording, ShaderBindings::Data(predictPush), m.simGroups, 1u, 1u);
						barriers[predictBarriers++] = MakeParticleUavBarrier(m.particleHandle);
						if (m.topo->stretchConstraintBuffer)
							maxStretch = std::max(maxStretch, m.topo->stretchBatches.size());
						if (m.topo->bendConstraintBuffer)
							maxBend = std::max(maxBend, m.topo->bendBatches.size());
					}
					EmitParticleUavBarriers(commands, barriers.data(), predictBarriers);

					if (maxStretch > 0u || maxBend > 0u) {
						commands.BindLayout(a_frame.solveConstraints->Layout(a_recording));
						commands.BindPipeline(a_frame.solveConstraints->Pipeline(a_recording));

						for (std::size_t b = 0; b < maxStretch; ++b) {
							std::size_t bCount = 0u;
							for (std::size_t mi = 0; mi < multiCount; ++mi) {
								const auto& m = multiItems[mi];
								if (!m.runSubsteps || s >= m.substeps || !m.topo->stretchConstraintBuffer || b >= m.topo->stretchBatches.size())
									continue;
								const auto& batch = m.topo->stretchBatches[b];
								if (batch.count == 0u)
									continue;
								const float alpha = static_cast<float>(s + 1u) / static_cast<float>(m.substeps);
								const SolveConstraintsPushBlock solvePush{
									.clothFrame = m.clothFrameHandle,
									.constraints = m.stretchSrv,
									.particles = m.particlesUav,
									.substep = { batch.offset, batch.count, m.stretchComp, alpha },
								};
								commands.PushConstants(rhi::ShaderStage::Compute, 0, 0, 0, ShaderBindings::Words<SolveConstraintsPushBlock>(), ShaderBindings::Data(solvePush).data());
								commands.Dispatch((batch.count + 63u) / 64u, 1u, 1u);
								barriers[bCount++] = MakeParticleUavBarrier(m.particleHandle);
							}
							EmitParticleUavBarriers(commands, barriers.data(), bCount);
						}

						for (std::size_t b = 0; b < maxBend; ++b) {
							std::size_t bCount = 0u;
							for (std::size_t mi = 0; mi < multiCount; ++mi) {
								const auto& m = multiItems[mi];
								if (!m.runSubsteps || s >= m.substeps || !m.topo->bendConstraintBuffer || b >= m.topo->bendBatches.size())
									continue;
								const auto& batch = m.topo->bendBatches[b];
								if (batch.count == 0u)
									continue;
								const float alpha = static_cast<float>(s + 1u) / static_cast<float>(m.substeps);
								const SolveConstraintsPushBlock solvePush{
									.clothFrame = m.clothFrameHandle,
									.constraints = m.bendSrv,
									.particles = m.particlesUav,
									.substep = { batch.offset, batch.count, m.bendComp, alpha },
								};
								commands.PushConstants(rhi::ShaderStage::Compute, 0, 0, 0, ShaderBindings::Words<SolveConstraintsPushBlock>(), ShaderBindings::Data(solvePush).data());
								commands.Dispatch((batch.count + 63u) / 64u, 1u, 1u);
								barriers[bCount++] = MakeParticleUavBarrier(m.particleHandle);
							}
							EmitParticleUavBarriers(commands, barriers.data(), bCount);
						}
					}

					std::size_t collideBarriers = 0u;
					for (std::size_t mi = 0; mi < multiCount; ++mi) {
						const auto& m = multiItems[mi];
						if (!m.runSubsteps || s >= m.substeps)
							continue;
						const float alpha = static_cast<float>(s + 1u) / static_cast<float>(m.substeps);
						const CollidePushBlock collidePush{
							.clothFrame = m.clothFrameHandle,
							.simRestParticles = m.simRestSrv,
							.layerConstraints = m.layerSrv,
							.particles = m.particlesUav,
							.substep = { 0u, 0u, 0.0f, alpha },
						};
						a_frame.collide->Dispatch(a_recording, ShaderBindings::Data(collidePush), m.simGroups, 1u, 1u);
						barriers[collideBarriers++] = MakeParticleUavBarrier(m.particleHandle);
					}
					EmitParticleUavBarriers(commands, barriers.data(), collideBarriers);
				}
			}

			if (anySim) {
				a_recording.UavBarrier();

				// 2. Optional multi-workgroup Point-Triangle Self-Collision (2 iterations; 1 on mid/high-poly non-proxy)
				if (anySelfColTri && a_frame.selfCollideTri && a_frame.selfCollideApply && runData->selfColScratch) {
					const std::uint32_t scratchSrv = SrvIndexOrDummy(runData->selfColScratch, dummySrv);
					const std::uint32_t scratchUav = UavIndexOf(runData->selfColScratch);
					const auto runSelfColItem = [](const ClothSim::DispatchItem& a_item, std::uint32_t a_iter) -> bool {
						const bool needsGpuInit = a_item.gpuInitialized && !a_item.gpuInitialized->load(std::memory_order_acquire);
						if (needsGpuInit || a_item.pausedFrozen || a_item.resetSim || a_item.selfColMode != 2u || !a_item.topology || !a_item.particleStateBuffer)
							return false;
						const auto& topo = *a_item.topology;
						if (topo.clothTriangleCount == 0u || !topo.clothTriangleBuffer || !topo.selfColDataBuffer)
							return false;
						if (a_iter == 1u && !topo.usedProxyMesh && (std::uint64_t(topo.activeSimCount) * topo.clothTriangleCount > 4'000'000ull))
							return false;
						return true;
					};
					for (std::uint32_t iter = 0; iter < 2u; ++iter) {
						bool dispatchedTri = false;
						for (std::uint32_t i = 0; i < count; ++i) {
							const auto& item = pkt.items[i];
							if (!runSelfColItem(item, iter))
								continue;
							const auto& topo = *item.topology;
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
							if (!runSelfColItem(item, iter))
								continue;
							const auto& topo = *item.topology;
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
						const bool needsGpuInit = item.gpuInitialized && !item.gpuInitialized->load(std::memory_order_acquire);
						if ((item.pausedFrozen && !needsGpuInit) || !item.topology || !item.particleStateBuffer || !item.proxyFrameBuffer)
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
					const bool needsGpuInit = item.gpuInitialized && !item.gpuInitialized->load(std::memory_order_acquire);
					if ((item.pausedFrozen && !needsGpuInit) || !item.topology || !item.particleStateBuffer)
						continue;
					const auto& topo = *item.topology;
					const bool compact = (item.frameData.Flags[3] != 0u) && !needsGpuInit;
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
					if (needsGpuInit)
						item.gpuInitialized->store(true, std::memory_order_release);
				}

				if (!a_frame.impl->loggedFirstDispatch.exchange(true, std::memory_order_relaxed)) {
					const auto& firstItem = pkt.items[0];
					const bool compact0 = firstItem.frameData.Flags[3] != 0u;
					const std::uint32_t vc0 = firstItem.topology ? (compact0 ? firstItem.topology->activeRenderVertexCount : firstItem.topology->renderVertexCount) : 0u;
					logger::info("[ClothSimulation] First GPU simulate dispatch executed ({} cloths, {} bone rows, selfColTri={}, proxy={}, outUav={}, item0: fused={}, simParticles={}, outOff={}, verts={}, compact={})",
						count, pkt.bones.size(), anySelfColTri, anyProxy, outUav, firstItem.useFused, firstItem.topology ? firstItem.topology->activeSimCount : 0u, firstItem.frameData.OutputSlice[0], vc0, compact0);
				}
				for (std::uint32_t i = 0; i < count; ++i) {
					const auto& item = pkt.items[i];
					if (item.pausedFrozen || item.useFused || !item.topology)
						continue;
					if (!a_frame.impl->loggedFirstMultiDispatch.exchange(true, std::memory_order_relaxed)) {
						const auto& topo = *item.topology;
						const bool compact = item.frameData.Flags[3] != 0u;
						const std::uint32_t vc = compact ? topo.activeRenderVertexCount : topo.renderVertexCount;
						logger::info("[ClothSimulation] First multi-dispatch XPBD executed (simParticles={}, substeps={}, stretchBatches={}, bendBatches={}, proxy={}, resetSim={}, outOff={}, verts={}, compact={}, shadersOk={}/{}/{}/{})",
							topo.activeSimCount, item.frameData.BatchCounts[3], topo.stretchBatches.size(), topo.bendBatches.size(),
							topo.usedProxyMesh, item.resetSim, item.frameData.OutputSlice[0], vc, compact,
							a_frame.skinTarget != nullptr, a_frame.predict != nullptr, a_frame.solveConstraints != nullptr, a_frame.collide != nullptr);
					}
					break;
				}
			}

			// 5. Optional non-blocking async debug readback (for live 3D wireframe / tether overlay)
			if (a_frame.debugReadback) {
				const std::uint32_t region = a_frame.debugReadback->RegionOf(run);
				if (region != org::RunReadback::kNoRegion && region < kDebugReadbackRegions) {
					auto& commands = a_recording.Commands();
					std::uint32_t totalParticles = 0u;
					std::vector<ReadbackEntry> entries;
					for (std::uint32_t i = 0; i < count; ++i) {
						const auto& item = pkt.items[i];
						if (!item.readbackDebug || !item.debugParticlesOut || !item.particleStateBuffer || !item.topology)
							continue;
						const std::uint32_t pCount = item.topology->activeSimCount;
						if (pCount == 0u || totalParticles + pCount > kDebugMaxParticles)
							continue;
						const std::uint64_t byteOffset = std::uint64_t(totalParticles) * sizeof(ClothSim::SimParticleStateGPU);
						const std::uint64_t byteSize = std::uint64_t(pCount) * sizeof(ClothSim::SimParticleStateGPU);
						const rhi::ResourceHandle srcHandle = item.particleStateBuffer->GetAPIResource().GetHandle();
						BufferCopyBarrier(
							commands,
							srcHandle,
							rhi::ResourceSyncState::ComputeShading,
							rhi::ResourceAccessType::UnorderedAccess | rhi::ResourceAccessType::ShaderResource,
							rhi::ResourceSyncState::Copy,
							rhi::ResourceAccessType::CopySource);
						a_frame.debugReadback->RecordCopy(
							commands,
							region,
							byteOffset,
							srcHandle,
							0ull,
							byteSize);
						BufferCopyBarrier(
							commands,
							srcHandle,
							rhi::ResourceSyncState::Copy,
							rhi::ResourceAccessType::CopySource,
							rhi::ResourceSyncState::ComputeShading,
							rhi::ResourceAccessType::UnorderedAccess);
						entries.push_back({ item.debugParticlesOut, byteOffset, pCount });
						totalParticles += pCount;
					}
					if (!entries.empty()) {
						std::scoped_lock lock(a_frame.impl->readbackMutex);
						a_frame.impl->readbackRegions[region] = { std::move(entries), true };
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
	made->skinTarget = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "ClothSimulation/ClothSkinTargetCS.hlsl", .constantWords = ShaderBindings::Words<SkinTargetPushBlock>() });
	made->predict = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "ClothSimulation/ClothPredictCS.hlsl", .constantWords = ShaderBindings::Words<PredictPushBlock>() });
	made->solveConstraints = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "ClothSimulation/ClothSolveConstraintsCS.hlsl", .constantWords = ShaderBindings::Words<SolveConstraintsPushBlock>() });
	made->collide = RenderGraph::Programs::Queue(kName,
		ComputeProgram::Desc{ .source = "ClothSimulation/ClothCollideCS.hlsl", .constantWords = ShaderBindings::Words<CollidePushBlock>() });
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
	made->dummyBuffer = MakeStructured(1u, sizeof(ClothSim::RenderRestVertexGPU), false, rhi::HeapType::HostVisibleDeviceLocal, "ClothSimulation::DummySRV");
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

void ClothSimulationPasses::CommitShadow(const org::RunRef& a_run, std::shared_ptr<const ClothSim::FramePacket> a_packet)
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
			if (done.pending && !done.entries.empty()) {
				impl->debugReadback->ReadRegion(region, [&](const std::byte* a_data) {
					if (!a_data)
						return;
					for (const auto& entry : done.entries) {
						if (entry.count == 0u)
							continue;
						if (auto box = entry.target.lock()) {
							std::scoped_lock lock(box->mutex);
							box->particles.resize(entry.count);
							std::memcpy(box->particles.data(), a_data + entry.byteOffset, std::uint64_t(entry.count) * sizeof(ClothSim::SimParticleStateGPU));
						}
					}
				});
			}
		}
	}

	if (!a_packet || a_packet->items.empty()) {
		// Prevent re-executing a stale RunPayload left on this run lease from an earlier frame.
		impl->runs.DropRun(a_run);
		if (!a_packet)
			impl->lastSubmittedSerial = 0;
		return;
	}

	// Repeated FrameTicket (e.g., presentation interpolation between game updates): keep the
	// already-simulated output vertices rather than double-stepping XPBD physics on the same tick.
	if (a_packet->frameSerial != 0u && a_packet->frameSerial == impl->lastSubmittedSerial) {
		impl->runs.DropRun(a_run);
		if (impl->loggedRepeatSkips < 5u) {
			++impl->loggedRepeatSkips;
			logger::info("[ClothSimulation] Reusing simulated output for repeated ticket serial={}", a_packet->frameSerial);
		}
		return;
	}
	impl->lastSubmittedSerial = a_packet->frameSerial;

	std::shared_ptr<org::Buffer> curBones;
	if (!a_packet->bones.empty()) {
		curBones = impl->AcquireBoneBuffer(static_cast<std::uint32_t>(a_packet->bones.size()));
		if (curBones && curBones->IsMaterialized()) {
			auto resource = curBones->GetAPIResource();
			void* mapped = nullptr;
			resource.Map(&mapped);
			if (mapped) {
				const std::uint64_t bytes = std::uint64_t(a_packet->bones.size()) * sizeof(float4);
				std::memcpy(mapped, a_packet->bones.data(), static_cast<std::size_t>(bytes));
				resource.Unmap(0, bytes);
			}
		}
	}

	auto selfColScratch = impl->EnsureScratchCapacity(a_packet->requiredScratchParticles);

	const std::uint32_t count = std::min<std::uint32_t>(static_cast<std::uint32_t>(a_packet->items.size()), kMaxSimulatedCloths);
	if (impl->frameLatch) {
		for (std::uint32_t i = 0; i < count; ++i) {
			const auto& item = a_packet->items[i];
			const bool needsGpuInit = item.gpuInitialized && !item.gpuInitialized->load(std::memory_order_acquire);
			if (needsGpuInit) {
				ClothSim::SimFrameCB initData = item.frameData;
				initData.Flags[0] = 1u;
				initData.Flags[3] = 0u;
				impl->frameLatch->WriteValue(a_run, i * kSimFrameStride, initData);
			} else {
				impl->frameLatch->WriteValue(a_run, i * kSimFrameStride, item.frameData);
			}
		}
	}

	auto payload = std::make_shared<RunPayload>();
	payload->packet = std::move(a_packet);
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
