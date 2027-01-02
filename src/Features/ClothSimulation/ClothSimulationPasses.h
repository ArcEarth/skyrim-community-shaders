#pragma once

#include "Features/ClothSimulation/ClothTopology.h"
#include "RenderGraph/Port.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace org
{
	class Buffer;
	class RenderPass;
	struct RunRef;
}

namespace ClothSim
{
	/** @brief Thread-safe handoff box for async GPU debug particle readback. */
	struct DebugParticlesBox
	{
		mutable std::mutex mutex;
		std::vector<SimParticleStateGPU> particles;
	};

	/** @brief Mirrors ClothSimFrameCB in ClothCommon.hlsli (bound as CBUFFER in compute passes). */
	struct alignas(16) SimFrameCB
	{
		float4 DeltaRootLocal[3]{};
		float4 GravityLocal{};
		float4 WindLocal{};
		float4 SolverParams0{};
		float4 SolverParams1{};
		float4 CollideParams{};
		float4 FloorAndTime{};
		uint32_t Counts[4]{};
		uint32_t Flags[4]{};
		float4 FusedParams{};
		uint32_t BatchCounts[4]{};
		uint32_t BoneSlice[4]{};
		float4 Capsules[64]{};  // 32 TaperedCapsuleGPUs (P0Radius0, P1Radius1)
		float4 WaterParams{};
		float4 EnvPlanes[6]{};
		float4 ClothForcePosRadius[4]{};
		float4 ClothForceDirStrength[4]{};
		float4 ClothPetticoatCapsules[4]{};  // 2 TaperedCapsuleGPUs
		float4 ClothPetticoatParams{};
		float4 ClothBodyCenter{};
		float4 ClothSelfColParams{};
		uint32_t ClothSelfColCounts[4]{};
		uint32_t OutputSlice[4]{};  // x = outputArenaVertexOffset, y = scratchVertexOffset
	};
	static_assert(sizeof(SimFrameCB) % 16 == 0);
	static_assert(offsetof(SimFrameCB, GravityLocal) == 48);
	static_assert(offsetof(SimFrameCB, WindLocal) == 64);
	static_assert(offsetof(SimFrameCB, SolverParams0) == 80);
	static_assert(offsetof(SimFrameCB, SolverParams1) == 96);
	static_assert(offsetof(SimFrameCB, WaterParams) == 1248);
	static_assert(offsetof(SimFrameCB, OutputSlice) == 1616);

	/** @brief Mirrors ClothSelfColScratch in ClothCommon.hlsli. */
	struct alignas(16) SelfColScratchGPU
	{
		float4 Pos;
		float4 Vel;
	};
	static_assert(sizeof(SelfColScratchGPU) == 32);

	/** @brief Per-instance GPU dispatch payload copied once per game update on the game thread. */
	struct DispatchItem
	{
		std::shared_ptr<CookedTopology> topology;
		std::shared_ptr<org::Buffer> particleStateBuffer;
		std::shared_ptr<org::Buffer> proxyFrameBuffer;
		std::shared_ptr<DebugParticlesBox> debugParticlesOut;
		std::shared_ptr<std::atomic<bool>> gpuInitialized;
		SimFrameCB frameData{};
		bool useFused = true;
		bool resetSim = false;
		bool pausedFrozen = false;
		uint32_t selfColMode = 0;
		bool readbackDebug = false;
	};

	/** @brief Slice row update carried inside the frame packet so t24 and t16 come from the same FrameTicket. */
	struct SliceRowUpdate
	{
		uint32_t rowIndex = 0;
		std::array<float4, 3> rootToWorld{};
		std::array<float4, 3> prevRootToWorld{};
		uint32_t vertexOffset = 0;
		uint32_t vertexCount = 0;
		float blendScale = 0.0f;
		float interpAlpha = 1.0f;
		float prevInterpAlpha = 0.0f;
		bool isPlayer = false;
	};

	/** @brief Immutable per-frame packet passed from game-thread capture to the render graph via FrameTicket. */
	struct FramePacket
	{
		uint64_t frameSerial = 0;
		uint64_t instanceSetGen = 0;
		uint32_t requiredScratchParticles = 0;
		bool clearAllSlices = false;
		double sampleTime = 0.0;
		double prevSampleTime = 0.0;
		std::vector<float4> bones;
		std::vector<DispatchItem> items;
		std::vector<SliceRowUpdate> sliceUpdates;
	};
}

/**
 * @brief Render-graph resources and compute solver passes for GPU XPBD ClothSimulation.
 *
 * Publishes the shared ClothOutputVertices arena buffer (`cs.cloth.output-vertices`, bound at t16)
 * and executes all cloth compute passes (Fused LDS XPBD -> optional Point-Triangle self-collision ->
 * optional smooth proxy frame normals -> FinalizeTBN) in DCLF's `shadow` epoch so shadow maps,
 * Z-prepass, G-buffer, forward, reflection, and first-person draws all consume identical positions.
 */
class ClothSimulationPasses : public RenderGraph::Port<ClothSimulationPasses>
{
public:
	static constexpr std::string_view kName = "Cloth Simulation";
	static constexpr std::string_view kOutputVerticesId = "cs.cloth.output-vertices";
	static constexpr std::uint32_t kArenaMaxVertices = 131072u;
	static constexpr std::uint32_t kMaxSimulatedCloths = 32u;

	/** @brief Once, at SetupResources. */
	void Setup();

	/** @brief Allocates a contiguous slice of kOutputVerticesId. Returns UINT32_MAX when full. */
	std::uint32_t AllocateOutputSlice(std::uint32_t a_vertexCount);

	/** @brief Frees a slice previously returned by AllocateOutputSlice. */
	void FreeOutputSlice(std::uint32_t a_offset, std::uint32_t a_vertexCount);

	/** @brief Creates persistent device-local structured UAV/SRV buffers for a cloth instance. */
	std::shared_ptr<org::Buffer> CreateParticleStateBuffer(std::uint32_t a_activeSimCount) const;
	std::shared_ptr<org::Buffer> CreateProxyFrameBuffer(std::uint32_t a_activeSimCount) const;

	/** @brief Render thread: writes bones + per-instance SimFrameCB latch + reads completed debug readback for the shadow commit run. */
	void CommitShadow(const org::RunRef& a_run, std::shared_ptr<const ClothSim::FramePacket> a_packet);

	/** @brief Creates the ORG compute pass scheduled in DCLF's `shadow` epoch. */
	std::shared_ptr<org::RenderPass> MakeSimulatePass() const;

	struct Impl;

	~ClothSimulationPasses();

private:
	friend class RenderGraph::Port<ClothSimulationPasses>;
	ClothSimulationPasses();

	std::unique_ptr<Impl> impl;
};
