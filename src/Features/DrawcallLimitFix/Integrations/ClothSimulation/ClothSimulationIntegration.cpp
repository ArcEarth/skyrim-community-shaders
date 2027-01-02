// Cloth Simulation's DCLF integration:
// - Publishes the shared ClothOutputVertices arena buffer at t16 (depth/shadow/colour/forward/faces).
// - Publishes per-object ClothSliceRow metadata at t24 (per-render FrameRowSet, vertex-stage readable)
//   referenced by ShadingRowField::ClothSlice (reuses BindlessShading's padding word; zero struct growth).
// - Captures active cloth geometries and simulation packets on the game thread in CaptureCloth and hands
//   the immutable FramePacket (sim items + matching t24 slice updates) into FrameTicket::parts[ClothSimulation].
// - Both t24 KickRows (perRender = true) and CommitClothShadow read that exact rendered ticket, guaranteeing
//   lockstep synchronization between t16 vertices and t24 RootToWorld with zero side-channel queues.
// - Schedules `cloth.simulate` in DCLF's `shadow` epoch so shadows, depth, colour, and forward match.

#include "Features/ClothSimulation.h"
#include "Features/ClothSimulation/ClothSimulationPasses.h"
#include "Features/DrawcallLimitFix/Integrations/IntegrationList.h"
#include "RenderGraph/RenderGraphRuntime.h"
#include "SceneRenderer/Api/Commits.h"
#include "SceneRenderer/Api/FrameValues.h"
#include "SceneRenderer/Api/ShadingFields.h"
#include "SceneRenderer/Extensions/Commits.h"
#include "SceneRenderer/Extensions/FrameRowSets.h"
#include "SceneRenderer/Extensions/IntegrationStatus.h"
#include "SceneRenderer/Extensions/NamedRows.h"
#include "SceneRenderer/Extensions/ShadingFields.h"
#include "SceneRenderer/Gpu/FrameValues.h"
#include "SceneRenderer/Render/FrameDriver.h"
#include "SceneRenderer/Runtime/KeptState.h"
#include "Snapshot/Holders.h"

#include <OpenRenderGraph/Host/HostAccess.h>
#include <Render/Runtime/NullViews.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <utility>
#include <vector>

namespace DCLF::Integrations::ClothSimulation
{
	namespace
	{
		using FeatureT = ::ClothSimulation;
		using SliceRow = FeatureT::SliceRow;
		using FramePacket = ClothSim::FramePacket;
		using SliceRowUpdate = ClothSim::SliceRowUpdate;

		constexpr std::uint32_t kOutputVerticesRegister = 16;
		constexpr std::uint32_t kSlicesRegister = 24;

		struct RowTableInput
		{
			std::vector<SliceRowUpdate> updates;
			std::uint32_t count = 1;
			bool clearAll = false;
		};

		// Game-thread only (ShadingFieldCapture -> TicketPart capture inside the same GameFrameStart).
		struct ClothCaptureState
		{
			std::vector<std::uint32_t> slotToRow;
			std::vector<std::uint32_t> freeRows;
			std::uint32_t nextRow = 1u;  // row 0 = inactive (all zeros)
			std::shared_ptr<const FramePacket> capturedPacket;
		};

		ClothCaptureState& CaptureState()
		{
			static ClothCaptureState state;
			return state;
		}

		Api::FrameRowSetId g_rowSet;
		std::atomic<std::uint32_t> g_rowDemand{ 1u };
		KeptWholeArray<SliceRow> g_producedRows;
		std::shared_ptr<const RowTableInput> g_idleTable;

		void PutSlotField(Api::ShadingFieldCapture& a_capture, std::uint32_t a_slot, std::uint32_t a_row)
		{
			float encoded = 0.0f;
			static_assert(sizeof(encoded) == sizeof(a_row));
			std::memcpy(&encoded, &a_row, sizeof(a_row));
			a_capture.Put(a_slot, std::span(&encoded, 1));
		}

		SliceRowUpdate PackSliceUpdate(std::uint32_t a_rowIndex, const SliceRow& a_row)
		{
			SliceRowUpdate out{};
			out.rowIndex = a_rowIndex;
			std::memcpy(out.rootToWorld.data(), a_row.RootToWorld, sizeof(a_row.RootToWorld));
			std::memcpy(out.prevRootToWorld.data(), a_row.PrevRootToWorld, sizeof(a_row.PrevRootToWorld));
			out.vertexOffset = a_row.VertexOffset;
			out.vertexCount = a_row.VertexCount;
			out.blendScale = a_row.BlendScale;
			out.debugMode = a_row.DebugMode;
			return out;
		}

		SliceRow UnpackSliceRow(const SliceRowUpdate& a_in)
		{
			SliceRow out{};
			std::memcpy(out.RootToWorld, a_in.rootToWorld.data(), sizeof(out.RootToWorld));
			std::memcpy(out.PrevRootToWorld, a_in.prevRootToWorld.data(), sizeof(out.PrevRootToWorld));
			out.VertexOffset = a_in.vertexOffset;
			out.VertexCount = a_in.vertexCount;
			out.BlendScale = a_in.blendScale;
			out.DebugMode = a_in.debugMode;
			return out;
		}

		std::atomic<bool> g_loggedFirstBind{ false };
		std::atomic<bool> g_loggedFirstSample{ false };

		void CaptureCloth(Api::ShadingFieldCapture& a_capture)
		{
			auto& state = CaptureState();
			state.capturedPacket.reset();

			auto& feature = globals::features::clothSimulation;
			if (!feature.loaded)
				return;

			std::vector<FeatureT::SliceUpdate> updates;
			bool clearAll = false;
			auto packet = feature.CaptureForDclf(a_capture.objectGeometry, a_capture.changedObjects, a_capture.freedObjects, updates, clearAll);

			std::vector<SliceRowUpdate> sliceUpdates;
			sliceUpdates.reserve(updates.size() + a_capture.freedObjects.size());

			if (clearAll) {
				for (std::uint32_t slot = 0; slot < static_cast<std::uint32_t>(state.slotToRow.size()); ++slot) {
					if (state.slotToRow[slot] != 0u) {
						state.slotToRow[slot] = 0u;
						PutSlotField(a_capture, slot, 0u);
					}
				}
				state.freeRows.clear();
				state.nextRow = 1u;
			} else {
				for (const std::uint32_t freedSlot : a_capture.freedObjects) {
					if (freedSlot < state.slotToRow.size() && state.slotToRow[freedSlot] != 0u) {
						const std::uint32_t oldRow = state.slotToRow[freedSlot];
						sliceUpdates.push_back(PackSliceUpdate(oldRow, SliceRow{}));
						state.freeRows.push_back(oldRow);
						state.slotToRow[freedSlot] = 0u;
						PutSlotField(a_capture, freedSlot, 0u);
					}
				}
			}

			for (const auto& upd : updates) {
				if (upd.slot >= state.slotToRow.size())
					state.slotToRow.resize(static_cast<std::size_t>(upd.slot) + 1u, 0u);

				const bool active = upd.row.BlendScale > 0.0001f && upd.row.VertexCount > 0u;
				std::uint32_t& assigned = state.slotToRow[upd.slot];

				if (!active) {
					if (assigned != 0u) {
						if (!clearAll)
							sliceUpdates.push_back(PackSliceUpdate(assigned, SliceRow{}));
						state.freeRows.push_back(assigned);
						assigned = 0u;
						PutSlotField(a_capture, upd.slot, 0u);
					}
					continue;
				}

				if (assigned == 0u) {
					if (!state.freeRows.empty()) {
						assigned = state.freeRows.back();
						state.freeRows.pop_back();
					} else {
						assigned = state.nextRow++;
					}
				}

				// Always submit the active row index so a ShadingRow resample (which zeros clothSlice)
				// never disconnects the mesh from its live ClothSliceRow.
				PutSlotField(a_capture, upd.slot, assigned);
				sliceUpdates.push_back(PackSliceUpdate(assigned, upd.row));

				if (!g_loggedFirstBind.exchange(true, std::memory_order_relaxed)) {
					logger::info("[ClothSimulation] Bound DCLF slot {} -> cloth-slices row {} (voff={}, vcnt={}, blend={:.2f})",
						upd.slot, assigned, upd.row.VertexOffset, upd.row.VertexCount, upd.row.BlendScale);
				}
			}

			const std::uint32_t newDemand = std::max({ g_rowDemand.load(std::memory_order_relaxed), state.nextRow, 1u });
			g_rowDemand.store(newDemand, std::memory_order_release);

			if (!packet && (clearAll || !sliceUpdates.empty()))
				packet = std::make_shared<FramePacket>();
			if (packet) {
				packet->clearAllSlices = clearAll;
				packet->sliceUpdates = std::move(sliceUpdates);
				state.capturedPacket = std::move(packet);
			}
		}

		std::shared_ptr<const void> TakeClothTicketPart()
		{
			return std::exchange(CaptureState().capturedPacket, nullptr);
		}

		// Preserve clears (row zeroings / ClearInstances) from superseded tickets that were never rendered.
		std::shared_ptr<const void> FoldClothTicketParts(const std::shared_ptr<const void>& a_older, const std::shared_ptr<const void>& a_fresh)
		{
			const auto older = std::static_pointer_cast<const FramePacket>(a_older);
			const auto fresh = std::static_pointer_cast<const FramePacket>(a_fresh);
			if (!older)
				return fresh;
			if (!fresh) {
				if (!older->clearAllSlices && older->sliceUpdates.empty())
					return nullptr;
				auto merged = std::make_shared<FramePacket>();
				merged->clearAllSlices = older->clearAllSlices;
				for (const auto& upd : older->sliceUpdates) {
					if (upd.vertexCount == 0u || upd.blendScale <= 0.0001f)
						merged->sliceUpdates.push_back(upd);
				}
				return merged->clearAllSlices || !merged->sliceUpdates.empty() ? merged : nullptr;
			}
			if (fresh->clearAllSlices)
				return fresh;

			bool needMerge = older->clearAllSlices;
			if (!needMerge) {
				for (const auto& upd : older->sliceUpdates) {
					if (upd.vertexCount == 0u || upd.blendScale <= 0.0001f) {
						needMerge = true;
						break;
					}
				}
			}
			if (!needMerge)
				return fresh;

			auto merged = std::make_shared<FramePacket>(*fresh);
			if (older->clearAllSlices) {
				merged->clearAllSlices = true;
				return merged;
			}

			std::unordered_set<std::uint32_t> freshRows;
			freshRows.reserve(merged->sliceUpdates.size());
			for (const auto& upd : merged->sliceUpdates)
				freshRows.insert(upd.rowIndex);
			for (const auto& upd : older->sliceUpdates) {
				if ((upd.vertexCount == 0u || upd.blendScale <= 0.0001f) && !freshRows.contains(upd.rowIndex))
					merged->sliceUpdates.push_back(upd);
			}
			return merged;
		}

		std::shared_ptr<const FramePacket> RenderedClothPacket()
		{
			return std::static_pointer_cast<const FramePacket>(SceneRenderer::TicketPartHeld(SceneRenderer::TicketPart::ClothSimulation));
		}

		Api::FrameValueInput KickRows(const Api::FrameRowSetKick&)
		{
			const auto pkt = RenderedClothPacket();
			std::uint32_t count = std::max(g_rowDemand.load(std::memory_order_acquire), 1u);
			if (pkt) {
				for (const auto& upd : pkt->sliceUpdates)
					count = std::max(count, upd.rowIndex + 1u);
				if (pkt->clearAllSlices || !pkt->sliceUpdates.empty())
					return { std::make_shared<const RowTableInput>(RowTableInput{ pkt->sliceUpdates, count, pkt->clearAllSlices }) };
			}
			if (!g_idleTable || g_idleTable->count != count)
				g_idleTable = std::make_shared<const RowTableInput>(RowTableInput{ {}, count, false });
			return { g_idleTable };
		}

		void SampleRows(Api::FrameRowSetProducer& a_producer)
		{
			a_producer.BeginBuild(g_producedRows);
			auto& rows = g_producedRows.Mutable();
			const auto* input = a_producer.Input<RowTableInput>();
			if (!input)
				return;
			if (const std::size_t first = rows.size(); first < input->count) {
				rows.resize(input->count, SliceRow{});
				g_producedRows.MarkRange(first, input->count - first);
			}
			if (input->clearAll && !rows.empty()) {
				std::fill(rows.begin(), rows.end(), SliceRow{});
				g_producedRows.MarkRange(0, rows.size());
			}
			for (const auto& upd : input->updates) {
				if (upd.rowIndex < rows.size()) {
					const SliceRow row = UnpackSliceRow(upd);
					rows[upd.rowIndex] = row;
					g_producedRows.Mark(upd.rowIndex);
					if (row.BlendScale > 0.0001f && row.VertexCount > 0u && !g_loggedFirstSample.exchange(true, std::memory_order_relaxed)) {
						logger::info("[ClothSimulation] Sampled cloth-slices row {} (voff={}, vcnt={}, blend={:.2f}, totalRows={})",
							upd.rowIndex, row.VertexOffset, row.VertexCount, row.BlendScale, rows.size());
					}
				}
			}
		}

		void SendRows(Api::FrameRowSetProducer& a_producer)
		{
			a_producer.Send(g_producedRows);
		}

		void CommitClothShadow(const Api::CommitContext& a_commit)
		{
			if (a_commit.kind != Api::CommitKind::Shadow)
				return;
			if (auto* host = RenderGraphRuntime::Get().Host()) {
				ClothSimulationPasses::Get().CommitShadow(org::host::CurrentRun(*host), RenderedClothPacket());
			}
		}

		std::shared_ptr<org::RenderPass> MakeSimulate(const Api::PassContext&)
		{
			return ClothSimulationPasses::Get().MakeSimulatePass();
		}

		void Install(Api::InstallContext& a_context)
		{
			SceneRenderer::RegisterTicketPart(SceneRenderer::TicketPart::ClothSimulation, &TakeClothTicketPart, &FoldClothTicketParts);

			a_context.RegisterFrameTexture({
				.name = "cloth output vertices",
				.textureRegister = kOutputVerticesRegister,
				.faces = true,
				.graphResources = { ClothSimulationPasses::kOutputVerticesId },
				.depth = true,
				.declared = org::runtime::NullViewKind::StructuredBuffer,
			});

			g_rowSet = a_context.RegisterFrameRowSet({
				.name = "cloth-slices",
				.stride = sizeof(SliceRow),
				.perRender = true,
				.kick = &KickRows,
				.sample = &SampleRows,
				.send = &SendRows,
				.require = [](const Api::FrameRowSetRequirements& a_requirements) -> std::uint64_t { return a_requirements.posted; },
				.postRows = [] { return g_rowDemand.load(std::memory_order_acquire); },
				.textureRegister = kSlicesRegister,
				.vertex = true,
			});

			a_context.RegisterShadingField({
				.name = "cloth slice",
				.field = Api::ShadingRowField::ClothSlice,
				.members = Api::EntryClass::None,
				.capture = &CaptureCloth,
				.rowsOf = g_rowSet,
			});

			a_context.RegisterCommitHook({
				.name = "cloth simulation",
				.commit = &CommitClothShadow,
			});

			a_context.RegisterPass({
				.key = "cloth.simulate",
				.passName = "cs.cloth.simulate",
				.kind = Api::PassKind::Compute,
				.make = &MakeSimulate,
				.cpuPipeline = true,
				.recordAtExecution = true,
				.gpuLate = true,
			});
		}

		[[maybe_unused]] const bool g_holders = Snapshot::Holders::Register({
			.name = "ClothSimulation.Instances",
			.bound = Snapshot::Holders::Bound::Record,
			.side = Snapshot::Holders::Side::Game,
			.count = [] {
				return Snapshot::Holders::Count{ .items = g_rowDemand.load(std::memory_order_acquire) };
			},
			.holds = "active cloth geometries and collider bone refs",
		});
	}

	Api::Feature Integration()
	{
		return {
			.name = "cloth simulation",
			.install = &Install,
			.status = [] { return FeatureStatus(globals::features::clothSimulation); },
		};
	}
}
