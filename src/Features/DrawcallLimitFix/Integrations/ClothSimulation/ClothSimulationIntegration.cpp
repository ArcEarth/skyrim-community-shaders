// Cloth Simulation's DCLF integration:
// - Publishes the shared ClothOutputVertices arena buffer at t16 (depth/shadow/colour/forward/faces).
// - Publishes per-object ClothSliceRow metadata at t24 (FrameRowSet, vertex-stage readable) referenced
//   by ShadingRowField::ClothSlice (reuses BindlessShading's padding word; zero struct growth).
// - Captures active cloth geometries and simulation packets on the game thread in CaptureCloth.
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
#include "SceneRenderer/Runtime/KeptState.h"
#include "SceneRenderer/Scene/FrameView/FrameView.h"
#include "Snapshot/Holders.h"

#include <OpenRenderGraph/Host/HostAccess.h>
#include <Render/Runtime/NullViews.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace DCLF::Integrations::ClothSimulation
{
	namespace
	{
		using FeatureT = ::ClothSimulation;
		using SliceRow = FeatureT::SliceRow;

		constexpr std::uint32_t kOutputVerticesRegister = 16;
		constexpr std::uint32_t kSlicesRegister = 24;

		struct RowTableInput
		{
			std::vector<std::pair<std::uint32_t, SliceRow>> updates;
			std::uint32_t count = 1;
		};

		struct ClothRowState
		{
			std::mutex mutex;
			std::vector<std::uint32_t> slotToRow;
			std::vector<std::uint32_t> freeRows;
			std::uint32_t nextRow = 1u;  // row 0 = inactive (all zeros)
			std::vector<std::pair<std::uint32_t, SliceRow>> unsent;
		};

		ClothRowState& RowState()
		{
			static ClothRowState state;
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

		std::atomic<bool> g_loggedFirstBind{ false };
		std::atomic<bool> g_loggedFirstSample{ false };

		void CaptureCloth(Api::ShadingFieldCapture& a_capture)
		{
			auto& feature = globals::features::clothSimulation;
			if (!feature.loaded)
				return;

			std::vector<FeatureT::SliceUpdate> updates;
			const std::uint32_t sceneStep = SceneRenderer::Scene::FrameView::Get().SceneStep();
			feature.CaptureForDclf(a_capture.objectGeometry, a_capture.changedObjects, a_capture.freedObjects, updates, sceneStep);

			auto& state = RowState();
			std::scoped_lock lock(state.mutex);

			for (const std::uint32_t freedSlot : a_capture.freedObjects) {
				if (freedSlot < state.slotToRow.size() && state.slotToRow[freedSlot] != 0u) {
					const std::uint32_t oldRow = state.slotToRow[freedSlot];
					state.unsent.emplace_back(oldRow, SliceRow{});
					state.freeRows.push_back(oldRow);
					state.slotToRow[freedSlot] = 0u;
					PutSlotField(a_capture, freedSlot, 0u);
				}
			}

			for (const auto& upd : updates) {
				if (upd.slot >= state.slotToRow.size())
					state.slotToRow.resize(static_cast<std::size_t>(upd.slot) + 1u, 0u);

				const bool active = upd.row.BlendScale > 0.0001f && upd.row.VertexCount > 0u;
				std::uint32_t& assigned = state.slotToRow[upd.slot];

				if (!active) {
					if (assigned != 0u) {
						state.unsent.emplace_back(assigned, SliceRow{});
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
				state.unsent.emplace_back(assigned, upd.row);

				if (!g_loggedFirstBind.exchange(true, std::memory_order_relaxed)) {
					logger::info("[ClothSimulation] Bound DCLF slot {} -> cloth-slices row {} (voff={}, vcnt={}, blend={:.2f})",
						upd.slot, assigned, upd.row.VertexOffset, upd.row.VertexCount, upd.row.BlendScale);
				}
			}

			g_rowDemand.store(std::max(state.nextRow, 1u), std::memory_order_release);
		}

		Api::FrameValueInput KickRows(const Api::FrameRowSetKick&)
		{
			auto& state = RowState();
			std::scoped_lock lock(state.mutex);
			const std::uint32_t count = std::max(state.nextRow, 1u);
			g_rowDemand.store(count, std::memory_order_release);
			if (!state.unsent.empty())
				return { std::make_shared<const RowTableInput>(RowTableInput{ std::exchange(state.unsent, {}), count }) };
			if (!g_idleTable || g_idleTable->count != count)
				g_idleTable = std::make_shared<const RowTableInput>(RowTableInput{ {}, count });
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
			for (const auto& [at, row] : input->updates) {
				if (at < rows.size()) {
					rows[at] = row;
					g_producedRows.Mark(at);
					if (row.BlendScale > 0.0001f && row.VertexCount > 0u && !g_loggedFirstSample.exchange(true, std::memory_order_relaxed)) {
						logger::info("[ClothSimulation] Sampled cloth-slices row {} (voff={}, vcnt={}, blend={:.2f}, totalRows={})",
							at, row.VertexOffset, row.VertexCount, row.BlendScale, rows.size());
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
				ClothSimulationPasses::Get().CommitShadow(org::host::CurrentRun(*host), a_commit.frame);
			}
		}

		std::shared_ptr<org::RenderPass> MakeSimulate(const Api::PassContext&)
		{
			return ClothSimulationPasses::Get().MakeSimulatePass();
		}

		void Install(Api::InstallContext& a_context)
		{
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
