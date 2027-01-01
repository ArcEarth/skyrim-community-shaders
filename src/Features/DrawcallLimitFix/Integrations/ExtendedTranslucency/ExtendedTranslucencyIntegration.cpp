// Extended Translucency's DCLF integration: resolves per-object material parameters,
// mesh overrides/presets, NIF extra data, highlight flag, and per-vertex stretch buffer
// descriptor slots into a 64-byte FrameRowSet (t29, readable by both VS and PS) referenced
// by ShadingRowField::TranslucencyMaterial in BindlessShading.

#include "Features/DrawcallLimitFix/Integrations/IntegrationList.h"
#include "Features/ExtendedTranslucency.h"
#include "Features/ExtendedTranslucency/MeshConfig.h"
#include "Features/ExtendedTranslucency/VertexStretch.h"
#include "SceneRenderer/Api/FrameValues.h"
#include "SceneRenderer/Api/ShadingFields.h"
#include "SceneRenderer/Extensions/FrameRowSets.h"
#include "SceneRenderer/Extensions/IntegrationStatus.h"
#include "SceneRenderer/Extensions/NamedRows.h"
#include "SceneRenderer/Extensions/ObjectContributors.h"
#include "SceneRenderer/Extensions/ShadingFields.h"
#include "SceneRenderer/Gpu/FrameValues.h"
#include "SceneRenderer/Runtime/KeptState.h"
#include "Snapshot/Holders.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace DCLF::Integrations::ExtendedTranslucency
{
	namespace
	{
		using FeatureT = ::ExtendedTranslucency;
		using Model = FeatureT::MaterialModel;

		constexpr std::uint32_t kTranslucencyRegister = 29;

		constexpr std::uint32_t kFlagActive = 1u << 0;
		constexpr std::uint32_t kFlagUseNormalMap = 1u << 1;
		constexpr std::uint32_t kFlagHasVertexStretch = 1u << 2;
		constexpr std::uint32_t kFlagUseStaticStretch = 1u << 3;
		constexpr std::uint32_t kFlagUseDynamicStretch = 1u << 4;
		constexpr std::uint32_t kFlagHighlight = 1u << 5;
		constexpr std::uint32_t kModelShift = 8u;
		constexpr std::uint32_t kModelMask = 0x1Fu;

		// Mirrors ExtendedTranslucency::DCLFTranslucencyRow in ExtendedTranslucency.hlsli (64 bytes).
		struct alignas(16) TranslucencyRow
		{
			std::uint32_t flags = 0;
			float reduction = 0.0f;
			float alphaIncrease = 0.0f;
			float softness = 0.0f;

			float strength = 0.0f;
			float threadThickness = 1.0f;
			float stretchStrength = 1.0f;
			float glassIOR = 1.5f;

			float wetnessStrength = 1.0f;
			float fiberIOR = 1.54f;
			float wetnessSwelling = 0.20f;
			std::uint32_t vertexStretchRefSlot = 0;

			float invUVScaleU = 0.0f;
			float invUVScaleV = 0.0f;
			float invWorldScale = 1.0f;
			std::uint32_t pad = 0;
		};
		static_assert(sizeof(TranslucencyRow) == 64);
		static_assert(sizeof(TranslucencyRow) % Api::kFrameRowAlignment == 0);

		struct RowEqual
		{
			bool operator()(const TranslucencyRow& a_lhs, const TranslucencyRow& a_rhs) const noexcept
			{
				return std::memcmp(&a_lhs, &a_rhs, sizeof(TranslucencyRow)) == 0;
			}
		};

		struct RowHash
		{
			std::size_t operator()(const TranslucencyRow& a_row) const noexcept
			{
				std::uint64_t h = 14695981039346656037ull;
				const auto* bytes = reinterpret_cast<const std::uint8_t*>(&a_row);
				for (std::size_t i = 0; i < sizeof(TranslucencyRow); ++i) {
					h ^= bytes[i];
					h *= 1099511628211ull;
				}
				return static_cast<std::size_t>(h);
			}
		};

		struct TableEntry
		{
			TranslucencyRow row{};
			std::uint32_t users = 0;
		};

		struct SlotState
		{
			RE::BSGeometry* mesh = nullptr;  // identity only (freedObjects / changedObjects clear it)
			std::uint32_t row = 0;
		};

		struct State
		{
			Api::NamedRows named;
			std::vector<TableEntry> table{ TableEntry{} };  // row 0 = disabled
			std::unordered_map<TranslucencyRow, std::uint32_t, RowHash, RowEqual> intern;
			std::vector<std::pair<std::uint32_t, TranslucencyRow>> unsent;
			std::vector<SlotState> slots;
			std::uint64_t lastSettingsRevision = 0;
			std::uint64_t lastConfigGeneration = 0;
			std::uint64_t lastCaptureGeneration = 0;
			std::uint64_t lastStretchGeneration = 0;
			bool pending = false;
			bool lastLoaded = false;
		};

		State& TranslucencyState()
		{
			static State s_state;
			return s_state;
		}

		Api::FrameRowSetId g_rowSet;
		std::atomic<std::uint32_t> g_rowDemand{ Api::NamedRows::kFirstDemand };

		struct RowTableInput
		{
			std::vector<std::pair<std::uint32_t, TranslucencyRow>> rows;
			std::uint32_t count = 0;
		};
		std::shared_ptr<const RowTableInput> g_idleTable;
		KeptWholeArray<TranslucencyRow> g_producedRows;

		void AcquireRow(State& a_state, std::uint32_t a_row)
		{
			if (a_row != 0u)
				++a_state.table[a_row].users;
		}

		void ReleaseRow(State& a_state, std::uint32_t a_row)
		{
			if (a_row == 0u)
				return;
			auto& entry = a_state.table[a_row];
			if (--entry.users == 0u) {
				a_state.intern.erase(entry.row);
				a_state.named.Release(a_row);
			}
		}

		std::optional<std::uint32_t> InternRow(State& a_state, const TranslucencyRow& a_row)
		{
			if (a_row.flags == 0u)
				return 0u;
			if (const auto it = a_state.intern.find(a_row); it != a_state.intern.end())
				return it->second;
			const std::uint64_t key = RowHash{}(a_row);
			const auto taken = a_state.named.Take(key);
			if (!taken)
				return std::nullopt;
			const std::uint32_t row = *taken;
			if (row >= a_state.table.size())
				a_state.table.resize(std::size_t(row) + 1u);
			a_state.table[row] = { .row = a_row, .users = 0 };
			a_state.intern.emplace(a_row, row);
			a_state.unsent.emplace_back(row, a_row);
			return row;
		}

		TranslucencyRow BuildRowForMesh(RE::BSGeometry* a_mesh, const FeatureT& a_feature)
		{
			TranslucencyRow row{};
			if (!a_mesh || !a_feature.loaded)
				return row;

			const auto& geomData = a_mesh->GetGeometryRuntimeData();
			const auto* alphaProp = geomData.alphaProperty && geomData.alphaProperty->GetRTTI() == globals::rtti::NiAlphaPropertyRTTI.get() ?
			                            static_cast<const RE::NiAlphaProperty*>(geomData.alphaProperty.get()) :  // lifetime-ok: live property checked by RTTI
			                            nullptr;
			const auto* lightProp = geomData.shaderProperty && geomData.shaderProperty->GetRTTI() == globals::rtti::BSLightingShaderPropertyRTTI.get() ?
			                            static_cast<const RE::BSLightingShaderProperty*>(geomData.shaderProperty.get()) :  // lifetime-ok: live property checked by RTTI
			                            nullptr;

			const bool hasAlpha = (lightProp && lightProp->alpha < 0.999f) ||
			                      (alphaProp && alphaProp->GetAlphaBlending());
			if (!hasAlpha)
				return row;

			const bool isAdditiveBlend = alphaProp && alphaProp->GetAlphaBlending() &&
			                             alphaProp->GetDestBlendMode() == RE::NiAlphaProperty::AlphaFunction::kOne;
			const bool isSkinned = geomData.skinInstance != nullptr;

			std::uint32_t nifModel = 0;
			if (const auto* data = a_mesh->GetExtraData(FeatureT::NiExtraDataName_AnisotropicAlphaMaterial)) {
				nifModel = Model::DescriptorDisabled;
				if (data->GetRTTI() == globals::rtti::NiIntegerExtraDataRTTI.get()) {
					const std::int32_t rawValue = static_cast<const RE::NiIntegerExtraData*>(data)->value;  // lifetime-ok: live extra data checked by RTTI
					if (rawValue > 0 && static_cast<std::uint32_t>(rawValue) < Model::Count)
						nifModel = static_cast<std::uint32_t>(rawValue);
				}
			}

			ETMeshConfig::Record(a_mesh, isAdditiveBlend, nifModel);

			FeatureT::MaterialParams params{};
			bool apply = false;
			const auto meshOverride = ETMeshConfig::Lookup(a_mesh);
			switch (meshOverride.kind) {
			case ETMeshConfig::LookupKind::Disabled:
				break;
			case ETMeshConfig::LookupKind::UseDefault:
				params = a_feature.settings;
				apply = true;
				break;
			case ETMeshConfig::LookupKind::Params:
				params = meshOverride.params;
				apply = true;
				break;
			default:
				if (nifModel != 0) {
					if (nifModel < Model::Count) {
						params.AlphaMode = nifModel;
						apply = true;
					}
				} else if (FeatureT::DefaultAppliesTo(isSkinned, isAdditiveBlend)) {
					params = a_feature.settings;
					apply = true;
				}
				break;
			}
			apply = apply && params.AlphaMode != Model::Disabled && params.AlphaMode < Model::Count;

			if (meshOverride.highlight)
				row.flags |= kFlagHighlight;
			if (!apply)
				return row;

			row.flags |= kFlagActive | ((params.AlphaMode & kModelMask) << kModelShift);
			if (params.UseNormalMap != 0u)
				row.flags |= kFlagUseNormalMap;

			row.reduction = params.AlphaReduction;
			row.alphaIncrease = params.AlphaIncrease;
			row.softness = params.AlphaSoftness;
			row.strength = params.AlphaStrength;
			row.threadThickness = params.ThreadThickness;
			row.stretchStrength = params.StretchStrength;
			row.glassIOR = params.GlassIOR;
			row.wetnessStrength = params.WetnessStrength;
			row.fiberIOR = params.FiberIOR;
			row.wetnessSwelling = params.WetnessSwelling;

			const bool useStaticStretch = FeatureT::UsesStaticStretchMode(params.AlphaMode);
			const bool useDynamicStretch = FeatureT::UsesDynamicStretchMode(params.AlphaMode) && isSkinned;
			if (useStaticStretch || useDynamicStretch) {
				float worldScale = (isSkinned && geomData.skinInstance->rootParent) ?
				                       geomData.skinInstance->rootParent->world.scale :
				                       a_mesh->world.scale;
				if (!std::isfinite(worldScale) || worldScale <= 1e-4f)
					worldScale = 1.0f;
				row.invWorldScale = 1.0f / worldScale;

				const auto stretch = ETVertexStretch::GetOrBuild(a_mesh);
				if (stretch.refSlot != 0u) {
					row.vertexStretchRefSlot = stretch.refSlot;
					row.flags |= kFlagHasVertexStretch;
					if (useStaticStretch)
						row.flags |= kFlagUseStaticStretch;
					if (useDynamicStretch)
						row.flags |= kFlagUseDynamicStretch;
				} else if (useStaticStretch && stretch.lu0 > 1e-4f && stretch.lv0 > 1e-4f) {
					float texScaleU = 1.0f;
					float texScaleV = 1.0f;
					if (lightProp && lightProp->material) {
						const auto& scale = lightProp->material->texCoordScale[0];
						if (std::isfinite(scale.x) && std::abs(scale.x) > 1e-4f)
							texScaleU = std::abs(scale.x);
						if (std::isfinite(scale.y) && std::abs(scale.y) > 1e-4f)
							texScaleV = std::abs(scale.y);
					}
					row.invUVScaleU = texScaleU / (stretch.lu0 * worldScale);
					row.invUVScaleV = texScaleV / (stretch.lv0 * worldScale);
				}
			}

			return row;
		}

		void PutSlotRow(const Api::ShadingFieldCapture& a_capture, std::uint32_t a_slot, std::uint32_t a_row)
		{
			float value[1];
			std::memcpy(value, &a_row, sizeof(a_row));
			a_capture.Put(a_slot, value);
		}

		void CaptureTranslucency(Api::ShadingFieldCapture& a_capture)
		{
			auto& state = TranslucencyState();
			const auto& feature = globals::features::extendedTranslucency;
			state.named.Begin(a_capture.sample, a_capture.settledSample, a_capture.rowRoom);

			const auto geometry = a_capture.objectGeometry;
			if (state.slots.size() < geometry.size())
				state.slots.resize(geometry.size());

			for (const auto slotIndex : a_capture.freedObjects) {
				if (slotIndex >= state.slots.size())
					continue;
				auto& slot = state.slots[slotIndex];
				if (slot.row != 0u) {
					ReleaseRow(state, slot.row);
					slot.row = 0u;
					PutSlotRow(a_capture, slotIndex, 0u);
				}
				slot.mesh = nullptr;
			}

			const std::uint64_t settingsRev = feature.SettingsRevision();
			const std::uint64_t configGen = ETMeshConfig::Generation();
			const std::uint64_t captureGen = ETMeshConfig::CaptureGeneration();
			const std::uint64_t stretchGen = ETVertexStretch::Generation();
			const bool loaded = feature.loaded;
			const bool fullWalk = state.pending ||
			                      state.lastLoaded != loaded ||
			                      state.lastSettingsRevision != settingsRev ||
			                      state.lastConfigGeneration != configGen ||
			                      state.lastCaptureGeneration != captureGen ||
			                      state.lastStretchGeneration != stretchGen;

			state.lastLoaded = loaded;
			state.lastSettingsRevision = settingsRev;
			state.lastConfigGeneration = configGen;
			state.lastCaptureGeneration = captureGen;
			state.lastStretchGeneration = stretchGen;
			state.pending = false;

			auto updateSlot = [&](std::uint32_t a_slotIndex) {
				if (a_slotIndex >= geometry.size())
					return;
				auto& slot = state.slots[a_slotIndex];
				auto* mesh = geometry[a_slotIndex];
				const bool sameMesh = slot.mesh == mesh;
				slot.mesh = mesh;

				const auto desired = BuildRowForMesh(mesh, feature);
				const auto interned = InternRow(state, desired);
				if (!interned) {
					state.pending = true;
					if (!sameMesh && slot.row != 0u) {
						ReleaseRow(state, slot.row);
						slot.row = 0u;
						PutSlotRow(a_capture, a_slotIndex, 0u);
					}
					return;
				}
				const std::uint32_t newRow = *interned;
				if (newRow == slot.row)
					return;
				AcquireRow(state, newRow);
				ReleaseRow(state, slot.row);
				slot.row = newRow;
				PutSlotRow(a_capture, a_slotIndex, newRow);
			};

			if (fullWalk) {
				for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(geometry.size()); ++i) {
					if (geometry[i] || state.slots[i].row != 0u)
						updateSlot(i);
				}
			} else {
				for (const auto slotIndex : a_capture.changedObjects)
					updateSlot(slotIndex);
			}
		}

		Api::FrameValueInput KickRows(const Api::FrameRowSetKick&)
		{
			auto& state = TranslucencyState();
			const auto count = static_cast<std::uint32_t>(state.table.size());
			g_rowDemand.store(state.named.Demand(), std::memory_order_release);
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
				rows.resize(input->count, TranslucencyRow{});
				g_producedRows.MarkRange(first, input->count - first);
			}
			for (const auto& [at, row] : input->rows) {
				rows[at] = row;
				g_producedRows.Mark(at);
			}
		}

		void SendRows(Api::FrameRowSetProducer& a_producer)
		{
			a_producer.Send(g_producedRows);
		}

		void Install(Api::InstallContext& a_context)
		{
			g_rowSet = a_context.RegisterFrameRowSet({
				.name = "translucency-materials",
				.stride = sizeof(TranslucencyRow),
				.kick = &KickRows,
				.sample = &SampleRows,
				.send = &SendRows,
				.require = [](const Api::FrameRowSetRequirements& a_requirements) -> std::uint64_t { return a_requirements.posted; },
				.postRows = [] { return g_rowDemand.load(std::memory_order_acquire); },
				.textureRegister = kTranslucencyRegister,
				.vertex = true,
			});
			a_context.RegisterShadingField({
				.name = "translucency material",
				.field = Api::ShadingRowField::TranslucencyMaterial,
				.members = Api::EntryClass::None,
				.capture = &CaptureTranslucency,
				.rowsOf = g_rowSet,
			});
		}

		[[maybe_unused]] const bool g_holders = Snapshot::Holders::Register({
			.name = "DCLF.ExtendedTranslucency.Rows",
			.bound = Snapshot::Holders::Bound::Record,
			.side = Snapshot::Holders::Side::Game,
			.count = [] {
				const auto active = TranslucencyState().intern.size();
				return Snapshot::Holders::Count{ .items = active };
			},
			.holds = "interned translucency material rows",
		});
	}

	Api::Feature Integration()
	{
		return {
			.name = "extended translucency",
			.install = &Install,
			.status = [] { return FeatureStatus(globals::features::extendedTranslucency); },
		};
	}
}

namespace SceneRenderer::Api
{
	// Extended Translucency now resolves all 14 models and parameters through the t29 FrameRowSet,
	// leaving the 3 spare Lighting key bits unused and avoiding per-model pipeline permutations.
	std::uint32_t LightingKeyBitsOf(const LightingJoinView&)
	{
		return 0u;
	}

	std::uint32_t LightingKeyPermutation(std::uint32_t)
	{
		return globals::features::extendedTranslucency.loaded ?
		           (::ExtendedTranslucency::MaterialModel::DescriptorDisabled << ::ExtendedTranslucency::ExtraFeatureDescriptorShift) :
		           0u;
	}
}
